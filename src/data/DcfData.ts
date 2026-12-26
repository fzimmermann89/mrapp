import { trajectoryGroups } from '../algorithms/dcf/_trajectory.ts'
import { dcfPipe } from '../algorithms/dcf/dcfPipe.ts'
import { dcf1d, dcf2d3dVoronoi } from '../algorithms/dcf/dcfVoronoi.ts'
import { DensityCompensationOp } from '../operators/DensityCompensationOp.ts'
import { broadcastShapes, broadcastTensors, item, ones, sizeOf, stack, tensor, tidyAsync } from '../tensor/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { reduceRepeat } from '../utils/reduceRepeat.ts'
import { Dataclass, registerMr2 } from './Dataclass.ts'
import type { KTrajectory } from './KTrajectory.ts'
import type { SpatialDimension } from './SpatialDimension.ts'

/**
 * Density compensation as a product over independent directions, shape `(*other, 1, k2, k1, k0)`.
 *
 * In a stack of stars, for example, the partitions along kz are independent of the spokes in the (ky, kx) plane.
 * Samples at different points of a Cartesian grid do not overlap, so Cartesian directions are only compensated
 * for repeated samples, also if they are undersampled. For all other directions `dcfFunction` is called with the
 * positions `(directions, k2, k1, k0)` and the indices of the directions in (kz, ky, kx). Computed on the host.
 */
async function separableDcf(traj: KTrajectory, dcfFunction: (k: Tensor, directions: number[]) => Promise<Tensor>): Promise<Tensor> {
  const sampleShape = traj.shape.slice(-3)
  return tidyAsync(async (own) => {
    const geometries = own(() => traj.asTensor(-4).detach().flatten(0, -5))
    const results: Tensor[] = []
    for (let index = 0; index < geometries.shape[0]; index++) {
      const ks = own(await Promise.all(own(() => geometries.select(0, index).unbind(0)).map((k) => reduceRepeat(k, 0))))
      let dcf = own(() => ones([1, 1, 1]))
      for (const directions of trajectoryGroups(ks)) {
        const [k, shifted, grid] = own(() => {
          const k = stack(broadcastTensors(...directions.map((i) => ks[i])))
          const shifted = k.sub(k.min([-3, -2, -1], true))
          return [k, shifted, shifted.round()]
        })
        const cartesian = await item(() => shifted.sub(grid).abs().le(2 * traj.gridDetectionTolerance).all())
        if (cartesian) {
          // samples at the same grid point share one weight
          const points = await grid.data()
          const nSamples = points.length / directions.length
          let extent = 1
          for (const point of points) extent = Math.max(extent, point + 1)
          const keys = Float64Array.from({ length: nSamples }, (_, s) => directions.reduce((key, _, d) => key * extent + points[d * nSamples + s], 0))
          const repeats = new Map<number, number>()
          for (const key of keys) repeats.set(key, (repeats.get(key) ?? 0) + 1)
          dcf = own(() => dcf.div(tensor(Float32Array.from(keys, (key) => repeats.get(key)!), { shape: k.shape.slice(1) })))
        } else {
          const factor = own(await dcfFunction(k, directions))
          dcf = own(() => dcf.mul(factor))
        }
      }
      // axes along which no direction changes are repeats of the same samples
      const nRepeats = sizeOf(sampleShape) / sizeOf(broadcastShapes(...ks.map((k) => k.shape)))
      results.push(own(() => dcf.div(nRepeats).expand(sampleShape)))
    }
    return own(() => stack(results).reshape(traj.shape))
  })
}

/**
 * Density compensation data.
 *
 * The values weight each k-space sample by the k-space volume it represents, which compensates for the varying
 * sampling density of a non-Cartesian trajectory in an adjoint reconstruction.
 */
export class DcfData extends Dataclass {
  /**
   * Real density compensation values with shape `(*other, coils, k2, k1, k0)`. The values calculated from a
   * trajectory have a singleton coil dimension and broadcast over the coils of the data.
   */
  data: Tensor

  /**
   * @param data - Density compensation values, shape `(*other, coils, k2, k1, k0)`.
   */
  constructor(data: Tensor) {
    super()
    this.data = data
  }

  /**
   * Calculate the density compensation of a trajectory with the Voronoi method.
   *
   * Directions that are sampled independently of the others are compensated on their own, see `dcf1d`, the others
   * as a 2D or 3D trajectory, see `dcf2d3dVoronoi`, and the weights are multiplied. Cartesian directions are only
   * compensated for repeated samples, also if they are undersampled. Computed on the host.
   *
   * @param traj - Trajectory to calculate the density compensation for. It can be broadcasted or dense.
   * @returns The density compensation with the shape of the trajectory, `(*other, 1, k2, k1, k0)`, stored with
   *   singletons along repeated dimensions.
   */
  static async fromTrajVoronoi(traj: KTrajectory): Promise<DcfData> {
    const voronoi = (k: Tensor): Promise<Tensor> => {
      if (k.shape[0] === 1) return dcf1d(k.select(0, 0))
      return dcf2d3dVoronoi(k)
    }
    return DcfData.create(await separableDcf(traj, voronoi))
  }

  /**
   * Calculate the gridding-based Pipe density compensation of a trajectory.
   *
   * See `dcfPipe` for kernel and normalization. Constant coordinate directions are ignored and directions that are
   * sampled independently are separable factors, including Cartesian readouts in mixed trajectories. Cartesian
   * directions are only compensated for repeated samples, also if they are undersampled. Singleton sample axes
   * contribute a factor of one. Computed on the host.
   *
   * @param traj - Trajectory in units of the encoded grid, broadcasted or dense. Leading dimensions are independent
   *   geometries; the coil dimension has to be a singleton.
   * @param encodingMatrix - Encoded matrix sizes in z, y, x.
   * @param options.nIterations - Number of Pipe iterations, at least one. Default 10.
   * @param options.oversampling - Oversampling of the gridding, at least one. Default 2.
   * @returns The density compensation with the shape of the trajectory, `(*other, 1, k2, k1, k0)`, stored with
   *   singletons along repeated dimensions.
   * @throws If the coil dimension of the trajectory is not a singleton or a matrix size is below 1.
   */
  static async fromTrajPipe(traj: KTrajectory, encodingMatrix: SpatialDimension<number>, options: { nIterations?: number; oversampling?: number } = {}): Promise<DcfData> {
    if (traj.shape.at(-4) !== 1) throw new Error('Pipe DCF requires a singleton trajectory coil dimension.')
    if (encodingMatrix.zyx.some((size) => size < 1)) throw new Error('encodingMatrix sizes must be positive.')
    const pipe = (k: Tensor, directions: number[]): Promise<Tensor> => dcfPipe(k, directions.map((i) => encodingMatrix.zyx[i]), options)
    return DcfData.create(await separableDcf(traj, pipe))
  }

  /**
   * Create a density compensation operator.
   *
   * @returns The operator that multiplies k-space data `(*other, coils, k2, k1, k0)` with the values.
   */
  asOperator(): DensityCompensationOp {
    return new DensityCompensationOp(this.data)
  }
}

registerMr2('DcfData', (fields) => new DcfData(fields.data))
