import { Tensor, isFloating, stack, tidy, where } from '../tensor/index.ts'
import { Dataclass, registerMr2 } from './Dataclass.ts'
import type { SpatialDimension } from './SpatialDimension.ts'
import { TrajType } from './enums.ts'

export interface KTrajectoryOptions {
  /** Tolerance of how close trajectory positions have to be to integer grid points. Default 1e-3. */
  gridDetectionTolerance?: number
  /** Tolerance for repeat detection by `KTrajectory.create`; with `null` the tolerance of all containers is used. Default 1e-3. */
  repeatDetectionTolerance?: number | null
}

export type AxesOrder = 'zxy' | 'zyx' | 'yxz' | 'yzx' | 'xyz' | 'xzy'

/**
 * K-space trajectory.
 *
 * The three tensors have shape `(*other, coils=1, k2, k1, k0)` or broadcast to it; dimensions along which a
 * coordinate does not change are singletons. The constructor takes the tensors as they are. Use
 * `KTrajectory.create` to reduce repeated dimensions to singletons.
 */
export class KTrajectory extends Dataclass {
  /** Trajectory in z direction / phase encoding direction k2 if Cartesian. */
  kz: Tensor
  /** Trajectory in y direction / phase encoding direction k1 if Cartesian. */
  ky: Tensor
  /** Trajectory in x direction / readout direction k0 if Cartesian. */
  kx: Tensor
  gridDetectionTolerance: number
  repeatDetectionTolerance: number | null

  constructor(kz: Tensor, ky: Tensor, kx: Tensor, options: KTrajectoryOptions = {}) {
    super()
    const asFloat = (k: Tensor): Tensor => (isFloating(k.dtype) ? k : k.cast('float32'))
    this.kz = asFloat(kz)
    this.ky = asFloat(ky)
    this.kx = asFloat(kx)
    this.gridDetectionTolerance = options.gridDetectionTolerance ?? 1e-3
    this.repeatDetectionTolerance = options.repeatDetectionTolerance === undefined ? 1e-3 : options.repeatDetectionTolerance
    let shape: number[]
    try {
      shape = this.shape
    } catch {
      throw new Error('The k-space trajectory dimensions must be broadcastable.')
    }
    if (shape.length < 5) throw new Error('The k-space trajectory tensors should each have at least 5 dimensions.')
  }

  /** Reduce dimensions along which the values repeat to singletons, by default with `repeatDetectionTolerance`. */
  override reduceRepeats(tol = this.repeatDetectionTolerance ?? 1e-6, dims?: readonly number[], recurse = true): Promise<this> {
    return super.reduceRepeats(tol, dims, recurse)
  }

  /**
   * Create from a tensor with the three coordinates stacked along `stackDim`, in the order `axesOrder`.
   *
   * With `scalingMatrix` each coordinate is rescaled to the range `[-size / 2, size / 2]`.
   */
  static async fromTensor(
    data: Tensor,
    options: KTrajectoryOptions & { stackDim?: number; axesOrder?: AxesOrder; scalingMatrix?: SpatialDimension<number> } = {},
  ): Promise<KTrajectory> {
    const { stackDim = 0, axesOrder = 'zyx', scalingMatrix, repeatDetectionTolerance = 1e-6, gridDetectionTolerance = 1e-3 } = options
    const ks = data.unbind(stackDim)
    let [kz, ky, kx] = [...'zyx'].map((axis) => ks[axesOrder.indexOf(axis)])
    const rescale = (k: Tensor, size: number): Tensor => {
      const maxAbsRange = k.abs().max().mul(2)
      if (size < 2) return k.mul(0)
      return where(maxAbsRange.lt(1e-6), 0, k.mul(size).div(maxAbsRange))
    }
    if (scalingMatrix) [kz, ky, kx] = [rescale(kz, scalingMatrix.z), rescale(ky, scalingMatrix.y), rescale(kx, scalingMatrix.x)]
    return KTrajectory.create(kz, ky, kx, { repeatDetectionTolerance, gridDetectionTolerance })
  }

  /** Type of the trajectory along kz-ky-kx, as bit flags of `TrajType`. Reads values back. */
  async typeAlongKzyx(): Promise<[TrajType, TrajType, TrajType]> {
    return (await this.trajTypes(this.gridDetectionTolerance))[0]
  }

  /** Type of the trajectory along k2-k1-k0, as bit flags of `TrajType`. Reads values back. */
  async typeAlongK210(): Promise<[TrajType, TrajType, TrajType]> {
    return (await this.trajTypes(this.gridDetectionTolerance))[1]
  }

  /** The trajectory types along kz-ky-kx and along k2-k1-k0. */
  async trajTypes(tolerance: number): Promise<[[TrajType, TrajType, TrajType], [TrajType, TrajType, TrajType]]> {
    const flags = tidy(() => stack([this.kz, this.ky, this.kx].map((ks) => ks.sub(ks.round()).abs().le(tolerance).all())))
    const onGrid = await flags.data()
    flags.dispose()
    const matrix = [this.kz, this.ky, this.kx].map((ks, ind) =>
      [-3, -2, -1].map((dim) => {
        let type: number = onGrid[ind] ? TrajType.ONGRID : TrajType.NONE
        if (ks.shape.at(dim) === 1) type |= TrajType.SINGLEVALUE | TrajType.ONGRID
        return type
      }),
    )
    const and = (values: number[]): number => values.reduce((a, b) => a & b)
    const typeZyx = matrix.map(and) as [TrajType, TrajType, TrajType]
    const type210 = [0, 1, 2].map((dim) => and(matrix.map((row) => row[dim]))) as [TrajType, TrajType, TrajType]
    return [typeZyx, type210]
  }

  /** The trajectory as one tensor with the coordinates (kz, ky, kx) stacked along `stackDim`. */
  asTensor(stackDim = 0): Tensor {
    const shape = this.shape
    return stack(
      [this.kz, this.ky, this.kx].map((k) => k.expand(shape)),
      stackDim,
    )
  }
}

// Python does not save fields that are `None`: a file without the tolerance was saved without repeat detection
registerMr2('KTrajectory', (fields) => new KTrajectory(fields.kz, fields.ky, fields.kx, { ...fields, repeatDetectionTolerance: fields.repeatDetectionTolerance ?? null }))
