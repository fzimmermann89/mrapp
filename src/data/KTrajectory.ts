import { Tensor, isFloating, stack, tidy, where } from '../tensor/index.ts'
import { Dataclass, registerMr2 } from './Dataclass.ts'
import type { SpatialDimension } from './SpatialDimension.ts'
import { TrajType } from './enums.ts'

/** Options of the constructor of `KTrajectory`. */
export interface KTrajectoryOptions {
  /** Tolerance of how close trajectory positions have to be to integer grid points. Default 1e-3. */
  gridDetectionTolerance?: number
  /**
   * Tolerance for repeat detection by `KTrajectory.create`: positions that differ by less count as identical.
   * With `null` the tolerance of all containers, 1e-6, is used. Default 1e-3.
   */
  repeatDetectionTolerance?: number | null
}

/** Order of the three coordinates in a stacked tensor; the convention of the library is `'zyx'`. */
export type AxesOrder = 'zxy' | 'zyx' | 'yxz' | 'yzx' | 'xyz' | 'xzy'

/**
 * K-space trajectory.
 *
 * Contains the trajectory in k-space along the three directions `kz`, `ky`, `kx`, i.e. describes where in k-space
 * each data point was acquired. The positions are in units of the encoded grid: a fully sampled direction with `n`
 * points covers `-n / 2` to `n / 2 - 1`.
 *
 * The three tensors have shape `(*other, coils=1, k2, k1, k0)` or broadcast to it, where `other` can span
 * several dimensions; dimensions along which a coordinate does not change are singletons. For a 2D Cartesian
 * trajectory, for example:
 * - `kx` changes along `k0` and is the frequency encoding,
 * - `ky` changes along `k1` and is the phase encoding,
 * - `kz` is zero with shape `(1, 1, 1, 1, 1)`.
 *
 * The constructor takes the tensors as they are. Use `await KTrajectory.create(kz, ky, kx)` to reduce repeated
 * dimensions to singletons. Trajectories are loaded from MR2 files with `fromFile`; from ISMRMRD files they are
 * read as part of `KData`.
 */
export class KTrajectory extends Dataclass {
  /** Trajectory in z direction / phase encoding direction k2 if Cartesian. Shape `(*other, coils=1, k2, k1, k0)`. */
  kz: Tensor
  /** Trajectory in y direction / phase encoding direction k1 if Cartesian. Shape `(*other, coils=1, k2, k1, k0)`. */
  ky: Tensor
  /** Trajectory in x direction / readout direction k0 if Cartesian. Shape `(*other, coils=1, k2, k1, k0)`. */
  kx: Tensor
  /** Tolerance of how close trajectory positions have to be to integer grid points. */
  gridDetectionTolerance: number
  /** Tolerance for repeat detection; `null` uses the tolerance of all containers. */
  repeatDetectionTolerance: number | null

  /**
   * @param kz - Trajectory in z direction, broadcastable to `(*other, coils=1, k2, k1, k0)`.
   * @param ky - Trajectory in y direction, broadcastable to the same shape.
   * @param kx - Trajectory in x direction, broadcastable to the same shape.
   * @param options - See {@link KTrajectoryOptions}.
   * @throws If the tensors are not broadcastable or their broadcasted shape has less than 5 dimensions.
   */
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

  /**
   * Reduce dimensions along which the positions repeat to singletons. Reads values back.
   *
   * @param tol - Positions that differ by at most this count as equal. Default: `repeatDetectionTolerance`.
   * @param dims - Dimensions that are considered, by default all.
   * @param recurse - Not used, as a trajectory has no nested containers.
   * @returns A new trajectory.
   */
  override reduceRepeats(tol = this.repeatDetectionTolerance ?? 1e-6, dims?: readonly number[], recurse = true): Promise<this> {
    return super.reduceRepeats(tol, dims, recurse)
  }

  /**
   * Create a trajectory from a tensor representation of the trajectory. Reads values back.
   *
   * Repeated dimensions are reduced to singletons.
   *
   * @param data - Tensor with the three coordinates stacked along `stackDim`; the other dimensions are
   *   `(*other, coils=1, k2, k1, k0)`.
   * @param options.stackDim - Dimension along which the directions are stacked. Default 0.
   * @param options.axesOrder - Order of the coordinates in the tensor. Default `'zyx'`.
   * @param options.repeatDetectionTolerance - Tolerance for detecting repeated dimensions. Trajectory points that
   *   differ by less count as identical. Default 1e-6.
   * @param options.gridDetectionTolerance - Tolerance for detecting whether trajectory points are on integer grid
   *   positions, applied after the rescaling. Default 1e-3.
   * @param options.scalingMatrix - If given, each coordinate is rescaled such that its largest absolute value is
   *   half of the matrix size in that direction; a direction of size 1 or without extent becomes zero. By default
   *   the trajectory is unchanged.
   * @returns The trajectory.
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

  /**
   * Type of the trajectory along kz-ky-kx. Reads values back.
   *
   * @returns Bit flags of `TrajType` for kz, ky and kx: `ONGRID` if all positions of the coordinate are integers
   *   within `gridDetectionTolerance`, `SINGLEVALUE` if the coordinate has a single value, which may lie off the grid.
   */
  async typeAlongKzyx(): Promise<[TrajType, TrajType, TrajType]> {
    return (await this.trajTypes(this.gridDetectionTolerance))[0]
  }

  /**
   * Type of the trajectory along k2-k1-k0. Reads values back.
   *
   * @returns Bit flags of `TrajType` for k2, k1 and k0: `SINGLEVALUE` if no coordinate changes along the
   *   dimension, `ONGRID` if all coordinates that change along it are on the grid.
   */
  async typeAlongK210(): Promise<[TrajType, TrajType, TrajType]> {
    return (await this.trajTypes(this.gridDetectionTolerance))[1]
  }

  /**
   * Types of the trajectory along kz-ky-kx and along k2-k1-k0. Reads values back.
   *
   * @param tolerance - How close positions have to be to integers to be on the grid.
   * @returns The flags for (kz, ky, kx) and for (k2, k1, k0).
   */
  async trajTypes(tolerance: number): Promise<[[TrajType, TrajType, TrajType], [TrajType, TrajType, TrajType]]> {
    const flags = tidy(() => stack([this.kz, this.ky, this.kx].map((ks) => ks.sub(ks.round()).abs().le(tolerance).all())))
    const onGrid = await flags.data()
    flags.dispose()
    // for each coordinate and k-space dimension: whether the coordinate changes along the dimension
    const changes = [this.kz, this.ky, this.kx].map((ks) => [-3, -2, -1].map((dim) => ks.shape.at(dim) !== 1))
    const type = (single: boolean, grid: boolean): number => (single ? TrajType.SINGLEVALUE : 0) | (grid ? TrajType.ONGRID : 0)
    const typeZyx = changes.map((along, k) => type(!along.includes(true), Boolean(onGrid[k]))) as [TrajType, TrajType, TrajType]
    const type210 = [0, 1, 2].map((dim) => {
      const changing = [0, 1, 2].filter((k) => changes[k][dim])
      return type(!changing.length, changing.every((k) => onGrid[k]))
    }) as [TrajType, TrajType, TrajType]
    return [typeZyx, type210]
  }

  /**
   * Tensor representation of the trajectory.
   *
   * @param stackDim - Dimension along which (kz, ky, kx) are stacked. Default 0.
   * @returns The coordinates, each expanded to the shape of the trajectory, with a new dimension of size 3.
   */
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
