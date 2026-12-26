import { TrajType } from '../data/enums.ts'
import type { KTrajectory } from '../data/KTrajectory.ts'
import { SpatialDimension } from '../data/SpatialDimension.ts'
import { arange, full, ones, sizeOf, tensor, tidy, tidyAsync, where } from '../tensor/index.ts'
import type { Shape, Tensor } from '../tensor/index.ts'
import { reduceRepeat } from '../utils/reduceRepeat.ts'
import { unsqueezeRight } from '../utils/reshape.ts'
import { LinearOperator } from './LinearOperator.ts'

/**
 * The coordinates of a k-space trajectory, for operators that do not need its type.
 *
 * `kz`, `ky` and `kx` have the broadcastable shapes `(*other, 1, k2, k1, k0)` and are given in units of k-space
 * points, i.e. a Cartesian trajectory of an encoding matrix `n` covers `-n/2, ..., n/2 - 1`.
 */
export interface KTrajectoryLike {
  /** Coordinate along z. */
  kz: Tensor
  /** Coordinate along y. */
  ky: Tensor
  /** Coordinate along x. */
  kx: Tensor
}

/**
 * Cartesian Sampling Operator.
 *
 * Selects the acquired points `(*other, coils, k2, k1, k0)` from a sorted Cartesian k-space
 * `(*other, coils, k2_enc, k1_enc, k0_enc)` based on the trajectory. The adjoint sorts the data into the Cartesian
 * grid; repeated samples are summed and points that were not acquired are zero.
 *
 * The operator reads the trajectory during setup and is made with `await CartesianSamplingOp.create(...)`.
 */
export class CartesianSamplingOp extends LinearOperator {
  /** Broadcast shape of the trajectory, `(*other, 1, k2, k1, k0)`. */
  readonly trajectoryShape: Shape
  /** Shape of the sorted k-space. */
  readonly sortedGridShape: SpatialDimension
  /** False if the acquired data is already sorted. */
  readonly needsIndexing: boolean
  /** Sampling counts of the sorted k-space with repeated dimensions reduced, `null` without indexing. */
  readonly mask: Tensor | null
  /** For each acquired point inside the encoding matrix its position in the sorted k-space of all `other`. */
  private readonly fftIdx: Tensor
  /** Positions of the acquired points inside the encoding matrix, if some are outside. */
  private readonly insideEncodingMatrixIdx: Tensor | null

  /** Use `CartesianSamplingOp.create`. */
  private constructor(
    trajectoryShape: Shape,
    sortedGridShape: SpatialDimension,
    fftIdx: Int32Array,
    insideEncodingMatrixIdx: Int32Array | null,
    needsIndexing: boolean,
    mask: Tensor | null,
  ) {
    super()
    this.trajectoryShape = trajectoryShape
    this.sortedGridShape = sortedGridShape
    this.needsIndexing = needsIndexing
    this.fftIdx = tensor(fftIdx)
    this.insideEncodingMatrixIdx = insideEncodingMatrixIdx && tensor(insideEncodingMatrixIdx)
    this.mask = mask
  }

  /**
   * Create the operator for a trajectory.
   *
   * Points of the trajectory outside of the encoding matrix are ignored, with a warning.
   *
   * @param encodingMatrix - Shape of the encoded k-space. Only the values in directions with a Cartesian trajectory are
   *   used; they give the shape of the sorted k-space, the domain of the operator.
   * @param traj - The k-space trajectory describing at which frequencies data is sampled. Its broadcast shape is the
   *   shape of the acquired data, the range of the operator.
   * @returns The sampling operator.
   */
  static async create(encodingMatrix: SpatialDimension, traj: KTrajectory): Promise<CartesianSamplingOp> {
    const typeKzyx = await traj.typeAlongKzyx()
    const trajectoryShape = traj.shape
    const [other, acquired] = [trajectoryShape.slice(0, -3), trajectoryShape.slice(-3)]
    // directions that are not on a grid or not encoded are not reordered and keep the shape of the data
    const onGrid = encodingMatrix.zyx.map((n, d) => Boolean(typeKzyx[d] & TrajType.ONGRID) && !(typeKzyx[d] & TrajType.SINGLEVALUE && n === 1))
    const grid = encodingMatrix.zyx.map((n, d) => (onGrid[d] ? n : acquired[d]))
    const kidxTensor = tidy(() => {
      const [kzIdx, kyIdx, kxIdx] = [traj.kz, traj.ky, traj.kx].map((k, d) => {
        if (onGrid[d]) return k.round().cast('int32').add(grid[d] >> 1)
        return unsqueezeRight(arange(0, acquired[d], 1, 'int32'), 2 - d)
      })
      const insideEncodingMatrix = [kzIdx, kyIdx, kxIdx].map((idx, d) => idx.ge(0).logicalAnd(idx.lt(grid[d]))).reduce((a, b) => a.logicalAnd(b))
      const kidx = kzIdx.mul(grid[1] * grid[2]).add(kyIdx.mul(grid[2])).add(kxIdx)
      const otherOffset = arange(0, sizeOf(other), 1, 'int32').reshape([...other, 1, 1, 1]).mul(sizeOf(grid))
      return where(insideEncodingMatrix, kidx.add(otherOffset), full([], -1, 'int32')).expand(trajectoryShape)
    })
    const kidx = (await kidxTensor.data()) as Int32Array
    kidxTensor.dispose()
    let fftIdx = kidx
    let insideEncodingMatrixIdx: Int32Array | null = null
    if (kidx.includes(-1)) {
      console.warn('K-space points lie outside of the encodingMatrix and will be ignored. Increase the encodingMatrix to include these points.')
      insideEncodingMatrixIdx = Int32Array.from(kidx.keys()).filter((p) => kidx[p] >= 0)
      fftIdx = insideEncodingMatrixIdx.map((p) => kidx[p])
    }
    const sorted = kidx.every((idx, p) => p % sizeOf(acquired) === 0 || idx === kidx[p - 1] + 1)
    const needsIndexing = !sorted || acquired.some((n, d) => n !== grid[d]) || insideEncodingMatrixIdx !== null
    let mask: Tensor | null = null
    if (needsIndexing) {
      mask = await tidyAsync(async (own) => {
        const counts = own(() => ones([fftIdx.length]).indexAdd(0, fftIdx, sizeOf(other) * sizeOf(grid)).reshape([...other, ...grid]))
        return own(await reduceRepeat(counts)).copy()
      })
    }
    const sortedGridShape = SpatialDimension.fromZYX(grid as [number, number, number])
    return new CartesianSamplingOp(trajectoryShape, sortedGridShape, fftIdx, insideEncodingMatrixIdx, needsIndexing, mask)
  }

  /**
   * Apply `fn` along the flattened dimensions `(*varying, k2, k1, k0)` of `x`, where `varying` are the dimensions
   * along which the trajectory changes, and unflatten the result with the last three dimensions of size `shape`.
   */
  private alongSamples(x: Tensor, shape: Shape, fn: (flat: Tensor) => Tensor): Tensor {
    const other = this.trajectoryShape.slice(0, -3)
    const first = x.rank - 3 - other.length
    const varying = other.flatMap((n, d) => (n === 1 ? [] : [first + d]))
    const moved = varying.map((_, k) => k - 3 - varying.length)
    const expanded = x.expand(x.shape.map((n, d) => (varying.includes(d) ? other[d - first] : n)))
    const flat = expanded.moveaxis(varying, moved).flatten(-3 - varying.length)
    const sizes = varying.map((d) => expanded.shape[d])
    return fn(flat).unflatten(-1, [...sizes, ...shape]).moveaxis(moved, varying)
  }

  /**
   * Select the acquired k-space points from the sorted k-space.
   *
   * @param x - k-space, fully sampled or zero filled and sorted in the Cartesian dimensions, with shape
   *   `(*other, coils, k2_enc, k1_enc, k0_enc)`.
   * @returns The selected k-space data in the acquired shape `(*other, coils, k2, k1, k0)` described by the trajectory.
   *   Points outside of the encoding matrix are zero.
   * @throws If the last three dimensions of `x` are not `sortedGridShape`.
   */
  forward(x: Tensor): Tensor {
    if (this.sortedGridShape.zyx.some((n, d) => n !== x.shape.at(d - 3))) throw new Error('k-space data shape mismatch')
    if (!this.needsIndexing) return x
    const xReshaped = this.alongSamples(x, this.trajectoryShape.slice(-3), (xKflat) => {
      const xIndexed = xKflat.indexSelect(-1, this.fftIdx)
      if (this.insideEncodingMatrixIdx === null) return xIndexed
      return xIndexed.indexAdd(-1, this.insideEncodingMatrixIdx, sizeOf(this.trajectoryShape))
    })
    return xReshaped
  }

  /**
   * Sort acquired data into the Cartesian k-space.
   *
   * @param y - k-space data in the acquired shape `(*other, coils, k2, k1, k0)`.
   * @returns k-space data sorted into the grid `(*other, coils, k2_enc, k1_enc, k0_enc)`. Points that were not acquired
   *   are zero and repeated samples are summed.
   * @throws If the last three dimensions of `y` are not those of the trajectory.
   */
  adjoint(y: Tensor): Tensor {
    if (this.trajectoryShape.slice(-3).some((n, d) => n !== y.shape.at(d - 3))) throw new Error('k-space data shape mismatch')
    if (!this.needsIndexing) return y
    const size = sizeOf(this.trajectoryShape.slice(0, -3)) * sizeOf(this.sortedGridShape.zyx)
    const yReshaped = this.alongSamples(y, this.sortedGridShape.zyx, (yKflat) => {
      if (this.insideEncodingMatrixIdx === null) return yKflat.indexAdd(-1, this.fftIdx, size)
      return yKflat.indexSelect(-1, this.insideEncodingMatrixIdx).indexAdd(-1, this.fftIdx, size)
    })
    return yReshaped
  }

  /** The Gram operator, which weights each point of the sorted k-space by its number of samples. */
  override get gram(): CartesianMaskingOp {
    return CartesianMaskingOp.fromSamplingOp(this)
  }
}

/**
 * Cartesian Masking Operator.
 *
 * The composition `CartesianSamplingOp.H @ CartesianSamplingOp`, which weights the points of a sorted Cartesian k-space
 * by their sampling counts and so sets all points that were not sampled to zero.
 */
export class CartesianMaskingOp extends LinearOperator {
  /** Sampling counts that broadcast with `(*other, coils, k2_enc, k1_enc, k0_enc)`, or `null` for no masking. */
  readonly mask: Tensor | null

  /**
   * @param mask - Sampling counts that broadcast with `(*other, coils, k2_enc, k1_enc, k0_enc)`, or `null` for an
   *   operator that does nothing.
   */
  constructor(mask: Tensor | null) {
    super()
    this.mask = mask && mask.cast('float32')
  }

  /**
   * Create the masking operator for a trajectory.
   *
   * @param traj - The k-space trajectory.
   * @param encodingMatrix - Shape of the encoded k-space.
   * @returns The Gram operator of the `CartesianSamplingOp` of the trajectory.
   */
  static async fromTrajectory(traj: KTrajectory, encodingMatrix: SpatialDimension): Promise<CartesianMaskingOp> {
    return CartesianMaskingOp.fromSamplingOp(await CartesianSamplingOp.create(encodingMatrix, traj))
  }

  /**
   * Create the masking operator of a sampling operator.
   *
   * @param samplingOp - The Cartesian sampling operator.
   * @returns Its Gram operator. Dimensions of the mask along which the sampling does not change are singleton.
   */
  static fromSamplingOp(samplingOp: CartesianSamplingOp): CartesianMaskingOp {
    return new CartesianMaskingOp(samplingOp.mask)
  }

  /**
   * Apply the mask.
   *
   * @param x - Sorted k-space data with shape `(*other, coils, k2_enc, k1_enc, k0_enc)`.
   * @returns `x` multiplied with the sampling counts, or `x` itself without a mask.
   */
  forward(x: Tensor): Tensor {
    if (this.mask === null) return x
    return x.mul(this.mask)
  }

  /**
   * Apply the mask. The operator is self-adjoint, as the mask is real.
   *
   * @param y - Sorted k-space data.
   * @returns `y` multiplied with the sampling counts.
   */
  adjoint(y: Tensor): Tensor {
    return this.forward(y)
  }

  /** The adjoint, which is the operator itself. */
  override get H(): this {
    return this
  }
}
