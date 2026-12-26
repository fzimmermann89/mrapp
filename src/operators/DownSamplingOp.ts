import type { Tensor } from '../tensor/index.ts'
import { interpolate, resizeMatrix } from '../utils/interpolate.ts'
import { normalizeIndices } from '../utils/reshape.ts'
import { LinearOperator } from './LinearOperator.ts'

/**
 * Downsampling by linear interpolation.
 *
 * The forward maps from the high-resolution domain to the low-resolution range. The adjoint maps back with the
 * adjoint of the linear interpolation.
 */
export class DownSamplingOp extends LinearOperator {
  /** The adjoint is used as the backward of the forward, instead of differentiating the interpolation. */
  static override adjointAsBackward = true
  /** Dimensions that are downsampled. */
  readonly dim: readonly number[]
  /** High-resolution shape along `dim`. */
  readonly domainShape: readonly number[]
  /** Low-resolution shape along `dim`. */
  readonly rangeShape: readonly number[]
  /** Whether the first and last samples of domain and range coincide. */
  readonly alignCorners: boolean

  /**
   * @param dim - Dimension or dimensions to downsample.
   * @param domainShape - High-resolution shape along `dim`.
   * @param rangeShape - Low-resolution shape along `dim`.
   * @param alignCorners - Geometric convention of the interpolation. If set, the first and last samples of domain and
   *   range coincide; otherwise the edges of the first and last pixels do.
   * @throws If `dim`, `domainShape` and `rangeShape` differ in length or if a size is not positive.
   */
  constructor(dim: number | readonly number[], domainShape: readonly number[], rangeShape: readonly number[], alignCorners = false) {
    super()
    this.dim = [dim].flat()
    this.domainShape = domainShape
    this.rangeShape = rangeShape
    this.alignCorners = alignCorners
    if (this.dim.length !== domainShape.length || this.dim.length !== rangeShape.length) {
      throw new Error('dim, domainShape, and rangeShape must have the same length.')
    }
    if ([...domainShape, ...rangeShape].some((size) => size <= 0)) throw new Error('domainShape and rangeShape entries must be positive.')
  }

  /**
   * Downsample `x` from `domainShape` to `rangeShape` along `dim` by linear interpolation.
   *
   * @param x - Tensor with the high-resolution shape `domainShape` along `dim`.
   * @returns The downsampled tensor with the low-resolution shape `rangeShape` along `dim`.
   * @throws If the shape of `x` along `dim` is not `domainShape`.
   */
  forward(x: Tensor): Tensor {
    const dim = normalizeIndices(x.rank, this.dim)
    dim.forEach((d, k) => {
      if (x.shape[d] !== this.domainShape[k]) throw new Error(`Expected domain size ${this.domainShape[k]} along dimension ${d}, got ${x.shape[d]}.`)
    })
    return interpolate(x, this.rangeShape, dim, 'linear', { alignCorners: this.alignCorners })
  }

  /**
   * Apply the adjoint of the linear interpolation, which distributes `x` from `rangeShape` to `domainShape` along
   * `dim`.
   *
   * @param x - Tensor with the low-resolution shape `rangeShape` along `dim`.
   * @returns Tensor with the high-resolution shape `domainShape` along `dim`.
   * @throws If the shape of `x` along `dim` is not `rangeShape`.
   */
  adjoint(x: Tensor): Tensor {
    const dim = normalizeIndices(x.rank, this.dim)
    dim.forEach((d, k) => {
      if (x.shape[d] !== this.rangeShape[k]) throw new Error(`Expected range size ${this.rangeShape[k]} along dimension ${d}, got ${x.shape[d]}.`)
    })
    return dim.reduce((y, d, k) => resizeMatrix('linear', this.domainShape[k], this.rangeShape[k], this.alignCorners).H.matvec(y, d), x)
  }
}
