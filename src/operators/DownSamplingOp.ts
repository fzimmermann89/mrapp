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
  static override adjointAsBackward = true
  readonly dim: readonly number[]
  readonly domainShape: readonly number[]
  readonly rangeShape: readonly number[]
  readonly alignCorners: boolean

  /**
   * `domainShape` is the high-resolution and `rangeShape` the low-resolution shape along the dimensions `dim`.
   * With `alignCorners` the first and last samples of domain and range coincide; otherwise the edges of the
   * first and last pixels do.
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

  /** Downsample `x` from `domainShape` to `rangeShape` along `dim`. */
  forward(x: Tensor): Tensor {
    const dim = normalizeIndices(x.rank, this.dim)
    dim.forEach((d, k) => {
      if (x.shape[d] !== this.domainShape[k]) throw new Error(`Expected domain size ${this.domainShape[k]} along dimension ${d}, got ${x.shape[d]}.`)
    })
    return interpolate(x, this.rangeShape, dim, 'linear', { alignCorners: this.alignCorners })
  }

  /** Distribute `x` from `rangeShape` to `domainShape` along `dim`. */
  adjoint(x: Tensor): Tensor {
    const dim = normalizeIndices(x.rank, this.dim)
    dim.forEach((d, k) => {
      if (x.shape[d] !== this.rangeShape[k]) throw new Error(`Expected range size ${this.rangeShape[k]} along dimension ${d}, got ${x.shape[d]}.`)
    })
    return dim.reduce((y, d, k) => resizeMatrix('linear', this.domainShape[k], this.rangeShape[k], this.alignCorners).H.matvec(y, d), x)
  }
}
