import { broadcastShapes, promote } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { ElementaryProximableFunctional, throwIfNegativeOrComplex } from '../Functional.ts'

/**
 * Functional for the L1 norm `f(x) = || W (x - b) ||_1`.
 *
 * `W` is the `weight`, a scalar or a tensor that corresponds to a (block-) diagonal operator applied to the input, and
 * `b` the `target`. The norm is summed over `dims`; all other dimensions are batch dimensions. In most cases consider
 * setting `divideByN` to be independent of the size of the input.
 */
export class L1Norm extends ElementaryProximableFunctional {
  /**
   * Compute the L1 norm `|| weight * (x - target) ||_1`.
   *
   * @param x - Input tensor, real or complex.
   * @returns The sum, or with `divideByN` the mean, of `|weight * (x - target)|` over `dims`, as a real tensor. With
   *   `keepdim` the dimensions `dims` are kept with size one, otherwise they are removed.
   */
  forward(x: Tensor): Tensor {
    return this.reduce(this.weight.mul(x.sub(this.target)).abs())
  }

  /**
   * Apply the proximal mapping of the L1 norm: soft thresholding of `x - target` by `sigma * |weight|`.
   *
   * Complex values keep their phase and their magnitude is reduced. With `divideByN` the threshold is divided by the
   * number of elements along `dims`.
   *
   * @param x - Input tensor.
   * @param sigma - Scaling factor, real and positive.
   * @returns `target + sgn(x - target) * max(|x - target| - sigma * |weight|, 0)`, in the broadcast shape of `x`,
   *   `weight` and `target`.
   * @throws If `sigma` is a negative number or a complex tensor.
   */
  prox(x: Tensor, sigma: number | Tensor = 1): Tensor {
    throwIfNegativeOrComplex(sigma)
    const diff = x.sub(this.target)
    const scaled = this.weight.mul(sigma)
    const threshold = this.divideByCount(scaled, broadcastShapes(x.shape, scaled.shape))
    const out = diff.sgn().mul(diff.abs().sub(threshold.abs()).relu()).add(this.target)
    return out.cast(promote(threshold.dtype, out.dtype))
  }

  /**
   * Apply the proximal mapping of the convex conjugate of the L1 norm: the projection of `x - sigma * target` onto the
   * ball of radius `|weight|` of the maximum norm.
   *
   * With `divideByN` the radius is divided by the number of elements along `dims`.
   *
   * @param x - Input tensor.
   * @param sigma - Scaling factor, real and positive.
   * @returns `sgn(d) * min(|d|, |weight|)` with `d = x - sigma * target`.
   * @throws If `sigma` is a negative number or a complex tensor.
   */
  override proxConvexConj(x: Tensor, sigma: number | Tensor = 1): Tensor {
    throwIfNegativeOrComplex(sigma)
    const diff = x.sub(this.target.mul(sigma))
    const threshold = this.divideByCount(this.weight.abs(), broadcastShapes(x.shape, this.weight.shape))
    const out = diff.sgn().mul(diff.abs().minimum(threshold.abs()))
    return out.cast(promote(threshold.dtype, out.dtype))
  }
}
