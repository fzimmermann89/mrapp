import { broadcastShapes } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { ElementaryProximableFunctional, throwIfNegativeOrComplex } from '../Functional.ts'

/**
 * Functional for the squared L2 norm `f(x) = || W (x - b) ||_2^2`.
 *
 * `W` is the `weight`, a scalar or a tensor that corresponds to a (block-) diagonal operator applied to the input, and
 * `b` the `target`. A weight is, for example, useful for non-Cartesian reconstructions with a density compensation as
 * preconditioner in k-space, for masking of image data or for spatially varying regularization weights.
 *
 * The norm is summed over `dims`; all other dimensions are batch dimensions. In most cases consider setting `divideByN`
 * to be independent of the size of the input, or use `MSE`.
 */
export class L2NormSquared extends ElementaryProximableFunctional {
  /**
   * Compute the squared L2 norm `|| weight * (x - target) ||_2^2`.
   *
   * @param x - Input tensor, real or complex.
   * @returns The sum, or with `divideByN` the mean, of `|weight * (x - target)|^2` over `dims`, as a real tensor. With
   *   `keepdim` the dimensions `dims` are kept with size one, otherwise they are removed.
   */
  forward(x: Tensor): Tensor {
    return this.reduce(this.weight.mul(x.sub(this.target)).abs().square())
  }

  /**
   * Apply the proximal mapping of the squared L2 norm.
   *
   * @param x - Input tensor.
   * @param sigma - Scaling factor, real and positive.
   * @returns `(x + s * target) / (1 + s)` with `s = 2 * sigma * |weight|^2`, divided by the number of elements along
   *   `dims` with `divideByN`.
   * @throws If `sigma` is a negative number or a complex tensor.
   */
  prox(x: Tensor, sigma: number | Tensor = 1): Tensor {
    throwIfNegativeOrComplex(sigma)
    const shape = broadcastShapes(x.shape, this.target.shape, this.weight.shape)
    const scale = this.divideByCount(this.weight.conj().mul(this.weight).mul(2).mul(sigma), shape)
    return x.add(scale.mul(this.target)).div(scale.add(1))
  }

  /**
   * Apply the proximal mapping of the convex conjugate of the squared L2 norm.
   *
   * @param x - Input tensor.
   * @param sigma - Scaling factor, real and positive.
   * @returns `s * (x - sigma * target) / (s + sigma)` with `s = 2 * |weight|^2`, divided by the number of elements
   *   along `dims` with `divideByN`.
   * @throws If `sigma` is a negative number or a complex tensor.
   */
  override proxConvexConj(x: Tensor, sigma: number | Tensor = 1): Tensor {
    throwIfNegativeOrComplex(sigma)
    const shape = broadcastShapes(x.shape, this.target.shape, this.weight.shape)
    const scale = this.divideByCount(this.weight.conj().mul(this.weight), shape).mul(2)
    return scale.mul(x.sub(this.target.mul(sigma))).div(scale.add(sigma))
  }
}
