import { broadcastShapes, complexFrom, isComplex, promote } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { ElementaryProximableFunctional, throwIfNegativeOrComplex } from '../Functional.ts'

/**
 * Functional for the L1 norm where the complex numbers are identified with `R^2`.
 *
 * Implements `f(x) = || W_r * Re(x - b) ||_1 + || W_i * Im(x - b) ||_1`, where `*` is the element-wise product and `b`
 * the `target`. For a real `weight` both `W_r` and `W_i` are the weight; for a complex weight they are its real and its
 * imaginary part.
 *
 * The norm is summed over `dims`. In most cases consider setting `divideByN` to be independent of the size of the
 * input.
 */
export class L1NormViewAsReal extends ElementaryProximableFunctional {
  /**
   * Compute the L1 norm with separate absolute values of real and imaginary part.
   *
   * @param x - Input tensor, real or complex.
   * @returns The sum, or with `divideByN` the mean, of `|W_r * Re(x - target)| + |W_i * Im(x - target)|` over `dims`.
   *   With `keepdim` the dimensions `dims` are kept with size one, otherwise they are removed.
   */
  forward(x: Tensor): Tensor {
    const diff = x.sub(this.target)
    if (!isComplex(diff.dtype)) return this.reduce(this.weight.real().mul(diff).abs())
    let [real, imag] = [this.weight, this.weight]
    if (isComplex(this.weight.dtype)) [real, imag] = [this.weight.real(), this.weight.imag()]
    return this.reduce(real.mul(diff.real()).abs().add(imag.mul(diff.imag()).abs()))
  }

  /**
   * Apply the proximal mapping: soft thresholding of the real part of `x - target` by `sigma * |W_r|` and of the
   * imaginary part by `sigma * |W_i|`.
   *
   * With `divideByN` the thresholds are divided by the number of elements along `dims`.
   *
   * @param x - Input tensor.
   * @param sigma - Scaling factor, real and positive.
   * @returns The thresholded tensor plus `target`.
   * @throws If `sigma` is a negative number or a complex tensor.
   */
  prox(x: Tensor, sigma: number | Tensor = 1): Tensor {
    throwIfNegativeOrComplex(sigma)
    const diff = x.sub(this.target)
    const threshold = this.divideByCount(this.weight.mul(sigma), broadcastShapes(x.shape, this.weight.shape))
    const shrink = (part: Tensor, by: Tensor): Tensor => part.sgn().mul(part.abs().sub(by.abs()).relu())
    let out = shrink(diff.real(), threshold.real())
    if (isComplex(diff.dtype)) {
      const thresholdImag = isComplex(this.weight.dtype) ? threshold.imag() : threshold
      out = complexFrom(out, shrink(diff.imag(), thresholdImag))
    }
    out = out.add(this.target)
    return out.cast(promote(threshold.dtype, out.dtype))
  }
}
