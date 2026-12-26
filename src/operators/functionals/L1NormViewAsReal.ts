import { broadcastShapes, complexFrom, isComplex, promote } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { ElementaryProximableFunctional, throwIfNegativeOrComplex } from '../Functional.ts'

/**
 * L1 norm that treats a complex number as two real numbers: `|| weight * (x - target) ||_1` with separate
 * absolute values of real and imaginary part.
 *
 * The real part of a complex weight scales the real part and its imaginary part the imaginary part.
 */
export class L1NormViewAsReal extends ElementaryProximableFunctional {
  forward(x: Tensor): Tensor {
    const diff = x.sub(this.target)
    if (!isComplex(diff.dtype)) return this.reduce(this.weight.real().mul(diff).abs())
    let [real, imag] = [this.weight, this.weight]
    if (isComplex(this.weight.dtype)) [real, imag] = [this.weight.real(), this.weight.imag()]
    return this.reduce(real.mul(diff.real()).abs().add(imag.mul(diff.imag()).abs()))
  }

  /** Soft thresholding of the real and the imaginary part of `x - target`. */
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
