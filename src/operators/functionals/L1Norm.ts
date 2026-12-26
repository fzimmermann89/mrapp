import { broadcastShapes, promote } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { ElementaryProximableFunctional, throwIfNegativeOrComplex } from '../Functional.ts'

/** L1 norm `|| weight * (x - target) ||_1`, summed or averaged over `dims`. */
export class L1Norm extends ElementaryProximableFunctional {
  forward(x: Tensor): Tensor {
    return this.reduce(this.weight.mul(x.sub(this.target)).abs())
  }

  /** Soft thresholding of `x - target` by `sigma * |weight|`. */
  prox(x: Tensor, sigma: number | Tensor = 1): Tensor {
    throwIfNegativeOrComplex(sigma)
    const diff = x.sub(this.target)
    const scaled = this.weight.mul(sigma)
    const threshold = this.divideByCount(scaled, broadcastShapes(x.shape, scaled.shape))
    const out = diff.sgn().mul(diff.abs().sub(threshold.abs()).relu()).add(this.target)
    return out.cast(promote(threshold.dtype, out.dtype))
  }

  /** Projection of `x - sigma * target` onto the ball of radius `|weight|` of the maximum norm. */
  override proxConvexConj(x: Tensor, sigma: number | Tensor = 1): Tensor {
    throwIfNegativeOrComplex(sigma)
    const diff = x.sub(this.target.mul(sigma))
    const threshold = this.divideByCount(this.weight.abs(), broadcastShapes(x.shape, this.weight.shape))
    const out = diff.sgn().mul(diff.abs().minimum(threshold.abs()))
    return out.cast(promote(threshold.dtype, out.dtype))
  }
}
