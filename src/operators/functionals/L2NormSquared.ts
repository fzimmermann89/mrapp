import { broadcastShapes } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { ElementaryProximableFunctional, throwIfNegativeOrComplex } from '../Functional.ts'

/** Squared L2 norm `|| weight * (x - target) ||_2^2`, summed or averaged over `dims`. */
export class L2NormSquared extends ElementaryProximableFunctional {
  forward(x: Tensor): Tensor {
    return this.reduce(this.weight.mul(x.sub(this.target)).abs().square())
  }

  prox(x: Tensor, sigma: number | Tensor = 1): Tensor {
    throwIfNegativeOrComplex(sigma)
    const shape = broadcastShapes(x.shape, this.target.shape, this.weight.shape)
    const scale = this.divideByCount(this.weight.conj().mul(this.weight).mul(2).mul(sigma), shape)
    return x.add(scale.mul(this.target)).div(scale.add(1))
  }

  override proxConvexConj(x: Tensor, sigma: number | Tensor = 1): Tensor {
    throwIfNegativeOrComplex(sigma)
    const shape = broadcastShapes(x.shape, this.target.shape, this.weight.shape)
    const scale = this.divideByCount(this.weight.conj().mul(this.weight), shape).mul(2)
    return scale.mul(x.sub(this.target.mul(sigma))).div(scale.add(sigma))
  }
}
