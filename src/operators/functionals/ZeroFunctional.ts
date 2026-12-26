import { Tensor, normalizeDim, promote, toReal, where, zeros } from '../../tensor/index.ts'
import { ElementaryProximableFunctional, throwIfNegativeOrComplex } from '../Functional.ts'

/** The constant zero functional. Its prox is the identity and the prox of its conjugate is zero. */
export class ZeroFunctional extends ElementaryProximableFunctional {
  /** Zeros with the shape and dtype a functional with this weight and target would return. */
  forward(x: Tensor): Tensor {
    const reduced = this.dims?.map((d) => normalizeDim(d, x.rank)) ?? x.shape.map((_, d) => d)
    if (new Set(reduced).size !== reduced.length) throw new Error(`Dimensions must be unique, got [${this.dims}]`)
    let shape = x.shape.map((n, d) => (reduced.includes(d) ? 1 : n))
    if (!this.keepdim) shape = x.shape.filter((_, d) => !reduced.includes(d))
    return zeros(shape, toReal(promote(x.dtype, this.weight.dtype, this.target.dtype)))
  }

  prox(x: Tensor, sigma: number | Tensor = 1): Tensor {
    throwIfNegativeOrComplex(sigma)
    return x.cast(promote(x.dtype, this.weight.dtype, this.target.dtype))
  }

  override proxConvexConj(x: Tensor, sigma: number | Tensor = 1): Tensor {
    throwIfNegativeOrComplex(sigma)
    const condition = sigma instanceof Tensor ? sigma.eq(0) : sigma === 0
    return where(condition, x, 0).cast(promote(x.dtype, this.weight.dtype, this.target.dtype))
  }
}
