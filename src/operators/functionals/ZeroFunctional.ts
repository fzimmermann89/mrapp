import { Tensor, normalizeDim, promote, toReal, where, zeros } from '../../tensor/index.ts'
import { ElementaryProximableFunctional, throwIfNegativeOrComplex } from '../Functional.ts'

/**
 * The constant zero functional `f(x) = 0`.
 *
 * Its proximal mapping is the identity. Its convex conjugate is the indicator function of `{0}`, which is infinite
 * everywhere except at zero, so the proximal mapping of the conjugate is zero.
 */
export class ZeroFunctional extends ElementaryProximableFunctional {
  /**
   * Evaluate the zero functional.
   *
   * @param x - Input tensor.
   * @returns Zeros with the shape and real dtype a functional with this weight and target would return: the dimensions
   *   `dims` of `x` (by default all) are removed, or kept with size one with `keepdim`.
   * @throws If `dims` has repeated entries.
   */
  forward(x: Tensor): Tensor {
    const reduced = this.dims?.map((d) => normalizeDim(d, x.rank)) ?? x.shape.map((_, d) => d)
    if (new Set(reduced).size !== reduced.length) throw new Error(`Dimensions must be unique, got [${this.dims}]`)
    let shape = x.shape.map((n, d) => (reduced.includes(d) ? 1 : n))
    if (!this.keepdim) shape = x.shape.filter((_, d) => !reduced.includes(d))
    return zeros(shape, toReal(promote(x.dtype, this.weight.dtype, this.target.dtype)))
  }

  /**
   * Apply the proximal mapping, which is the identity for a constant functional.
   *
   * @param x - Input tensor.
   * @param sigma - Step size, real and not negative. It does not change the result.
   * @returns `x`, cast to the dtype promoted with weight and target.
   * @throws If `sigma` is a negative number or a complex tensor.
   */
  prox(x: Tensor, sigma: number | Tensor = 1): Tensor {
    throwIfNegativeOrComplex(sigma)
    return x.cast(promote(x.dtype, this.weight.dtype, this.target.dtype))
  }

  /**
   * Apply the proximal mapping of the convex conjugate.
   *
   * @param x - Input tensor.
   * @param sigma - Step size, real and not negative.
   * @returns Zeros in the shape of `x` where `sigma` is positive, and `x` where it is zero.
   * @throws If `sigma` is a negative number or a complex tensor.
   */
  override proxConvexConj(x: Tensor, sigma: number | Tensor = 1): Tensor {
    throwIfNegativeOrComplex(sigma)
    const condition = sigma instanceof Tensor ? sigma.eq(0) : sigma === 0
    return where(condition, x, 0).cast(promote(x.dtype, this.weight.dtype, this.target.dtype))
  }
}
