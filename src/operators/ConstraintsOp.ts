import { complexFrom, isComplex } from '../tensor/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { Operator } from './Operator.ts'

/**
 * Beta scaled sigmoid `1 / (1 + exp(-beta * x))`.
 *
 * @param x - Real tensor.
 * @param beta - Steepness, 1 by default.
 * @returns Values in `(0, 1)`.
 */
export const sigmoid = (x: Tensor, beta = 1): Tensor => x.mul(beta).sigmoid()

/**
 * Inverse of `sigmoid`: `(log(x) - log(1 - x)) / beta`.
 *
 * @param x - Real tensor with values in `(0, 1)`.
 * @param beta - Steepness used by the sigmoid.
 * @returns The unconstrained values.
 */
export const sigmoidInverse = (x: Tensor, beta = 1): Tensor => x.log().sub(x.neg().log1p()).div(beta)

/**
 * Beta scaled softplus `log(1 + exp(beta * x)) / beta`, computed without overflow for large `beta * x`.
 *
 * @param x - Real tensor.
 * @param beta - Steepness, 1 by default.
 * @returns Positive values.
 */
export function softplus(x: Tensor, beta = 1): Tensor {
  const scaled = x.mul(beta)
  return scaled.relu().add(scaled.abs().neg().exp().log1p()).div(beta)
}

/**
 * Inverse of `softplus`: `x + log(1 - exp(-beta * x)) / beta`.
 *
 * @param x - Real tensor with positive values.
 * @param beta - Steepness used by the softplus.
 * @returns The unconstrained values.
 */
export const softplusInverse = (x: Tensor, beta = 1): Tensor => x.add(x.mul(-beta).expm1().neg().log().div(beta))

/** Lower and upper bound of one tensor. `null` or an infinite value leaves a side unconstrained. */
export type Bounds = readonly [lower: number | null, upper: number | null]

/**
 * Element-wise transformation of unconstrained real values to ranges.
 *
 * Bounds are applied in the order of the input tensors; if there are more inputs than bounds, the remaining tensors
 * pass through unchanged. A sigmoid is used for a tensor that is bounded from below and above, and a softplus for a
 * tensor that is bounded from one side. For complex tensors the bounds apply to real and imaginary part separately:
 * bounds `(a, b)` constrain a complex number to the rectangle with the corners `a + ai`, `a + bi`, `b + ai` and
 * `b + bi`.
 */
export class ConstraintsOp extends Operator<Tensor[], Tensor[]> {
  /** Lower bound per input, `-Infinity` if unconstrained. */
  readonly lowerBounds: readonly number[]
  /** Upper bound per input, `Infinity` if unconstrained. */
  readonly upperBounds: readonly number[]
  /** Steepness of the sigmoid used for inputs with two bounds. */
  readonly betaSigmoid: number
  /** Steepness of the softplus used for inputs with one bound. */
  readonly betaSoftplus: number

  /**
   * @param bounds - One pair `[lower, upper]` per input tensor. `null` leaves a side unconstrained, as do `-Infinity`
   *   as lower and `Infinity` as upper bound. `[null, null]` does not constrain the tensor at all.
   * @param betaSigmoid - Parameter of the sigmoid, used for inputs with two bounds. A higher value gives a steeper
   *   sigmoid.
   * @param betaSoftplus - Parameter of the softplus, used for inputs bounded from below or from above. A higher value
   *   gives a steeper softplus.
   * @throws If a lower bound is not less than its upper bound, if a bound is NaN, or if `betaSigmoid` or `betaSoftplus`
   *   is not greater than zero.
   */
  constructor(bounds: readonly Bounds[], betaSigmoid = 1, betaSoftplus = 1) {
    super()
    if (betaSigmoid <= 0) throw new Error(`parameter betaSigmoid must be greater than zero; given ${betaSigmoid}`)
    if (betaSoftplus <= 0) throw new Error(`parameter betaSoftplus must be greater than zero; given ${betaSoftplus}`)
    this.betaSigmoid = betaSigmoid
    this.betaSoftplus = betaSoftplus
    this.lowerBounds = bounds.map(([lower]) => lower ?? -Infinity)
    this.upperBounds = bounds.map(([, upper]) => upper ?? Infinity)
    this.lowerBounds.forEach((lower, k) => {
      const upper = this.upperBounds[k]
      if (Number.isNaN(lower)) throw new Error('nan is invalid as lower bound.')
      if (Number.isNaN(upper)) throw new Error('nan is invalid as upper bound.')
      if (lower >= upper) {
        throw new Error(
          'bounds should be ( (a1,b1), (a2,b2), ...) with ai < bi if neither ai nor bi is null;' +
            `\nbound tuple (${lower}, ${upper}) is invalid as the lower bound is higher than the upper bound`,
        )
      }
    })
  }

  /** Transform one unconstrained tensor to the range between `lower` and `upper`. */
  private applyForward(item: Tensor, lower: number, upper: number): Tensor {
    if (isComplex(item.dtype)) {
      return complexFrom(this.applyForward(item.real(), lower, upper), this.applyForward(item.imag(), lower, upper))
    }
    if (lower !== -Infinity && upper !== Infinity) return sigmoid(item, this.betaSigmoid).mul(upper - lower).add(lower)
    if (lower !== -Infinity) return softplus(item, this.betaSoftplus).add(lower)
    if (upper !== Infinity) return softplus(item.neg(), this.betaSoftplus).neg().add(upper)
    return item
  }

  /** Transform one tensor with values between `lower` and `upper` to the unconstrained domain. */
  private applyInverse(item: Tensor, lower: number, upper: number): Tensor {
    if (isComplex(item.dtype)) {
      return complexFrom(this.applyInverse(item.real(), lower, upper), this.applyInverse(item.imag(), lower, upper))
    }
    if (lower !== -Infinity && upper !== Infinity) return sigmoidInverse(item.sub(lower).div(upper - lower), this.betaSigmoid)
    if (lower !== -Infinity) return softplusInverse(item.sub(lower), this.betaSoftplus)
    if (upper !== Infinity) return softplusInverse(item.sub(upper).neg(), this.betaSoftplus).neg()
    return item
  }

  /**
   * Transform unconstrained tensors to the ranges given by the bounds.
   *
   * @param x - One or more input tensors.
   * @returns One tensor per input: with two bounds `lower + (upper - lower) * sigmoid(x)`, with a lower bound
   *   `lower + softplus(x)`, with an upper bound `upper - softplus(-x)` and without bounds `x`.
   */
  forward(...x: Tensor[]): Tensor[] {
    return x.map((item, k) => (k < this.lowerBounds.length ? this.applyForward(item, this.lowerBounds[k], this.upperBounds[k]) : item))
  }

  /**
   * Reverse the transformation.
   *
   * @param xConstrained - Tensors with values strictly within the ranges given by the bounds.
   * @returns The tensors in the unconstrained domain.
   */
  invert(...xConstrained: Tensor[]): Tensor[] {
    return xConstrained.map((item, k) => (k < this.lowerBounds.length ? this.applyInverse(item, this.lowerBounds[k], this.upperBounds[k]) : item))
  }

  /** The inverse of the constraint operator, as an operator. */
  get inverse(): InverseConstraintOp {
    return new InverseConstraintOp(this)
  }
}

/**
 * Inverse of a `ConstraintsOp`: maps values within the bounds to the unconstrained domain.
 *
 * Usually created by `constraintsOp.inverse`.
 */
export class InverseConstraintOp extends Operator<Tensor[], Tensor[]> {
  /** The constraint operator that is inverted. */
  readonly constraintsOp: ConstraintsOp

  /** @param constraintsOp - The constraint operator to invert. */
  constructor(constraintsOp: ConstraintsOp) {
    super()
    this.constraintsOp = constraintsOp
  }

  /**
   * Apply the inverse of the constraint operator.
   *
   * @param x - One or more tensors with values within the ranges of the bounds.
   * @returns The tensors mapped back to the unconstrained domain.
   */
  forward(...x: Tensor[]): Tensor[] {
    return this.constraintsOp.invert(...x)
  }

  /**
   * Apply the constraint operator, which reverses `forward`.
   *
   * @param xConstrained - Unconstrained tensors.
   * @returns The tensors with values within the ranges of the bounds.
   */
  invert(...xConstrained: Tensor[]): Tensor[] {
    return this.constraintsOp.forward(...xConstrained)
  }

  /** The constraint operator. */
  get inverse(): ConstraintsOp {
    return this.constraintsOp
  }
}
