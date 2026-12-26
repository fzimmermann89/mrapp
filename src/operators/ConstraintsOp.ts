import { complexFrom, isComplex } from '../tensor/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { Operator } from './Operator.ts'

/** Sigmoid of `beta * x`. */
export const sigmoid = (x: Tensor, beta = 1): Tensor => x.mul(beta).sigmoid()

/** Inverse of `sigmoid`. */
export const sigmoidInverse = (x: Tensor, beta = 1): Tensor => x.log().sub(x.neg().log1p()).div(beta)

/** Softplus `log(1 + exp(beta * x)) / beta`. */
export function softplus(x: Tensor, beta = 1): Tensor {
  const scaled = x.mul(beta)
  return scaled.relu().add(scaled.abs().neg().exp().log1p()).div(beta)
}

/** Inverse of `softplus`. */
export const softplusInverse = (x: Tensor, beta = 1): Tensor => x.add(x.mul(-beta).expm1().neg().log().div(beta))

/** Lower and upper bound. `null` or an infinite value leave a side unconstrained. */
export type Bounds = readonly [lower: number | null, upper: number | null]

/**
 * Element-wise transformation of unconstrained real values to ranges.
 *
 * Bounds are applied in the order of the input tensors; inputs without bounds pass through unchanged. A sigmoid
 * is used for a tensor that is bounded from below and above, and a softplus for a tensor that is bounded from
 * one side. For complex tensors the bounds apply to real and imaginary part separately.
 */
export class ConstraintsOp extends Operator<Tensor[], Tensor[]> {
  readonly lowerBounds: readonly number[]
  readonly upperBounds: readonly number[]
  readonly betaSigmoid: number
  readonly betaSoftplus: number

  /** Larger values of `betaSigmoid` and `betaSoftplus` give steeper transformations. */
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

  private applyForward(item: Tensor, lower: number, upper: number): Tensor {
    if (isComplex(item.dtype)) {
      return complexFrom(this.applyForward(item.real(), lower, upper), this.applyForward(item.imag(), lower, upper))
    }
    if (lower !== -Infinity && upper !== Infinity) return sigmoid(item, this.betaSigmoid).mul(upper - lower).add(lower)
    if (lower !== -Infinity) return softplus(item, this.betaSoftplus).add(lower)
    if (upper !== Infinity) return softplus(item.neg(), this.betaSoftplus).neg().add(upper)
    return item
  }

  private applyInverse(item: Tensor, lower: number, upper: number): Tensor {
    if (isComplex(item.dtype)) {
      return complexFrom(this.applyInverse(item.real(), lower, upper), this.applyInverse(item.imag(), lower, upper))
    }
    if (lower !== -Infinity && upper !== Infinity) return sigmoidInverse(item.sub(lower).div(upper - lower), this.betaSigmoid)
    if (lower !== -Infinity) return softplusInverse(item.sub(lower), this.betaSoftplus)
    if (upper !== Infinity) return softplusInverse(item.sub(upper).neg(), this.betaSoftplus).neg()
    return item
  }

  /** Transform unconstrained tensors to the ranges given by the bounds. */
  forward(...x: Tensor[]): Tensor[] {
    return x.map((item, k) => (k < this.lowerBounds.length ? this.applyForward(item, this.lowerBounds[k], this.upperBounds[k]) : item))
  }

  /** Reverse the transformation: map tensors with values within the bounds to unconstrained tensors. */
  invert(...xConstrained: Tensor[]): Tensor[] {
    return xConstrained.map((item, k) => (k < this.lowerBounds.length ? this.applyInverse(item, this.lowerBounds[k], this.upperBounds[k]) : item))
  }

  /** The inverse operator. */
  get inverse(): InverseConstraintOp {
    return new InverseConstraintOp(this)
  }
}

/** Inverse of a `ConstraintsOp`: maps values within the bounds to the unconstrained domain. */
export class InverseConstraintOp extends Operator<Tensor[], Tensor[]> {
  readonly constraintsOp: ConstraintsOp

  constructor(constraintsOp: ConstraintsOp) {
    super()
    this.constraintsOp = constraintsOp
  }

  forward(...x: Tensor[]): Tensor[] {
    return this.constraintsOp.invert(...x)
  }

  /** Apply the constraint operator. */
  invert(...xConstrained: Tensor[]): Tensor[] {
    return this.constraintsOp.forward(...xConstrained)
  }

  /** The constraint operator. */
  get inverse(): ConstraintsOp {
    return this.constraintsOp
  }
}
