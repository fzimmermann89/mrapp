import type { Tensor } from '../tensor/index.ts'
import type { ProximableFunctional } from './Functional.ts'
import { Operator } from './Operator.ts'

/**
 * Separable sum `(x1, x2, ...) -> f1(x1) + f2(x2) + ...` of proximable functionals.
 *
 * `forward` takes one tensor per functional. The proximal mappings act on each input with its functional; they take the
 * inputs as one array, followed by `sigma`, and return an array. Separable sums are also built with `f.hstack(g)`, the
 * Python `f | g`. The sum can be iterated over its functionals.
 */
export class ProximableFunctionalSeparableSum extends Operator<Tensor[]> {
  /** The functionals, one per input. */
  readonly functionals: ProximableFunctional[]

  /** @param functionals - The proximable functionals to be summed, in the order of the inputs. */
  constructor(...functionals: ProximableFunctional[]) {
    super()
    this.functionals = functionals
  }

  /**
   * Evaluate the sum of the functionals at their inputs.
   *
   * @param x - One input tensor per functional.
   * @returns `f1(x1) + f2(x2) + ...`. The values of the functionals have to broadcast.
   * @throws If the number of inputs differs from the number of functionals.
   */
  forward(...x: Tensor[]): Tensor {
    if (x.length !== this.functionals.length) throw new Error('The number of inputs must match the number of functionals.')
    return this.functionals.map((f, i) => f.forward(x[i])).reduce((a, b) => a.add(b))
  }

  /**
   * Apply the proximal mapping of each functional to its input.
   *
   * @param x - One input tensor per functional.
   * @param sigma - Scaling factor of all proximal mappings, real and positive.
   * @returns `[prox_{sigma f1}(x1), prox_{sigma f2}(x2), ...]`.
   * @throws If the number of inputs differs from the number of functionals.
   */
  prox(x: Tensor[], sigma: number | Tensor = 1): Tensor[] {
    if (x.length !== this.functionals.length) throw new Error('The number of inputs must match the number of functionals.')
    return this.functionals.map((f, i) => f.prox(x[i], sigma))
  }

  /**
   * Apply the proximal mapping of the convex conjugate of each functional to its input.
   *
   * @param x - One input tensor per functional.
   * @param sigma - Scaling factor of all proximal mappings, real and positive.
   * @returns `[prox_{sigma f1*}(x1), prox_{sigma f2*}(x2), ...]`.
   * @throws If the number of inputs differs from the number of functionals.
   */
  proxConvexConj(x: Tensor[], sigma: number | Tensor = 1): Tensor[] {
    if (x.length !== this.functionals.length) throw new Error('The number of inputs must match the number of functionals.')
    return this.functionals.map((f, i) => f.proxConvexConj(x[i], sigma))
  }

  /**
   * Separable sum with further functionals appended, the Python `self | other`.
   *
   * @param other - A functional, or a separable sum whose functionals are appended.
   * @returns The separable sum `(x1, ..., xn, y1, ...) -> this(x1, ..., xn) + other(y1, ...)`.
   */
  hstack(other: ProximableFunctional | ProximableFunctionalSeparableSum): ProximableFunctionalSeparableSum {
    if (other instanceof ProximableFunctionalSeparableSum) return new ProximableFunctionalSeparableSum(...this.functionals, ...other.functionals)
    return new ProximableFunctionalSeparableSum(...this.functionals, other)
  }

  /** Iterate over the functionals. */
  [Symbol.iterator](): Iterator<ProximableFunctional> {
    return this.functionals[Symbol.iterator]()
  }

  /** Number of functionals, which is the number of inputs. */
  get length(): number {
    return this.functionals.length
  }
}
