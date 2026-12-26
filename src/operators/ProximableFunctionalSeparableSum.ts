import type { Tensor } from '../tensor/index.ts'
import type { ProximableFunctional } from './Functional.ts'
import { Operator } from './Operator.ts'

/**
 * Separable sum `(x1, x2, ...) -> f1(x1) + f2(x2) + ...` of proximable functionals.
 *
 * The proximal mappings act on each input with its functional. They take the inputs as one array, followed by
 * `sigma`.
 */
export class ProximableFunctionalSeparableSum extends Operator<Tensor[]> {
  readonly functionals: ProximableFunctional[]

  constructor(...functionals: ProximableFunctional[]) {
    super()
    this.functionals = functionals
  }

  forward(...x: Tensor[]): Tensor {
    if (x.length !== this.functionals.length) throw new Error('The number of inputs must match the number of functionals.')
    return this.functionals.map((f, i) => f.forward(x[i])).reduce((a, b) => a.add(b))
  }

  /** Proximal mappings of the functionals applied to the inputs. */
  prox(x: Tensor[], sigma: number | Tensor = 1): Tensor[] {
    if (x.length !== this.functionals.length) throw new Error('The number of inputs must match the number of functionals.')
    return this.functionals.map((f, i) => f.prox(x[i], sigma))
  }

  /** Proximal mappings of the convex conjugates of the functionals applied to the inputs. */
  proxConvexConj(x: Tensor[], sigma: number | Tensor = 1): Tensor[] {
    if (x.length !== this.functionals.length) throw new Error('The number of inputs must match the number of functionals.')
    return this.functionals.map((f, i) => f.proxConvexConj(x[i], sigma))
  }

  /** Separable sum with the functionals of `other` appended, the Python `self | other`. */
  hstack(other: ProximableFunctional | ProximableFunctionalSeparableSum): ProximableFunctionalSeparableSum {
    if (other instanceof ProximableFunctionalSeparableSum) return new ProximableFunctionalSeparableSum(...this.functionals, ...other.functionals)
    return new ProximableFunctionalSeparableSum(...this.functionals, other)
  }

  [Symbol.iterator](): Iterator<ProximableFunctional> {
    return this.functionals[Symbol.iterator]()
  }

  /** Number of functionals. */
  get length(): number {
    return this.functionals.length
  }
}
