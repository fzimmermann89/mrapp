import { Complex, Tensor, isComplex, sizeOf, tensor, where } from '../tensor/index.ts'
import type { Operand, Shape } from '../tensor/index.ts'
import { Operator } from './Operator.ts'
import { ProximableFunctionalSeparableSum } from './ProximableFunctionalSeparableSum.ts'

/**
 * Throw if `x` is negative or complex.
 *
 * Numbers are checked on the host. For a tensor only the dtype is checked, because reading its values back
 * would make the proximal mappings asynchronous.
 */
export function throwIfNegativeOrComplex(x: Operand, message = 'sigma must be real and contain only positive values'): void {
  if (typeof x === 'number' && x >= 0) return
  if (x instanceof Tensor && !isComplex(x.dtype)) return
  throw new Error(message)
}

export interface ElementaryFunctionalOptions {
  /** Target element, often the data. Zero by default. */
  target?: Operand
  /** Weight, one by default. */
  weight?: Operand
  /** Dimensions over which the functional is reduced. All other dimensions are batch dimensions. */
  dims?: number | number[]
  /** Calculate the mean over `dims` instead of the sum. */
  divideByN?: boolean
  /** Keep the reduced dimensions with size one. */
  keepdim?: boolean
}

/** Parameters shared by the elementary functionals. */
interface Elementary {
  weight: Tensor
  target: Tensor
  dims?: number[]
  divideByN: boolean
  keepdim: boolean
}

const elementary = (options: ElementaryFunctionalOptions): Elementary => ({
  weight: tensor(options.weight ?? 1),
  target: tensor(options.target ?? 0),
  dims: options.dims === undefined ? undefined : [options.dims].flat(),
  divideByN: options.divideByN ?? false,
  keepdim: options.keepdim ?? false,
})

function reduce(f: Elementary, value: Tensor): Tensor {
  if (f.divideByN) return value.mean(f.dims, f.keepdim)
  return value.sum(f.dims, f.keepdim)
}

function divideByCount(f: Elementary, x: Tensor, shape: Shape = x.shape): Tensor {
  if (!f.divideByN) return x
  return x.div(sizeOf(f.dims?.map((d) => shape.at(d)!) ?? shape))
}

/**
 * Elementary functional `f(x) = phi(weight * (x - target))` returning a real value.
 *
 * It does not need another functional for its construction.
 */
export abstract class ElementaryFunctional extends Operator<[Tensor]> implements Elementary {
  weight: Tensor
  target: Tensor
  readonly dims?: number[]
  readonly divideByN: boolean
  readonly keepdim: boolean

  constructor(options: ElementaryFunctionalOptions = {}) {
    super()
    ;({ weight: this.weight, target: this.target, dims: this.dims, divideByN: this.divideByN, keepdim: this.keepdim } = elementary(options))
  }

  /** Sum or, with `divideByN`, mean of `value` over `dims`. */
  protected reduce(value: Tensor): Tensor {
    return reduce(this, value)
  }

  /** With `divideByN`, divide `x` by the number of elements of `shape` (by default of `x`) along `dims`. */
  protected divideByCount(x: Tensor, shape?: Shape): Tensor {
    return divideByCount(this, x, shape)
  }
}

/**
 * Functional with a proximal mapping `prox(x, sigma) = argmin_p sigma f(p) + 1/2 ||x - p||^2`.
 *
 * `rmul` scales the functional (Python `scalar * f`) and `hstack` builds a separable sum (Python `f | g`).
 */
export abstract class ProximableFunctional extends Operator<[Tensor]> {
  /** Proximal mapping of `sigma f`. `sigma` must be positive. */
  abstract prox(x: Tensor, sigma?: number | Tensor): Tensor

  /** Proximal mapping of `sigma f*` of the convex conjugate `f*`, by the Moreau identity. */
  proxConvexConj(x: Tensor, sigma: number | Tensor = 1): Tensor {
    throwIfNegativeOrComplex(sigma)
    if (sigma instanceof Tensor) {
      const clamped = sigma.clamp(1e-8)
      return x.sub(clamped.mul(this.prox(x.div(clamped), clamped.reciprocal())))
    }
    const clamped = Math.max(sigma, 1e-8)
    return x.sub(this.prox(x.div(clamped), 1 / clamped).mul(clamped))
  }

  /** The functional `x -> scalar * this(x)`. */
  override rmul(scalar: Operand): ProximableFunctional {
    if (scalar instanceof Complex || typeof scalar === 'boolean') throw new Error('A functional can only be scaled by a real scalar')
    return new ScaledProximableFunctional(this, scalar)
  }

  /** The separable sum `(x, y) -> this(x) + other(y)`. */
  hstack(other: ProximableFunctional | ProximableFunctionalSeparableSum): ProximableFunctionalSeparableSum {
    if (other instanceof ProximableFunctionalSeparableSum) return new ProximableFunctionalSeparableSum(this, ...other.functionals)
    return new ProximableFunctionalSeparableSum(this, other)
  }
}

/** Elementary functional `f(x) = phi(weight * (x - target))` with a proximal mapping. */
export abstract class ElementaryProximableFunctional extends ProximableFunctional implements Elementary {
  weight: Tensor
  target: Tensor
  readonly dims?: number[]
  readonly divideByN: boolean
  readonly keepdim: boolean

  constructor(options: ElementaryFunctionalOptions = {}) {
    super()
    ;({ weight: this.weight, target: this.target, dims: this.dims, divideByN: this.divideByN, keepdim: this.keepdim } = elementary(options))
  }

  /** Sum or, with `divideByN`, mean of `value` over `dims`. */
  protected reduce(value: Tensor): Tensor {
    return reduce(this, value)
  }

  /** With `divideByN`, divide `x` by the number of elements of `shape` (by default of `x`) along `dims`. */
  protected divideByCount(x: Tensor, shape?: Shape): Tensor {
    return divideByCount(this, x, shape)
  }
}

/** Proximable functional `x -> scale * functional(x)`. `scale` must be real and non-negative for the prox. */
export class ScaledProximableFunctional extends ProximableFunctional {
  readonly functional: ProximableFunctional
  readonly scale: number | Tensor

  constructor(functional: ProximableFunctional, scale: number | Tensor) {
    super()
    this.functional = functional
    this.scale = scale
  }

  forward(x: Tensor): Tensor {
    return this.functional.forward(x).mul(this.scale)
  }

  prox(x: Tensor, sigma: number | Tensor = 1): Tensor {
    throwIfNegativeOrComplex(this.scale, 'For prox to be defined, the scaling factor must be real and non-negative')
    return this.functional.prox(x, product(sigma, this.scale))
  }

  override proxConvexConj(x: Tensor, sigma: number | Tensor = 1): Tensor {
    throwIfNegativeOrComplex(this.scale, 'For proxConvexConj to be defined, the scaling factor must be real and non-negative')
    // the conjugate of the zero functional is only finite at zero: any positive scale avoids 0 / 0
    const scale = this.scale instanceof Tensor ? where(this.scale.eq(0), 1, this.scale) : this.scale || 1
    return this.functional.proxConvexConj(x.div(scale), product(sigma, reciprocal(scale))).mul(this.scale)
  }
}

function product(a: number | Tensor, b: number | Tensor): number | Tensor {
  if (a instanceof Tensor) return a.mul(b)
  if (b instanceof Tensor) return b.mul(a)
  return a * b
}

function reciprocal(a: number | Tensor): number | Tensor {
  if (a instanceof Tensor) return a.reciprocal()
  return 1 / a
}
