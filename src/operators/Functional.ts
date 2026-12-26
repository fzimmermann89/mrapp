import { Complex, Tensor, isComplex, sizeOf, tensor, where } from '../tensor/index.ts'
import type { Operand, Shape } from '../tensor/index.ts'
import { Operator } from './Operator.ts'
import { ProximableFunctionalSeparableSum } from './ProximableFunctionalSeparableSum.ts'

/**
 * Throw if `x` is negative or complex.
 *
 * Numbers are checked on the host. For a tensor only the dtype is checked, because reading its values back would make
 * the proximal mappings asynchronous: a real tensor with negative elements passes.
 *
 * @param x - The value to check, usually the `sigma` of a proximal mapping.
 * @param message - The message of the error.
 * @throws If `x` is a negative number, `NaN`, a complex number, a boolean or a complex tensor.
 */
export function throwIfNegativeOrComplex(x: Operand, message = 'sigma must be real and contain only positive values'): void {
  if (typeof x === 'number' && x >= 0) return
  if (x instanceof Tensor && !isComplex(x.dtype)) return
  throw new Error(message)
}

/** Parameters of an elementary functional `f(x) = phi(weight * (x - target))`. */
export interface ElementaryFunctionalOptions {
  /** Target element, often the data tensor. Zero by default. */
  target?: Operand
  /** Weight that multiplies `x - target`. One by default. */
  weight?: Operand
  /**
   * Dimension or dimensions over which the functional is reduced. All other dimensions of `weight * (x - target)` are
   * batch dimensions. All dimensions by default.
   */
  dims?: number | number[]
  /**
   * Divide the result by the number of elements of the dimensions in `dims`, so that the functional is the mean instead
   * of the sum. `false` by default.
   */
  divideByN?: boolean
  /** Keep the dimensions in `dims` with size one in the result instead of removing them. `false` by default. */
  keepdim?: boolean
}

/** Parameters shared by the elementary functionals, after their defaults are filled in. */
interface Elementary {
  /** Weight that multiplies `x - target`. */
  weight: Tensor
  /** Target element. */
  target: Tensor
  /** Dimensions over which the functional is reduced; `undefined` means all. */
  dims?: number[]
  /** Whether the functional is the mean instead of the sum over `dims`. */
  divideByN: boolean
  /** Whether the reduced dimensions are kept with size one. */
  keepdim: boolean
}

/** The parameters of an elementary functional with their defaults filled in. */
const elementary = (options: ElementaryFunctionalOptions): Elementary => ({
  weight: tensor(options.weight ?? 1),
  target: tensor(options.target ?? 0),
  dims: options.dims === undefined ? undefined : [options.dims].flat(),
  divideByN: options.divideByN ?? false,
  keepdim: options.keepdim ?? false,
})

/** Sum or, with `divideByN`, mean of `value` over the dimensions of the functional `f`. */
function reduce(f: Elementary, value: Tensor): Tensor {
  if (f.divideByN) return value.mean(f.dims, f.keepdim)
  return value.sum(f.dims, f.keepdim)
}

/**
 * With `divideByN`, `x` divided by the number of elements of `shape` (by default of `x`) along the dimensions of `f`.
 */
function divideByCount(f: Elementary, x: Tensor, shape: Shape = x.shape): Tensor {
  if (!f.divideByN) return x
  return x.div(sizeOf(f.dims?.map((d) => shape.at(d)!) ?? shape))
}

/**
 * Base class of elementary functionals.
 *
 * An elementary functional can be written as `f(x) = phi(weight * (x - target))` for some functional `phi` and returns
 * a real value. It does not need another functional for its construction. `forward` returns one tensor: a scalar, or
 * one value per batch if `dims` is set.
 */
export abstract class ElementaryFunctional extends Operator<[Tensor]> implements Elementary {
  /** Weight that multiplies `x - target`. */
  weight: Tensor
  /** Target element, often the data. */
  target: Tensor
  /** Dimensions over which the functional is reduced; `undefined` means all. */
  readonly dims?: number[]
  /** Whether the functional is the mean instead of the sum over `dims`. */
  readonly divideByN: boolean
  /** Whether the reduced dimensions are kept with size one. */
  readonly keepdim: boolean

  /** @param options - Target, weight and the reduction of the functional. */
  constructor(options: ElementaryFunctionalOptions = {}) {
    super()
    ;({ weight: this.weight, target: this.target, dims: this.dims, divideByN: this.divideByN, keepdim: this.keepdim } = elementary(options))
  }

  /** Sum or, with `divideByN`, mean of `value` over `dims`, keeping the dimensions with `keepdim`. */
  protected reduce(value: Tensor): Tensor {
    return reduce(this, value)
  }

  /** With `divideByN`, divide `x` by the number of elements of `shape` (by default of `x`) along `dims`. */
  protected divideByCount(x: Tensor, shape?: Shape): Tensor {
    return divideByCount(this, x, shape)
  }
}

/**
 * Base class of functionals with a proximal mapping.
 *
 * A proximable functional `f` implements `prox`, which yields
 * `prox_{sigma f}(x) = argmin_p sigma f(p) + 1/2 ||x - p||_2^2`, and has `proxConvexConj`, the proximal mapping of its
 * convex conjugate.
 *
 * `rmul` scales the functional (Python `scalar * f`) and `hstack` builds a separable sum (Python `f | g`).
 */
export abstract class ProximableFunctional extends Operator<[Tensor]> {
  /**
   * Apply the proximal mapping `prox_{sigma f}(x) = argmin_p sigma f(p) + 1/2 ||x - p||_2^2`.
   *
   * @param x - The input tensor.
   * @param sigma - Scaling factor, real and positive. A tensor has to broadcast with `x`.
   * @returns The proximal mapping applied to `x`, in the shape of `x`.
   */
  abstract prox(x: Tensor, sigma?: number | Tensor): Tensor

  /**
   * Apply the proximal mapping of the convex conjugate,
   * `prox_{sigma f*}(x) = argmin_p sigma f*(p) + 1/2 ||x - p||_2^2`, where `f*` is the convex conjugate of `f`.
   *
   * This default uses the Moreau identity `prox_{sigma f*}(x) = x - sigma prox_{f / sigma}(x / sigma)` with `sigma`
   * clamped to at least `1e-8`.
   *
   * @param x - The input tensor.
   * @param sigma - Scaling factor, real and positive. A tensor has to broadcast with `x`.
   * @returns The proximal mapping of the convex conjugate applied to `x`.
   * @throws If `sigma` is a negative number or a complex tensor.
   */
  proxConvexConj(x: Tensor, sigma: number | Tensor = 1): Tensor {
    throwIfNegativeOrComplex(sigma)
    if (sigma instanceof Tensor) {
      const clamped = sigma.clamp(1e-8)
      return x.sub(clamped.mul(this.prox(x.div(clamped), clamped.reciprocal())))
    }
    const clamped = Math.max(sigma, 1e-8)
    return x.sub(this.prox(x.div(clamped), 1 / clamped).mul(clamped))
  }

  /**
   * Scale the functional: `x -> scalar * this(x)`, the Python `scalar * f`.
   *
   * @param scalar - A real number or real tensor. It has to be non-negative for the proximal mappings of the result.
   * @returns The scaled functional, which is proximable.
   * @throws If `scalar` is a complex number or a boolean.
   */
  override rmul(scalar: Operand): ProximableFunctional {
    if (scalar instanceof Complex || typeof scalar === 'boolean') throw new Error('A functional can only be scaled by a real scalar')
    return new ScaledProximableFunctional(this, scalar)
  }

  /**
   * Create the separable sum `(x, y) -> this(x) + other(y)`, the Python `f | g`.
   *
   * @param other - The functional of the second input, or a separable sum whose functionals take the following inputs.
   * @returns The separable sum with this functional first.
   */
  hstack(other: ProximableFunctional | ProximableFunctionalSeparableSum): ProximableFunctionalSeparableSum {
    if (other instanceof ProximableFunctionalSeparableSum) return new ProximableFunctionalSeparableSum(this, ...other.functionals)
    return new ProximableFunctionalSeparableSum(this, other)
  }
}

/**
 * Base class of elementary functionals with a proximal mapping.
 *
 * An elementary functional can be written as `f(x) = phi(weight * (x - target))` and returns a real value. It does not
 * need another functional for its construction. Subclasses implement `forward` and `prox`.
 */
export abstract class ElementaryProximableFunctional extends ProximableFunctional implements Elementary {
  /** Weight that multiplies `x - target`. */
  weight: Tensor
  /** Target element, often the data. */
  target: Tensor
  /** Dimensions over which the functional is reduced; `undefined` means all. */
  readonly dims?: number[]
  /** Whether the functional is the mean instead of the sum over `dims`. */
  readonly divideByN: boolean
  /** Whether the reduced dimensions are kept with size one. */
  readonly keepdim: boolean

  /** @param options - Target, weight and the reduction of the functional. */
  constructor(options: ElementaryFunctionalOptions = {}) {
    super()
    ;({ weight: this.weight, target: this.target, dims: this.dims, divideByN: this.divideByN, keepdim: this.keepdim } = elementary(options))
  }

  /** Sum or, with `divideByN`, mean of `value` over `dims`, keeping the dimensions with `keepdim`. */
  protected reduce(value: Tensor): Tensor {
    return reduce(this, value)
  }

  /** With `divideByN`, divide `x` by the number of elements of `shape` (by default of `x`) along `dims`. */
  protected divideByCount(x: Tensor, shape?: Shape): Tensor {
    return divideByCount(this, x, shape)
  }
}

/**
 * Proximable functional scaled by a scalar: `f(x) = scale * g(x)` for a proximable functional `g`.
 *
 * Usually created by `g.rmul(scale)`. `scale` must be real and non-negative for the proximal mappings.
 */
export class ScaledProximableFunctional extends ProximableFunctional {
  /** The functional `g` that is scaled. */
  readonly functional: ProximableFunctional
  /** The scaling factor. */
  readonly scale: number | Tensor

  /**
   * @param functional - The proximable functional to scale.
   * @param scale - Scaling factor. It must be real and non-negative for the proximal mappings.
   */
  constructor(functional: ProximableFunctional, scale: number | Tensor) {
    super()
    this.functional = functional
    this.scale = scale
  }

  /**
   * Evaluate `scale * functional(x)`.
   *
   * @param x - The input tensor.
   * @returns The scaled value of the functional.
   */
  forward(x: Tensor): Tensor {
    return this.functional.forward(x).mul(this.scale)
  }

  /**
   * Apply the proximal mapping, which is that of the unscaled functional with `sigma * scale`.
   *
   * @param x - The input tensor.
   * @param sigma - Scaling factor, real and positive.
   * @returns The proximal mapping applied to `x`.
   * @throws If `scale` is a negative number or a complex tensor.
   */
  prox(x: Tensor, sigma: number | Tensor = 1): Tensor {
    throwIfNegativeOrComplex(this.scale, 'For prox to be defined, the scaling factor must be real and non-negative')
    return this.functional.prox(x, product(sigma, this.scale))
  }

  /**
   * Apply the proximal mapping of the convex conjugate, `scale * prox_{(sigma / scale) g*}(x / scale)`.
   *
   * Where `scale` is zero the result is zero: the conjugate of the zero functional is only finite at zero.
   *
   * @param x - The input tensor.
   * @param sigma - Scaling factor, real and positive.
   * @returns The proximal mapping of the convex conjugate applied to `x`.
   * @throws If `scale` is a negative number or a complex tensor.
   */
  override proxConvexConj(x: Tensor, sigma: number | Tensor = 1): Tensor {
    throwIfNegativeOrComplex(this.scale, 'For proxConvexConj to be defined, the scaling factor must be real and non-negative')
    // the conjugate of the zero functional is only finite at zero: any positive scale avoids 0 / 0
    const scale = this.scale instanceof Tensor ? where(this.scale.eq(0), 1, this.scale) : this.scale || 1
    return this.functional.proxConvexConj(x.div(scale), product(sigma, reciprocal(scale))).mul(this.scale)
  }
}

/** Product of two factors that stays a number if both are numbers. */
function product(a: number | Tensor, b: number | Tensor): number | Tensor {
  if (a instanceof Tensor) return a.mul(b)
  if (b instanceof Tensor) return b.mul(a)
  return a * b
}

/** Reciprocal of a number or of a tensor. */
function reciprocal(a: number | Tensor): number | Tensor {
  if (a instanceof Tensor) return a.reciprocal()
  return 1 / a
}
