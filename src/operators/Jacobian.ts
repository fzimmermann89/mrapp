import { jvp, keep, vjp } from '../tensor/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { LinearOperator } from './LinearOperator.ts'
import type { Operator } from './Operator.ts'

/**
 * Jacobian of an operator at the point `x0`, i.e. the linearization of the operator at `x0`.
 *
 * The forward is a Jacobian-vector product and the adjoint a vector-Jacobian product, both computed by automatic
 * differentiation of the operator.
 */
export class Jacobian extends LinearOperator {
  private readonly operator: Operator<Tensor[]>
  private readonly x0: Tensor[]
  private fX0?: Tensor

  constructor(operator: Operator<Tensor[]>, ...x0: Tensor[]) {
    super()
    this.operator = operator
    this.x0 = x0
  }

  private readonly apply = (...x: Tensor[]): Tensor => this.operator.forward(...x)

  /** Vector-Jacobian product: the cotangent of the first input for the cotangent `y` of the output. */
  override adjoint(y: Tensor): Tensor {
    return vjp(this.apply, this.x0, [y])[1][0]
  }

  /** Jacobian-vector product: the directional derivative of the output along the tangents `x`. */
  override forward(...x: Tensor[]): Tensor {
    return jvp(this.apply, this.x0, x)[1][0]
  }

  /** Evaluation of the operator at `x0`. */
  get valueAtX0(): Tensor {
    this.fX0 ??= keep(this.operator.forward(...this.x0))
    return this.fX0
  }

  /**
   * First order Taylor approximation `f(x0) + J(x0) (x - x0)` of the operator at `x`.
   *
   * This is not faster than the operator itself, as the Jacobian-vector product evaluates the operator.
   */
  taylor(...x: Tensor[]): Tensor {
    const delta = x.map((xi, k) => xi.sub(this.x0[k]))
    const [[fX0], [tangent]] = jvp(this.apply, this.x0, delta)
    return fX0.add(tangent)
  }

  /** Gauss-Newton approximation `J^H J x` of the Hessian, with the Jacobian `J` at `x0`. */
  gaussNewton(...x: Tensor[]): Tensor {
    return this.adjoint(this.forward(...x))
  }
}
