import { jvp, keep, vjp } from '../tensor/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { LinearOperator } from './LinearOperator.ts'
import type { Operator } from './Operator.ts'

/**
 * Jacobian of an operator at the point `x0`, i.e. the linearization of the (non-linear) operator at `x0` as a linear
 * operator.
 *
 * The forward is a Jacobian-vector product and the adjoint a vector-Jacobian product, both computed by automatic
 * differentiation of the operator.
 */
export class Jacobian extends LinearOperator {
  /** The operator that is linearized. */
  private readonly operator: Operator<Tensor[]>
  /** The point of the linearization, one tensor per input of the operator. */
  private readonly x0: Tensor[]
  /** The value of the operator at `x0`, kept after its first use. */
  private fX0?: Tensor

  /**
   * @param operator - The operator to linearize. It has to return one tensor.
   * @param x0 - The point at which to linearize, one tensor per input of the operator.
   */
  constructor(operator: Operator<Tensor[]>, ...x0: Tensor[]) {
    super()
    this.operator = operator
    this.x0 = x0
  }

  /** The operator as a function of its inputs. */
  private readonly apply = (...x: Tensor[]): Tensor => this.operator.forward(...x)

  /**
   * Apply the adjoint of the Jacobian, a vector-Jacobian product.
   *
   * @param y - The cotangent of the output of the operator.
   * @returns The cotangent of the first input of the operator, in the shape of `x0[0]`. For an operator with several
   *   inputs the cotangents of the other inputs are not returned.
   */
  override adjoint(y: Tensor): Tensor {
    return vjp(this.apply, this.x0, [y])[1][0]
  }

  /**
   * Apply the Jacobian, a Jacobian-vector product.
   *
   * @param x - The tangents, one per input of the operator and in the shapes of `x0`.
   * @returns The directional derivative of the output of the operator along `x`.
   */
  override forward(...x: Tensor[]): Tensor {
    return jvp(this.apply, this.x0, x)[1][0]
  }

  /** Value of the operator at `x0`. It is computed on first use and kept alive. */
  get valueAtX0(): Tensor {
    this.fX0 ??= keep(this.operator.forward(...this.x0))
    return this.fX0
  }

  /**
   * First order Taylor approximation `f(x0) + J(x0) (x - x0)` of the operator at `x`.
   *
   * This is not faster than the operator itself, as the Jacobian-vector product evaluates the operator.
   *
   * @param x - The point of the approximation, one tensor per input of the operator.
   * @returns The value of the Taylor approximation at `x`.
   */
  taylor(...x: Tensor[]): Tensor {
    const delta = x.map((xi, k) => xi.sub(this.x0[k]))
    const [[fX0], [tangent]] = jvp(this.apply, this.x0, delta)
    return fX0.add(tangent)
  }

  /**
   * Apply the Gauss-Newton approximation `J^H J` of the Hessian, with the Jacobian `J` at `x0`.
   *
   * Uses forward and backward automatic differentiation of the operator.
   *
   * @param x - The input, in the shape of `x0`.
   * @returns `J^H J x`.
   */
  gaussNewton(...x: Tensor[]): Tensor {
    return this.adjoint(this.forward(...x))
  }
}
