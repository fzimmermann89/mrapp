import { cgFixed } from '../algorithms/optimizers/cg.ts'
import { noGrad, tidy } from '../tensor/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { dot } from '../utils/dot.ts'
import { LinearOperator } from './LinearOperator.ts'
import type { LinearOperatorMatrix } from './LinearOperatorMatrix.ts'
import { Operator } from './Operator.ts'

/** Options of `ConjugateGradientOp`. */
export interface ConjugateGradientOpOptions {
  /** Tolerance of the residual relative to the norm of the right hand side, `1e-6` by default. */
  tolerance?: number
  /** Number of iterations of the conjugate gradient method, 100 by default. */
  maxIterations?: number
}

/**
 * Solves the linear positive semidefinite system `A x = b` with the conjugate gradient method, where `A` is a linear
 * operator or a matrix of linear operators and `b` a list of tensors.
 *
 * Operator and right hand side are given as factory functions of the parameters passed to `forward`: `operatorFactory`
 * returns a linear operator or a matrix of operators and `rhsFactory` a list of tensors. For the regularized least
 * squares problem `min_x ||A x - y||_2^2 + alpha ||x - x0||_2^2` the normal equations are
 * `(A^H A + alpha I) x = A^H y + alpha x0`, and the factories are `(alpha, x0, y) => A.gram.add(alpha)` and
 * `(alpha, x0, y) => [A.adjoint(y).add(x0.mul(alpha))]`.
 *
 * The solution has no gradient with respect to the parameters: unlike the Python operator there is no backward pass by
 * implicit differentiation. As an operator cannot read the residual back, `forward` always runs `maxIterations`
 * iterations, of which those after reaching the tolerance change nothing; choose it as small as convergence allows.
 */
export class ConjugateGradientOp extends Operator<Tensor[], Tensor[]> {
  /** Returns the operator `A` for the parameters. */
  readonly operatorFactory: (...parameters: Tensor[]) => LinearOperator | LinearOperatorMatrix
  /** Returns the right hand side `b` for the parameters, as a list of tensors. */
  readonly rhsFactory: (...parameters: Tensor[]) => Tensor[]
  /** Tolerance of the residual relative to the norm of the right hand side. */
  readonly tolerance: number
  /** Number of iterations. */
  readonly maxIterations: number

  /**
   * @param operatorFactory - Function of the parameters that returns the operator `A`, a `LinearOperator` or a
   *   `LinearOperatorMatrix`.
   * @param rhsFactory - Function of the parameters that returns the right hand side `b` as a list of tensors: one
   *   tensor for a `LinearOperator` and one per row for a matrix.
   * @param options - Tolerance and number of iterations.
   */
  constructor(
    operatorFactory: (...parameters: Tensor[]) => LinearOperator | LinearOperatorMatrix,
    rhsFactory: (...parameters: Tensor[]) => Tensor[],
    options: ConjugateGradientOpOptions = {},
  ) {
    super()
    this.operatorFactory = operatorFactory
    this.rhsFactory = rhsFactory
    this.tolerance = options.tolerance ?? 1e-6
    this.maxIterations = options.maxIterations ?? 100
  }

  /**
   * Solve the linear system with the conjugate gradient method, starting from zero.
   *
   * @param parameters - The parameters passed to the factory functions of the operator and the right hand side.
   * @returns The solution of the system as a list with one tensor per tensor of the right hand side. It is detached
   *   from the parameters.
   * @throws If the operator is a `LinearOperator` and the right hand side is not a single tensor.
   */
  forward(...parameters: Tensor[]): Tensor[] {
    return this.solve(parameters)
  }

  /**
   * Solve the linear system as `forward` does, with an optional warm start.
   *
   * @param parameters - The parameters passed to the factory functions, as one list.
   * @param initialValue - Start of the iteration, one tensor per tensor of the right hand side. Zero by default.
   * @returns The solution of the system as a list of tensors.
   * @throws If the operator is a `LinearOperator` and the right hand side or the initial value is not a single tensor.
   */
  solve(parameters: Tensor[], initialValue?: Tensor[]): Tensor[] {
    return tidy(() =>
      noGrad(() => {
        const detached = parameters.map((p) => p.detach())
        const [operator, rhs] = [this.operatorFactory(...detached), this.rhsFactory(...detached)]
        if (operator instanceof LinearOperator && rhs.length !== 1) throw new Error('LinearOperator requires a single right-hand side tensor.')
        if (operator instanceof LinearOperator && initialValue && initialValue.length !== 1) {
          throw new Error('LinearOperator requires a single initial value tensor.')
        }
        // clip in case the right hand side is zero
        const tolerance = dot(rhs, rhs).real().sqrt().clamp(1e-6).mul(this.tolerance)
        return cgFixed(operator, rhs, this.maxIterations, { initialValue, tolerance })
      }),
    )
  }
}
