import { cgFixed } from '../algorithms/optimizers/cg.ts'
import { noGrad, tidy } from '../tensor/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { dot } from '../utils/dot.ts'
import { LinearOperator } from './LinearOperator.ts'
import type { LinearOperatorMatrix } from './LinearOperatorMatrix.ts'
import { Operator } from './Operator.ts'

export interface ConjugateGradientOpOptions {
  /** Tolerance of the residual relative to the norm of the right hand side. */
  tolerance?: number
  maxIterations?: number
}

/**
 * Solves the linear positive semidefinite system `A x = b` with the conjugate gradient method.
 *
 * Operator and right hand side are given as factory functions of the parameters passed to `forward`:
 * `operatorFactory` returns a linear operator or a matrix of operators and `rhsFactory` a list of tensors. For
 * `min_x ||A x - y||^2 + alpha ||x - x0||^2` these are `(alpha, x0, y) => A.gram.add(alpha)` and
 * `(alpha, x0, y) => [A.adjoint(y).add(x0.mul(alpha))]`.
 *
 * The solution has no gradient with respect to the parameters. As an operator cannot read the residual back,
 * `forward` always runs `maxIterations` iterations, of which those after reaching the tolerance change nothing;
 * choose it as small as convergence allows.
 */
export class ConjugateGradientOp extends Operator<Tensor[], Tensor[]> {
  readonly operatorFactory: (...parameters: Tensor[]) => LinearOperator | LinearOperatorMatrix
  readonly rhsFactory: (...parameters: Tensor[]) => Tensor[]
  readonly tolerance: number
  readonly maxIterations: number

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

  /** The solution of the system for the given parameters, one tensor per right hand side. */
  forward(...parameters: Tensor[]): Tensor[] {
    return this.solve(parameters)
  }

  /** As `forward`, with the warm start `initialValue` instead of zero. */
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
