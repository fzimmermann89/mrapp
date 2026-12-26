import { outputLike, outputs } from '../../operators/Operator.ts'
import type { Output } from '../../operators/Operator.ts'
import { isComplex, item, step, tidy, zeros } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { dot } from '../../utils/dot.ts'
import { applyOperator } from './cg.ts'
import type { OperatorLike } from './cg.ts'
import type { OptimizerCallback, OptimizerStatus } from './OptimizerStatus.ts'

export interface BiCGStatus extends OptimizerStatus {
  residual: Tensor[]
}

export interface BiCGOptions {
  /** Start of the iteration, by default zero. */
  initialValue?: Output
  /** Approximate inverse of the operator. */
  preconditionerInverse?: OperatorLike
  maxIterations?: number
  /** The iteration stops once the norm of the residual is below this value. */
  tolerance?: number
  callback?: OptimizerCallback<BiCGStatus>
}

/**
 * Stabilised biconjugate gradient for the linear system `operator(x) = rightHandSide`.
 *
 * Unlike `cg`, the operator does not have to be self-adjoint. `rightHandSide` and the result are tensors, or lists
 * with one tensor per input of the operator. If only some of the tensors are complex, inner products are taken over
 * real and imaginary parts as separate real unknowns.
 */
export async function bicg<T extends Output>(operator: OperatorLike, rhs: T, options: BiCGOptions = {}): Promise<T> {
  const { initialValue, preconditionerInverse, maxIterations = 128, tolerance = 1e-6, callback } = options
  const rightHandSide = outputs(rhs)
  if (!rightHandSide.length) throw new Error('rightHandSide cannot be empty')
  if (tolerance < 1.2e-7) console.warn(`Tolerance is very small (${tolerance}), roundoff may prevent convergence.`)
  let solution = rightHandSide.map((r) => zeros(r.shape, r.dtype))
  if (initialValue) {
    solution = outputs(initialValue).map((x) => x.detach())
    if (solution.length !== rightHandSide.length) throw new Error('Length mismatch in initialValue and rightHandSide')
    if (solution.some((s, k) => s.shape.join() !== rightHandSide[k].shape.join())) throw new Error('Shape mismatch in initialValue and rightHandSide')
  }
  const complex = rightHandSide.map((r) => isComplex(r.dtype))
  const forceReal = complex.some(Boolean) && !complex.every(Boolean)
  const vdot = (a: Tensor[], b: Tensor[]): Tensor => (forceReal ? dot(a, b).real() : dot(a, b))
  const converged = async (r: Tensor[]): Promise<boolean> => (await item(() => vdot(r, r).real())) <= tolerance ** 2

  const residual = tidy(() => applyOperator(operator, solution).map((y, k) => rightHandSide[k].sub(y)))
  const arbitrary = residual.map((r) => r.detach())
  type State = { solution: Tensor[]; residual: Tensor[]; searchDirection: Tensor[]; operatorSearch?: Tensor[]; alpha?: Tensor; omega?: Tensor; previous?: Tensor }
  let state: State = { solution, residual, searchDirection: residual.map((r) => r.detach()) }

  for (let iteration = 0; iteration < maxIterations; iteration++) {
    if (await converged(state.residual)) break
    const half = tidy(() => {
      const { residual, operatorSearch: oldOperatorSearch, alpha: oldAlpha, omega, previous } = state
      let searchDirection = state.searchDirection
      const arbitraryDotResidual = vdot(arbitrary, residual)
      if (previous && oldAlpha && omega && oldOperatorSearch) {
        const beta = arbitraryDotResidual.div(previous).mul(oldAlpha.div(omega))
        searchDirection = residual.map((r, k) => r.add(searchDirection[k].sub(oldOperatorSearch[k].mul(omega)).mul(beta)))
      }
      const preconditionedSearch = applyOperator(preconditionerInverse, searchDirection)
      const operatorSearch = applyOperator(operator, preconditionedSearch)
      const alpha = arbitraryDotResidual.div(vdot(arbitrary, operatorSearch))
      const interim = residual.map((r, k) => r.sub(operatorSearch[k].mul(alpha)))
      return { searchDirection, preconditionedSearch, operatorSearch, alpha, interim, previous: arbitraryDotResidual }
    })
    const done = await converged(half.interim)
    state = step([state, half] as const, ([{ solution, omega }]): State => {
      const { searchDirection, preconditionedSearch, operatorSearch, alpha, interim, previous } = half
      if (done) {
        solution = solution.map((x, k) => x.add(preconditionedSearch[k].mul(alpha)))
        return { solution, residual: interim, searchDirection, operatorSearch, alpha, omega, previous }
      }
      const preconditionedInterim = applyOperator(preconditionerInverse, interim)
      const operatorInterim = applyOperator(operator, preconditionedInterim)
      omega = vdot(operatorInterim, interim).div(vdot(operatorInterim, operatorInterim).real())
      solution = solution.map((x, k) => x.add(preconditionedSearch[k].mul(alpha)).add(preconditionedInterim[k].mul(omega!)))
      const residual = interim.map((r, k) => r.sub(operatorInterim[k].mul(omega!)))
      return { solution, residual, searchDirection, operatorSearch, alpha, omega, previous }
    })
    if (callback?.({ solution: state.solution, iterationNumber: iteration, residual: state.residual }) === false) break
  }
  return outputLike(rhs, step([state, arbitrary], () => state.solution))
}
