import { outputLike, outputs } from '../../operators/Operator.ts'
import type { Output } from '../../operators/Operator.ts'
import { isComplex, item, step, tidy, zeros } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { dot } from '../../utils/dot.ts'
import { applyOperator } from './cg.ts'
import type { OperatorLike } from './cg.ts'
import type { OptimizerCallback, OptimizerStatus } from './OptimizerStatus.ts'

/** Status that {@link bicg} passes to its callback. */
export interface BiCGStatus extends OptimizerStatus {
  /** Residual `b - H x` of the current solution, one tensor per tensor of the right-hand side. */
  residual: Tensor[]
}

/** Options of {@link bicg}. */
export interface BiCGOptions {
  /** Initial guess `x_0`, with the shapes of the right-hand side. Default zero. */
  initialValue?: Output
  /** Preconditioner `M^{-1}`, an approximate inverse of the operator. By default no preconditioning is applied. */
  preconditionerInverse?: OperatorLike
  /** Maximum number of iterations. Default 128. */
  maxIterations?: number
  /**
   * Tolerance for the L2 norm of the residual `||r_k||_2`. Default 1e-6. Values below the float32 precision of
   * 1.2e-7 give a warning, as roundoff may then prevent convergence.
   */
  tolerance?: number
  /** Called at the end of each iteration. If it returns `false`, the iteration stops. */
  callback?: OptimizerCallback<BiCGStatus>
}

/**
 * (Preconditioned) bi-conjugate gradient stabilized method (BiCGSTAB) for solving `H x = b`.
 *
 * `H` is a linear operator, which unlike for {@link cg} does not have to be self-adjoint, and `b` is the
 * right-hand side. Several systems can be solved jointly if the operator and the tensors handle batch dimensions.
 *
 * The method performs the following steps:
 *
 * 1. Initialize `x_0`, compute the residual `r_0 = b - H x_0` and set the shadow residual `rHat_0 = r_0`.
 * 2. For iteration `k = 1, 2, ...`:
 *    1. `rho_k = rHat_0^H r_{k-1}`
 *    2. `beta_{k-1} = (rho_k / rho_{k-1}) (alpha_{k-1} / omega_{k-1})`
 *    3. Search direction `p_k = r_{k-1} + beta_{k-1} (p_{k-1} - omega_{k-1} v_{k-1})`; `p_1 = r_0`.
 *    4. `y_k = M^{-1} p_k` and `v_k = H y_k`
 *    5. Step size `alpha_k = rho_k / (rHat_0^H v_k)`
 *    6. Intermediate residual `s_k = r_{k-1} - alpha_k v_k`. If `||s_k||_2` is at most the tolerance, set
 *       `x_k = x_{k-1} + alpha_k y_k` and stop.
 *    7. `z_k = M^{-1} s_k` and `t_k = H z_k`
 *    8. Stabilization factor `omega_k = (t_k^H s_k) / (t_k^H t_k)`
 *    9. `x_k = x_{k-1} + alpha_k y_k + omega_k z_k` and `r_k = s_k - omega_k t_k`
 *
 * With `preconditionerInverse`, which computes `M^{-1} r`, the system `M^{-1} H x = M^{-1} b` is solved implicitly.
 * The iteration stops if `||r_k||_2` or `||s_k||_2` is at most `tolerance`, after `maxIterations` iterations, or if
 * the callback returns `false`.
 *
 * If only some of the tensors of the right-hand side are complex, inner products are taken over real and imaginary
 * parts as separate real unknowns.
 *
 * References:
 * - [VanDerVorst1992] Van der Vorst HA (1992) Bi-CGSTAB: A Fast and Smoothly Converging Variant of Bi-CG for the
 *   Solution of Nonsymmetric Linear Systems. SIAM Journal on Scientific and Statistical Computing 13(2), 631-644.
 * - [WikipediaBiCGSTAB] https://en.wikipedia.org/wiki/Bi-conjugate_gradient_stabilized_method
 *
 * @param operator - Linear operator `H`, a matrix of operators, or a function of the unknown tensors.
 * @param rhs - Right-hand side `b`: a tensor, or a list with one tensor per unknown of the operator.
 * @param options - See {@link BiCGOptions}.
 * @returns An approximate solution `x` of `H x = b`: a tensor if `rhs` is a tensor and a list if it is a list.
 * @throws If `rhs` is empty or if `initialValue` does not match `rhs` in length or shapes.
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
