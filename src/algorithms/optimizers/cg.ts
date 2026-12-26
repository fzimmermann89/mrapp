import { LinearOperator } from '../../operators/LinearOperator.ts'
import { LinearOperatorMatrix } from '../../operators/LinearOperatorMatrix.ts'
import { item, step, tidy, where, zeros } from '../../tensor/index.ts'
import { outputLike, outputs } from '../../operators/Operator.ts'
import type { Output } from '../../operators/Operator.ts'
import type { Operand, Tensor } from '../../tensor/index.ts'
import { dot } from '../../utils/dot.ts'
import type { OptimizerCallback, OptimizerStatus } from './OptimizerStatus.ts'

/** Status that {@link cg} passes to its callback. */
export interface CGStatus extends OptimizerStatus {
  /** Residual `r_k = b - H x_k` of the current solution, one tensor per tensor of the right-hand side. */
  residual: Tensor[]
  /** Preconditioned residual `M^{-1} r_k`; the residual itself if there is no preconditioner. */
  preconditionedResidual: Tensor[]
}

/**
 * What the linear solvers accept as an operator or preconditioner: a linear operator, a matrix of linear
 * operators, or a function that maps the unknown tensors to a tensor or a list of tensors.
 */
export type OperatorLike = LinearOperator | LinearOperatorMatrix | ((...x: Tensor[]) => Output)

/** Options of {@link cg}. */
export interface CGOptions {
  /** Initial guess `x_0`, with the shapes of the right-hand side. Default zero. */
  initialValue?: Output
  /** Preconditioner `M^{-1}`, an approximate inverse of the operator. By default no preconditioning is applied. */
  preconditionerInverse?: OperatorLike
  /** Maximum number of iterations. Default 128. */
  maxIterations?: number
  /**
   * Tolerance for the L2 norm of the residual `||r_k||_2`. Default 1e-4. With zero, `maxIterations` iterations are
   * run and the residual is never read back from the device.
   */
  tolerance?: number
  /** Called after each iteration. If it returns `false`, the iteration stops. */
  callback?: OptimizerCallback<CGStatus>
}

/**
 * Apply an operator to a list of tensors.
 *
 * @param operator - Operator, operator matrix or function. If `undefined`, the identity.
 * @param x - Inputs of the operator.
 * @returns The outputs as a list; `x` itself if there is no operator.
 */
export function applyOperator(operator: OperatorLike | undefined, x: Tensor[]): Tensor[] {
  if (!operator) return x
  return outputs(typeof operator === 'function' ? operator(...x) : (operator as LinearOperatorMatrix).forward(...x))
}

/** Zero where the denominator vanishes, which keeps the iterates and their gradients finite once the residual is zero. */
const ratio = (a: Tensor, b: Tensor): Tensor => where(b.eq(0), 0, a.div(where(b.eq(0), 1, b)))

/** `product` is the inner product of the direction with the residual, `previous` that of the state before. */
type State = { solution: Tensor[]; residual: Tensor[]; conjugate: Tensor[]; direction: Tensor[]; product: Tensor; squaredNorm: Tensor; previous?: Tensor }

/**
 * The state before the first and after each iteration of the conjugate gradient, which owns its tensors. With
 * `frozenBelow`, an iteration that starts with a residual norm of at most this value changes neither solution nor
 * residual.
 */
function* iterate(
  operator: OperatorLike,
  rhs: Tensor[],
  options: Pick<CGOptions, 'initialValue' | 'preconditionerInverse'>,
  frozenBelow?: Operand,
): Generator<State, never> {
  const { initialValue, preconditionerInverse } = options
  // `step` disposes the previous state: the arguments enter it as handles of their own, which keep their graph
  const own = (x: Tensor): Tensor => x.reshape(x.shape)
  const solution = initialValue === undefined ? rhs.map((r) => zeros(r.shape, r.dtype)) : outputs(initialValue).map(own)
  if (solution.length !== rhs.length) throw new Error('Length mismatch in initialValue and rightHandSide')
  if (solution.some((s, k) => s.shape.join() !== rhs[k].shape.join())) throw new Error('Shape mismatch in initialValue and rightHandSide')
  const residual = initialValue === undefined ? rhs.map(own) : tidy(() => applyOperator(operator, solution).map((y, k) => rhs[k].sub(y)))
  // the preconditioned residual belongs to the residual of the same state
  const direction = tidy(() => applyOperator(preconditionerInverse, residual))
  // without a preconditioner the direction is the residual, and their product its squared norm
  const products = (residual: Tensor[], direction: Tensor[]): Pick<State, 'product' | 'squaredNorm'> => {
    const product = dot(residual, direction).real()
    return { product, squaredNorm: preconditionerInverse ? dot(residual, residual).real() : product }
  }
  let state: State = { solution, residual, conjugate: direction.map(own), direction, ...tidy(() => products(residual, direction)) }
  for (;;) {
    yield state
    state = step(state, ({ solution, residual, conjugate, direction, product, squaredNorm, previous }) => {
      if (previous) {
        const beta = ratio(product, previous)
        conjugate = direction.map((d, k) => d.add(conjugate[k].mul(beta)))
      }
      const operatorConjugate = applyOperator(operator, conjugate)
      let alpha = ratio(product, dot(conjugate, operatorConjugate).real())
      if (frozenBelow !== undefined) alpha = where(squaredNorm.sqrt().le(frozenBelow), 0, alpha)
      const next = residual.map((r, k) => r.sub(operatorConjugate[k].mul(alpha)))
      const nextDirection = applyOperator(preconditionerInverse, next)
      return { solution: solution.map((s, k) => s.add(conjugate[k].mul(alpha))), residual: next, conjugate, direction: nextDirection, ...products(next, nextDirection), previous: product }
    })
  }
}

/**
 * (Preconditioned) conjugate gradient for solving `H x = b`.
 *
 * `H` is a self-adjoint positive semidefinite linear operator and `b` is the right-hand side. The method performs
 * the following steps:
 *
 * 1. Initialize the residual `r_0 = b - H x_0` with the initial guess `x_0`.
 * 2. Set the search direction `p_0 = r_0`.
 * 3. For each iteration `k = 0, 1, 2, ...`:
 *    - `alpha_k = (r_k^H r_k) / (p_k^H H p_k)`
 *    - Update the solution: `x_{k+1} = x_k + alpha_k p_k`
 *    - Compute the new residual: `r_{k+1} = r_k - alpha_k H p_k`
 *    - `beta_k = (r_{k+1}^H r_{k+1}) / (r_k^H r_k)` and the search direction `p_{k+1} = r_{k+1} + beta_k p_k`
 *
 * With `preconditionerInverse`, which computes `M^{-1} r`, the system `M^{-1} H x = M^{-1} b` is solved implicitly:
 * the inner products `r^H r` above become `r^H M^{-1} r` and `r` in the search direction becomes `M^{-1} r`.
 *
 * The operator can be a linear operator, a matrix of linear operators, or a function. It is not verified that it
 * is self-adjoint and positive semidefinite; the result is silently wrong if it is not. A batch of `N` systems is
 * solved jointly if the right-hand side has a batch dimension and the operator treats it as `H` being
 * block-diagonal. The step is then shared by all systems.
 *
 * The iteration stops after `maxIterations` iterations, if the callback returns `false`, or, for a positive
 * `tolerance`, once `||r_k||_2` is at most `tolerance`. In the last case it also stops once the residual consists
 * of float32 rounding errors only, `||r_k||_2 <= 4.8e-7 max(||b||_2, ||r_0||_2)`, which further iterations would
 * amplify.
 *
 * See [Hestenes1952], [Nocedal2006] and [WikipediaCG] for more information.
 *
 * References:
 * - [Hestenes1952] Hestenes MR, Stiefel E (1952) Methods of conjugate gradients for solving linear systems.
 *   Journal of Research of the National Bureau of Standards 49(6), 409-436.
 * - [Nocedal2006] Nocedal J (2006) Numerical Optimization (2nd ed.). Springer.
 * - [WikipediaCG] https://en.wikipedia.org/wiki/Conjugate_gradient
 *
 * @param operator - Self-adjoint operator `H`.
 * @param rightHandSide - Right-hand side `b`: a tensor, or for an operator matrix or a function of several tensors
 *   a list with one tensor per column.
 * @param options - See {@link CGOptions}.
 * @returns An approximate solution of `H x = b`: a tensor if `rightHandSide` is a tensor and a list if it is a list.
 * @throws If `initialValue` does not match `rightHandSide` in length or shapes.
 */
export async function cg<T extends Output>(operator: OperatorLike, rightHandSide: T, options: CGOptions = {}): Promise<T> {
  const { maxIterations = 128, tolerance = 1e-4, callback } = options
  const rhs = outputs(rightHandSide)
  const states = iterate(operator, rhs, options)
  let state = states.next().value
  // without a tolerance there is nothing to read back, which keeps the GPU queue running
  let [limit, squaredNorm] = [0, Infinity]
  if (tolerance > 0) {
    squaredNorm = await state.squaredNorm.item()
    limit = Math.max(tolerance ** 2, (4 * 1.2e-7) ** 2 * Math.max(await item(() => dot(rhs, rhs).real()), squaredNorm))
  }
  for (let iteration = 0; iteration < maxIterations && squaredNorm > limit; iteration++) {
    state = states.next().value
    const status = { solution: state.solution, iterationNumber: iteration, residual: state.residual, preconditionedResidual: state.direction }
    if (callback?.(status) === false) break
    if (tolerance > 0) squaredNorm = await state.squaredNorm.item()
  }
  return outputLike(rightHandSide, step(state, ({ solution }) => solution))
}

/**
 * Conjugate gradient with a fixed number of iterations.
 *
 * Solves the same problem as {@link cg} with the same iteration, but nothing is read back from the device. It is
 * therefore synchronous, differentiable through the iterations, and cannot stop early: once the norm of the
 * residual is at most `tolerance`, the remaining iterations leave solution and residual unchanged.
 *
 * @param operator - Self-adjoint positive semidefinite operator `H`.
 * @param rightHandSide - Right-hand side `b`: a tensor or a list of tensors.
 * @param iterations - Number of iterations that are performed.
 * @param options.initialValue - Initial guess `x_0`. Default zero.
 * @param options.preconditionerInverse - Preconditioner `M^{-1}`.
 * @param options.tolerance - Norm of the residual `||r_k||_2` at or below which the solution is frozen. A number or
 *   a scalar tensor. By default the solution is never frozen.
 * @returns An approximate solution of `H x = b`: a tensor if `rightHandSide` is a tensor and a list if it is a list.
 * @throws If `initialValue` does not match `rightHandSide` in length or shapes.
 */
export function cgFixed<T extends Output>(
  operator: OperatorLike,
  rightHandSide: T,
  iterations: number,
  options: Pick<CGOptions, 'initialValue' | 'preconditionerInverse'> & { tolerance?: Operand } = {},
): T {
  const states = iterate(operator, outputs(rightHandSide), options, options.tolerance)
  let state = states.next().value
  for (let iteration = 0; iteration < iterations; iteration++) state = states.next().value
  return outputLike(rightHandSide, step(state, ({ solution }) => solution))
}
