import { LinearOperator } from '../../operators/LinearOperator.ts'
import { LinearOperatorMatrix } from '../../operators/LinearOperatorMatrix.ts'
import { item, step, tidy, where, zeros } from '../../tensor/index.ts'
import { outputLike, outputs } from '../../operators/Operator.ts'
import type { Output } from '../../operators/Operator.ts'
import type { Operand, Tensor } from '../../tensor/index.ts'
import { dot } from '../../utils/dot.ts'
import type { OptimizerCallback, OptimizerStatus } from './OptimizerStatus.ts'

export interface CGStatus extends OptimizerStatus {
  residual: Tensor[]
  preconditionedResidual: Tensor[]
}

export type OperatorLike = LinearOperator | LinearOperatorMatrix | ((...x: Tensor[]) => Output)

export interface CGOptions {
  /** Start of the iteration, by default zero. */
  initialValue?: Output
  /** Approximate inverse of the operator, applied to the residual. */
  preconditionerInverse?: OperatorLike
  maxIterations?: number
  /** The iteration stops once the norm of the residual is below this value. */
  tolerance?: number
  callback?: OptimizerCallback<CGStatus>
}

/** The list of outputs of `operator` for the list of inputs `x`; without an operator `x` itself. */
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
 * (Preconditioned) conjugate gradient for the linear system `operator(x) = rightHandSide`.
 *
 * The operator has to be self-adjoint and positive semidefinite. For an operator matrix, or a function of several
 * tensors, `rightHandSide` and the result are lists with one tensor per column; a tensor gives a tensor. With a
 * `tolerance` the iteration also stops once the residual consists of rounding errors only, which further iterations
 * would amplify.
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
 * `iterations` steps of `cg`. Nothing is read back, so it is synchronous and cannot stop early: once the norm of
 * the residual is at most `tolerance`, which may be a tensor, the remaining iterations leave the solution unchanged.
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
