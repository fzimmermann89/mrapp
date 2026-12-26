import type { ProximableFunctional } from '../../operators/Functional.ts'
import { IdentityOp, LinearOperator } from '../../operators/LinearOperator.ts'
import { LinearOperatorMatrix } from '../../operators/LinearOperatorMatrix.ts'
import { outputLike, outputs } from '../../operators/Operator.ts'
import type { Output } from '../../operators/Operator.ts'
import { ProximableFunctionalSeparableSum } from '../../operators/ProximableFunctionalSeparableSum.ts'
import { Tensor, isComplex, item, step, tidy, zeros } from '../../tensor/index.ts'
import { dot } from '../../utils/dot.ts'
import { cg } from './cg.ts'
import type { OptimizerCallback, OptimizerStatus } from './OptimizerStatus.ts'

/**
 * Replacement of the proximal step of {@link admmL2}, e.g. a denoiser.
 *
 * It is called with `A x + u` and `tau` in place of `prox_{tau g}` and has to return tensors of the same count,
 * shapes and dtypes. `sigma` is the inverse penalty `tau`. It may return a promise, as a network does.
 */
export type ADMMSplitUpdate = (values: Tensor[], sigma: number | Tensor) => Tensor[] | Promise<Tensor[]>

/** Status that {@link admmLinear} passes to its callback. */
export interface ADMMLinearStatus extends OptimizerStatus {
  /** Evaluates the objective `f(x) + g(A x)` at the given primal variables. */
  objective: (...x: Tensor[]) => Tensor
  /** ADMM penalty parameter used for the z-update. */
  tau: number | Tensor
  /** Proximal/linearization parameter used for the x-update. */
  mu: number | Tensor
  /** Current auxiliary split variables, one per row of `A`. */
  z: Tensor[]
  /** Current scaled dual variables, one per row of `A`. */
  u: Tensor[]
}

/** Status that {@link admmL2} passes to its callback. */
export interface ADMML2Status extends OptimizerStatus {
  /** Evaluates the objective `1/2 ||Op x - b||^2 + g(A x)` at the given primal variables. Only if `g` is a functional. */
  objective?: (...x: Tensor[]) => Tensor
  /** ADMM penalty parameter; a tensor with a single element is passed as a scalar. */
  tau: number | Tensor
  /** Current auxiliary split variables, one per row of `A`. */
  z: Tensor[]
  /** Current scaled dual variables, one per row of `A`. */
  u: Tensor[]
  /** Split residual `A x - z`. */
  primalResidual: Tensor[]
  /** Dual residual `A^H (z - z_previous) / tau`. */
  dualResidual: Tensor[]
  /** `1/2 ||Op x - b||^2` of this iteration, evaluated when called. */
  dataFidelity: () => Tensor
}

/** Options of {@link admmLinear}. */
export interface ADMMLinearOptions {
  /** Positive ADMM penalty parameter for the z-update. */
  tau: number | Tensor
  /**
   * Positive linearization/proximal parameter for the x-update. For convergence `mu / tau` has to be sufficiently
   * small relative to `1 / ||A||_2^2`, which is not checked.
   */
  mu: number | Tensor
  /** Maximum number of iterations. Default 128. */
  maxIterations?: number
  /**
   * Relative stopping tolerance on the primal update, `||x_{k+1} - x_k||_2 < tolerance ||x_{k+1}||_2`, checked from
   * the second iteration on. Default 0, which disables the check.
   */
  tolerance?: number
  /** Initial split variables, by default `z_0 = A x_0`. */
  initialZ?: Tensor | Tensor[]
  /** Initial scaled dual variables, by default zero with the shapes of `z`. */
  initialU?: Tensor | Tensor[]
  /** Called after each iteration. If it returns `false`, the iterations stop. */
  callback?: OptimizerCallback<ADMMLinearStatus>
}

/** Options of {@link admmL2}. */
export interface ADMML2Options {
  /**
   * Positive ADMM penalty parameter, the inverse `1 / rho` of the augmented Lagrangian parameter. A tensor gives
   * one value per element of the split variables and has to broadcast to them; it has to be a scalar if `g` is a
   * function and to hold a single value for the residual stopping criterion.
   */
  tau: number | Tensor
  /** Maximum number of ADMM iterations. Default 128. */
  maxIterations?: number
  /** Relative tolerance of the stopping criterion. Default 0, which disables the check. */
  tolerance?: number
  /**
   * `'solution'` stops if `||x_new - x|| < tolerance ||x_new||`. `'residual'` stops if both
   * `||A x - z|| <= tolerance max(||A x||, ||z||)` and `||A^H (z - z_previous) / tau|| <= tolerance ||A^H u / tau||`.
   */
  stoppingCriterion?: 'solution' | 'residual'
  /** Initial split variables, by default `z_0 = A x_0`. */
  initialZ?: Tensor | Tensor[]
  /** Initial scaled dual variables, by default zero with the shapes of `z`. */
  initialU?: Tensor | Tensor[]
  /** Maximum number of CG iterations inside each x-update. Default 128. */
  cgMaxIterations?: number
  /** Tolerance of the L2 norm of the residual used by CG in each x-update. Default 1e-6. */
  cgTolerance?: number
  /** Called after each iteration. If it returns `false`, the iterations stop. */
  callback?: OptimizerCallback<ADMML2Status>
}

type Functional = ProximableFunctionalSeparableSum | ProximableFunctional

/** Squared L2 norm of a list of tensors. */
const normSquared = (values: Tensor[]): Tensor => dot(values, values).real()
/** `f` as a separable sum. */
const separableSum = (f: Functional): ProximableFunctionalSeparableSum => (f instanceof ProximableFunctionalSeparableSum ? f : new ProximableFunctionalSeparableSum(f))
/** `op` as an operator matrix; a single operator becomes a 1 x 1 matrix. */
const matrix = (op: LinearOperator | LinearOperatorMatrix): LinearOperatorMatrix => (op instanceof LinearOperator ? LinearOperatorMatrix.fromDiagonal(op) : op)

/** `value` as a list of `length` detached tensors; throws with `name` in the message if the count differs. */
function toTuple(length: number, value: Output, name: string): Tensor[] {
  const values = outputs(value).map((x) => x.detach())
  if (values.length !== length) throw new Error(`${name} must hold ${length} tensors`)
  return values
}

/** Whether `value` is real, finite and positive. */
async function isPositive(value: number | Tensor): Promise<boolean> {
  if (!(value instanceof Tensor)) return Number.isFinite(value) && value > 0
  if (isComplex(value.dtype)) return false
  return (await item(() => value.isFinite().logicalAnd(value.gt(0)).all())) !== 0
}

/** Whether the relative change from `old` to `current` is below `tolerance`. */
const smallChange = (old: Tensor[], current: Tensor[], tolerance: number): Tensor =>
  normSquared(old.map((x, k) => x.sub(current[k]))).lt(normSquared(current).mul(tolerance ** 2))

/**
 * Linearized ADMM for `min_x f(x) + g(A x)`.
 *
 * Solves convex composite problems in which `f` and `g` are proximable and `A` is linear. Single variables as well
 * as block variables are supported, by lists of tensors and matrices of linear operators: `f` has one functional
 * per column of `A` and `g` one per row.
 *
 * The algorithm applies the updates
 *
 * ```text
 * x_{k+1} = prox_{mu f}(x_k - mu / tau A^H (A x_k - z_k + u_k))
 * z_{k+1} = prox_{tau g}(A x_{k+1} + u_k)
 * u_{k+1} = u_k + A x_{k+1} - z_{k+1}
 * ```
 *
 * with the scaled dual variable `u`. For convergence, `mu / tau` has to be sufficiently small relative to the
 * squared operator norm of `A`. This is not checked.
 *
 * The iteration stops after `maxIterations` iterations, if the callback returns `false`, or, for a positive
 * `tolerance`, once the relative change of `x` is below it.
 *
 * @param f - Proximable functional `f`: a single functional or a separable sum.
 * @param g - Proximable functional `g`: a single functional or a separable sum.
 * @param operator - Linear operator `A` or a matrix of linear operators. `null` is the identity, for which `f` and
 *   `g` need the same number of functionals.
 * @param initialValues - Initial primal variables: a tensor, or a list with one tensor per column of `A`.
 * @param options - See {@link ADMMLinearOptions}.
 * @returns The final primal variables: a tensor if `initialValues` is a tensor and a list if it is a list.
 * @throws If `tau` or `mu` is not real, finite and positive, or if the numbers of functionals or of initial
 *   variables do not match the rows and columns of the operator.
 */
export async function admmLinear<T extends Output>(
  f: Functional,
  g: Functional,
  operator: LinearOperator | LinearOperatorMatrix | null,
  initialValues: T,
  options: ADMMLinearOptions,
): Promise<T> {
  const { tau, mu, maxIterations = 128, tolerance = 0, initialZ, initialU, callback } = options
  if (!(await isPositive(tau))) throw new Error('tau must be real and positive')
  if (!(await isPositive(mu))) throw new Error('mu must be real and positive')
  const [fSum, gSum] = [separableSum(f), separableSum(g)]
  if (operator === null && fSum.length !== gSum.length) throw new Error('If operator is null, f and g must have the same number of components')
  const operatorMatrix = operator === null ? LinearOperatorMatrix.fromDiagonal(...fSum.functionals.map(() => new IdentityOp())) : matrix(operator)
  const [nRows, nColumns] = operatorMatrix.shape
  if (gSum.length !== nRows) throw new Error('Number of rows in operator does not match number of functionals in g')
  if (fSum.length !== nColumns) throw new Error('Number of columns in operator does not match number of functionals in f')
  const adjoint = operatorMatrix.H
  const objective = (...x: Tensor[]): Tensor => fSum.forward(...x).add(gSum.forward(...operatorMatrix.forward(...x)))

  const x = toTuple(nColumns, initialValues, 'initialValues')
  const ax = tidy(() => operatorMatrix.forward(...x))
  const z = initialZ === undefined ? ax.map((y) => y.detach()) : toTuple(nRows, initialZ, 'initialZ')
  const u = initialU === undefined ? z.map((y) => zeros(y.shape, y.dtype)) : toTuple(nRows, initialU, 'initialU')
  type State = { x: Tensor[]; ax: Tensor[]; z: Tensor[]; u: Tensor[]; converged?: Tensor }
  let state: State = { x, ax, z, u }
  for (let iteration = 0; iteration < maxIterations; iteration++) {
    state = step(state, ({ x: old, ax, z, u }) => {
      const gradientStep = adjoint.forward(...ax.map((y, k) => y.sub(z[k]).add(u[k]).div(tau)))
      const x = fSum.prox(
        old.map((xi, k) => xi.sub(gradientStep[k].mul(mu))),
        mu,
      )
      ax = operatorMatrix.forward(...x)
      z = gSum.prox(
        ax.map((y, k) => y.add(u[k])),
        tau,
      )
      u = u.map((ui, k) => ui.add(ax[k]).sub(z[k]))
      // the default initial values of the split cancel the first gradient step
      if (tolerance > 0 && iteration > 0) return { x, ax, z, u, converged: smallChange(old, x, tolerance) }
      return { x, ax, z, u }
    })
    if (state.converged && (await state.converged.item())) break
    if (callback?.({ solution: state.x, iterationNumber: iteration, objective, tau, mu, z: state.z, u: state.u }) === false) break
  }
  return outputLike(initialValues, step(state, ({ x }) => x))
}

/**
 * ADMM for `min_x 1/2 ||Op x - b||_2^2 + g(A x)`.
 *
 * Targets inverse problems with a quadratic data fidelity and a proximable regularization in transformed
 * coordinates. Introducing `z = A x`, ADMM uses
 *
 * ```text
 * x_{k+1} = argmin_x 1/2 ||Op x - b||_2^2 + 1 / (2 tau) ||A x - z_k + u_k||_2^2
 * z_{k+1} = prox_{tau g}(A x_{k+1} + u_k)
 * u_{k+1} = u_k + A x_{k+1} - z_{k+1}
 * ```
 *
 * The x-update is solved with {@link cg}, started from `x_k`, on the normal equations
 * `(Op^H Op + A^H A / tau) x = Op^H b + A^H (z - u) / tau`.
 *
 * `g` can also be a function that replaces the proximal step, e.g. a denoiser (plug-and-play ADMM); there is then
 * no objective.
 *
 * The iteration stops after `maxIterations` iterations, if the callback returns `false`, or, for a positive
 * `tolerance`, once the `stoppingCriterion` is fulfilled.
 *
 * @param g - Proximable regularizer: a single functional, a separable sum with one functional per row of `a`, or a
 *   function that replaces the proximal step.
 * @param op - Forward operator `Op` of the data term: a linear operator or a matrix of linear operators.
 * @param b - Data: a tensor, or a list with one tensor per row of `op`.
 * @param a - Linear operator `A` used for the splitting in `g(A x)`, with as many columns as `op`.
 * @param initialValues - Initial primal variables: a tensor, or a list with one tensor per column of `op`.
 * @param options - See {@link ADMML2Options}.
 * @returns The final primal variables: a tensor if `initialValues` is a tensor and a list if it is a list.
 * @throws If `tau` is not real, finite and positive or has a shape that is not allowed, if the operators, the
 *   functionals and the variables do not match in number, or if a split update function changes count, shape or
 *   dtype of its input.
 */
export async function admmL2<T extends Output>(
  g: Functional | ADMMSplitUpdate,
  op: LinearOperator | LinearOperatorMatrix,
  b: Output,
  a: LinearOperator | LinearOperatorMatrix,
  initialValues: T,
  options: ADMML2Options,
): Promise<T> {
  const { maxIterations = 128, tolerance = 0, stoppingCriterion = 'solution', initialZ, initialU, callback } = options
  const { cgMaxIterations = 128, cgTolerance = 1e-6 } = options
  const functional = typeof g === 'function' ? undefined : separableSum(g)
  const splitUpdate: ADMMSplitUpdate = typeof g === 'function' ? g : (values, sigma) => tidy(() => functional!.prox(values, sigma))

  // a handle of its own, disposed with the other tensors of the setup when the iterations end
  let tau = options.tau instanceof Tensor ? options.tau.detach() : options.tau
  if (tau instanceof Tensor && isComplex(tau.dtype)) {
    const complexTau = tau
    if (await item(() => complexTau.imag().ne(0).any())) throw new Error('tau must be positive finite and real')
    tau = step(complexTau, (t) => t.real())
  }
  if (!(await isPositive(tau))) throw new Error('tau must be positive finite and real')
  if (!functional && tau instanceof Tensor && tau.rank !== 0) throw new Error('tau must be a scalar for callable split updates')
  if (stoppingCriterion === 'residual' && tau instanceof Tensor && tau.size !== 1) throw new Error('tau must contain a single value for residual stopping')
  if (tau instanceof Tensor && tau.size === 1) tau = step(tau, (t) => t.reshape([]))
  const invTau = tau instanceof Tensor ? tau.reciprocal() : 1 / tau

  const [opMatrix, aMatrix] = [matrix(op), matrix(a)]
  const [nDataRows, nX] = opMatrix.shape
  const [nRegRows, nXA] = aMatrix.shape
  if (nX !== nXA) throw new Error('op and a must have matching number of columns')
  if (functional && functional.length !== nRegRows) throw new Error('Number of functionals in g must match rows of a')
  const x = toTuple(nX, initialValues, 'initialValues')
  const bTuple = toTuple(nDataRows, b, 'b')
  const ax = tidy(() => aMatrix.forward(...x))
  const z = initialZ === undefined ? ax.map((y) => y.detach()) : toTuple(nRegRows, initialZ, 'initialZ')
  const u = initialU === undefined ? z.map((y) => zeros(y.shape, y.dtype)) : toTuple(nRegRows, initialU, 'initialU')
  const matches = (values: Tensor[]): boolean =>
    values.length === ax.length && values.every((v, k) => v.shape.join() === ax[k].shape.join() && v.dtype === ax[k].dtype)
  if (!functional && !matches(z)) throw new Error('initialZ must match split shape and dtype')
  if (!functional && !matches(u)) throw new Error('initialU must match split shape and dtype')

  const dataFidelity = (...values: Tensor[]): Tensor => normSquared(opMatrix.forward(...values).map((y, k) => y.sub(bTuple[k]))).mul(0.5)
  const objective = (...values: Tensor[]): Tensor => dataFidelity(...values).add(functional!.forward(...aMatrix.forward(...values)))
  const norm = (values: Tensor[]): Tensor => normSquared(values).sqrt()
  const aAdjoint = aMatrix.H
  // a tau per element of the split weights the rows of `a`
  const scaled = (values: Tensor[]): Tensor[] => values.map((v) => v.mul(invTau))
  const h = opMatrix.gram.add(invTau instanceof Tensor && invTau.rank > 0 ? aAdjoint.compose(aMatrix.rmul(invTau)) : aMatrix.gram.rmul(invTau))
  const opAdjointB = tidy(() => opMatrix.H.forward(...bTuple))
  const residualStopping = stoppingCriterion === 'residual' && tolerance > 0

  type State = { x: Tensor[]; z: Tensor[]; u: Tensor[]; ax: Tensor[]; primalResidual?: Tensor[]; dualResidual?: Tensor[]; converged?: Tensor }
  let state: State = { x, z, u, ax }
  for (let iteration = 0; iteration < maxIterations; iteration++) {
    const rhs = tidy(() => {
      const split = aAdjoint.forward(...scaled(state.z.map((zi, k) => zi.sub(state.u[k]))))
      return opAdjointB.map((r, k) => r.add(split[k]))
    })
    const xNew = await cg(h, rhs, { initialValue: state.x, maxIterations: cgMaxIterations, tolerance: cgTolerance })
    rhs.forEach((r) => r.dispose())
    const ax = tidy(() => aMatrix.forward(...xNew))
    const shifted = ax.map((y, k) => y.add(state.u[k]))
    const z = await splitUpdate(shifted, tau)
    shifted.forEach((y) => !z.includes(y) && y.dispose())
    if (!functional && !matches(z)) throw new Error('split update output must preserve tensor count, shape and dtype')
    state = step(state, ({ x: xOld, z: zOld, u }): State => {
      const primalResidual = ax.map((y, k) => y.sub(z[k]))
      u = u.map((ui, k) => ui.add(primalResidual[k]))
      const next: State = { x: xNew, z, u, ax, primalResidual }
      if (callback || residualStopping) next.dualResidual = aAdjoint.forward(...scaled(z.map((zi, k) => zi.sub(zOld[k]))))
      // in the first iteration x can be unchanged, because z and u only fit the initial values
      if (tolerance > 0 && stoppingCriterion === 'solution' && iteration > 0) next.converged = smallChange(xOld, xNew, tolerance)
      if (residualStopping) {
        const primalScale = norm(ax).maximum(norm(z))
        const dualScale = norm(aAdjoint.forward(...u).map((y) => y.mul(invTau)))
        next.converged = norm(primalResidual).le(primalScale.mul(tolerance)).logicalAnd(norm(next.dualResidual!).le(dualScale.mul(tolerance)))
      }
      return next
    })
    const current = state
    if (stoppingCriterion === 'solution' && current.converged && (await current.converged.item())) break
    if (callback) {
      const status: ADMML2Status = {
        solution: current.x,
        iterationNumber: iteration,
        tau,
        z: current.z,
        u: current.u,
        primalResidual: current.primalResidual!,
        dualResidual: current.dualResidual!,
        dataFidelity: () => dataFidelity(...current.x),
      }
      if (functional) status.objective = objective
      if (callback(status) === false) break
    }
    if (residualStopping && (await current.converged!.item())) break
  }
  return outputLike(initialValues, step([state, tau, invTau, opAdjointB, bTuple], () => state.x))
}
