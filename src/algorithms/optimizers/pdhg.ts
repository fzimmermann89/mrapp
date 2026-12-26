import type { ProximableFunctional } from '../../operators/Functional.ts'
import { ZeroFunctional } from '../../operators/functionals/ZeroFunctional.ts'
import { IdentityOp, LinearOperator } from '../../operators/LinearOperator.ts'
import { LinearOperatorMatrix } from '../../operators/LinearOperatorMatrix.ts'
import { ProximableFunctionalSeparableSum } from '../../operators/ProximableFunctionalSeparableSum.ts'
import { Generator, Tensor, step, tidy, tidyAsync, zeros } from '../../tensor/index.ts'
import { dot } from '../../utils/dot.ts'
import type { OptimizerCallback, OptimizerStatus } from './OptimizerStatus.ts'

/** Status that {@link pdhg} passes to its callback. */
export interface PDHGStatus extends OptimizerStatus {
  /** Evaluates the objective `f(K x) + g(x)` at the given primal variables. */
  objective: (...x: Tensor[]) => Tensor
  /** Dual step size `sigma`. */
  dualStepsize: number | Tensor
  /** Primal step size `tau`. */
  primalStepsize: number | Tensor
  /** Relaxation parameter `theta`. */
  relaxation: number
  /** Dual variables `z_k`, one tensor per row of the operator. */
  duals: Tensor[]
  /** Relaxed primal variables `xBar_k`, one tensor per column of the operator. */
  relaxed: Tensor[]
}

/** Options of {@link pdhg}. */
export interface PDHGOptions {
  /** Maximum number of iterations. Default 32. */
  maxIterations?: number
  /**
   * Tolerance for the relative change of the primal solution, `||x_{k+1} - x_k||_2 < tolerance ||x_{k+1}||_2`.
   * Default 0, for which `maxIterations` iterations are run.
   */
  tolerance?: number
  /** Primal step size `tau`. By default chosen from the operator norm, see {@link pdhg}. */
  primalStepsize?: number | Tensor
  /** Dual step size `sigma`. By default chosen from the operator norm, see {@link pdhg}. */
  dualStepsize?: number | Tensor
  /** Relaxation parameter `theta` in `[0, 1]`. Default 1. */
  relaxation?: number
  /** Relaxed primal variables for a warm start, one per column of the operator. Default `initialValues`. */
  initialRelaxed?: Tensor[]
  /** Dual variables for a warm start, one per row of the operator. Default zero. */
  initialDuals?: Tensor[]
  /** Called after each iteration. If it returns `false`, the algorithm stops at that iteration. */
  callback?: OptimizerCallback<PDHGStatus>
}

type Functional = ProximableFunctionalSeparableSum | ProximableFunctional | null

/** `f` as a separable sum; `null` becomes `length` zero functionals. */
function separableSum(f: Functional, length: number): ProximableFunctionalSeparableSum {
  if (f === null) return new ProximableFunctionalSeparableSum(...Array.from({ length }, () => new ZeroFunctional()))
  if (f instanceof ProximableFunctionalSeparableSum) return f
  return new ProximableFunctionalSeparableSum(f)
}

/** The step that fulfils `step * other = 0.95 / norm^2`, or `0.95 / norm` if neither step is given. */
function stepsizeFor(norm: number, other?: number | Tensor): number | Tensor {
  if (norm === 0) return 1
  if (other === undefined) return 0.95 / norm
  if (other instanceof Tensor) return other.mul(norm ** 2).reciprocal().mul(0.95)
  return 0.95 / (norm ** 2 * other)
}

/**
 * Primal-dual hybrid gradient algorithm (PDHG).
 *
 * Solves the minimization problem `min_x f(K x) + g(x)` with a linear operator `K` and proper, convex,
 * lower-semicontinuous functionals `f` and `g`. PDHG is a primal-dual algorithm that performs the steps
 *
 * ```text
 * z_{k+1} = prox_{sigma f*}(z_k + sigma K xBar_k)
 * x_{k+1} = prox_{tau g}(x_k - tau K^H z_{k+1})
 * xBar_{k+1} = x_{k+1} + theta (x_{k+1} - x_k)
 * ```
 *
 * where `prox` is the proximal operator, `f*` the convex conjugate of `f`, `tau` and `sigma` the primal and dual
 * step sizes and `theta` in `[0, 1]` the relaxation parameter.
 *
 * The operator is a linear operator or an `m x n` matrix of linear operators, and `f` and `g` are single
 * functionals or separable sums of `m` and `n` functionals. The problem solved is thus
 * `min_{x = (x_1, ..., x_n)} sum_{i=1}^m f_i((K x)_i) + sum_{j=1}^n g_j(x_j)`.
 *
 * If neither step size is given, both are `0.95 / ||K||_2`. If one is given, the other is chosen such that
 * `tau sigma = 0.95 / ||K||_2^2`. The operator norm `||K||_2` is then estimated by a power iteration that starts
 * from random values, which can be expensive.
 *
 * For a warm start the initial relaxed primal and dual variables can be given, e.g. from the status of a previous
 * run. The iteration stops after `maxIterations` iterations, if the callback returns `false`, or, for a positive
 * `tolerance`, once the relative change of the primal solution is below it.
 *
 * @param f - Functional `f`. `null` is the zero functional.
 * @param g - Functional `g`. `null` is the zero functional.
 * @param operator - Linear operator or matrix of linear operators `K`. `null` is the identity; `f` and `g` then
 *   need the same number of functionals.
 * @param initialValues - Initial guess of the solution, one tensor per column of the operator.
 * @param options - See {@link PDHGOptions}.
 * @returns The primal solution, one tensor per column of the operator. If both `f` and `g` are `null`, a warning
 *   is logged and `initialValues` itself is returned.
 * @throws If the numbers of functionals, initial values or warm start variables do not match the rows and columns
 *   of the operator.
 */
export async function pdhg(
  f: Functional,
  g: Functional,
  operator: LinearOperator | LinearOperatorMatrix | null,
  initialValues: Tensor[],
  options: PDHGOptions = {},
): Promise<Tensor[]> {
  const { maxIterations = 32, tolerance = 0, relaxation = 1, initialRelaxed, initialDuals, callback } = options
  if (f === null && g === null) {
    console.warn('Both f and g are null. The objective is constant. Returning the initial values as a possible solution')
    return initialValues
  }
  let operatorMatrix: LinearOperatorMatrix
  if (operator === null) {
    // a missing functional is zero for every initial value
    const count = (h: Functional): number => (h instanceof ProximableFunctionalSeparableSum ? h.length : h === null ? initialValues.length : 1)
    const [nRows, nColumns] = [count(f), count(g)]
    if (nRows !== nColumns) throw new Error('If operator is null, the number of elements in f and g should be the same')
    operatorMatrix = LinearOperatorMatrix.fromDiagonal(...Array.from({ length: nRows }, () => new IdentityOp()))
  } else if (operator instanceof LinearOperator) {
    operatorMatrix = LinearOperatorMatrix.fromDiagonal(operator)
  } else {
    operatorMatrix = operator
  }
  const [nRows, nColumns] = operatorMatrix.shape
  if (initialValues.length !== nColumns) throw new Error('initialValues length must match number of columns')
  if (initialRelaxed && initialRelaxed.length !== nColumns) throw new Error('initialRelaxed length must match number of columns')
  if (initialDuals && initialDuals.length !== nRows) throw new Error('initialDuals length must match number of rows')
  const fSum = separableSum(f, nRows)
  const gSum = separableSum(g, nColumns)
  if (fSum.length !== nRows) throw new Error('Number of rows in operator does not match number of functionals in f')
  if (gSum.length !== nColumns) throw new Error('Number of columns in operator does not match number of functionals in g')

  let { primalStepsize, dualStepsize } = options
  if (primalStepsize === undefined || dualStepsize === undefined) {
    const norm = await tidyAsync(async (own) => {
      const rng = new Generator()
      const norms = own(await operatorMatrix.operatorNorm(own(() => initialValues.map((v) => rng.randn(v.shape, v.dtype)))))
      return own(() => norms.max()).item()
    })
    ;[primalStepsize, dualStepsize] = [primalStepsize ?? stepsizeFor(norm, dualStepsize), dualStepsize ?? stepsizeFor(norm, primalStepsize)]
  }
  const [tau, sigma] = [primalStepsize, dualStepsize]
  const adjoint = operatorMatrix.H
  const objective = (...x: Tensor[]): Tensor => fSum.forward(...operatorMatrix.forward(...x)).add(gSum.forward(...x))

  type State = { primals: Tensor[]; relaxed: Tensor[]; duals: Tensor[]; converged?: Tensor }
  let state: State = {
    primals: initialValues.map((x) => x.detach()),
    relaxed: (initialRelaxed ?? initialValues).map((x) => x.detach()),
    duals: initialDuals?.map((x) => x.detach()) ?? tidy(() => operatorMatrix.forward(...initialValues).map((y) => zeros(y.shape, y.dtype))),
  }
  for (let iteration = 0; iteration < maxIterations; iteration++) {
    state = step(state, ({ primals: old, relaxed, duals }) => {
      const ascent = operatorMatrix.forward(...relaxed).map((y, k) => duals[k].add(y.mul(sigma)))
      duals = fSum.proxConvexConj(ascent, sigma)
      const descent = adjoint.forward(...duals).map((y, k) => old[k].sub(y.mul(tau)))
      const primals = gSum.prox(descent, tau)
      relaxed = primals.map((x, k) => old[k].add(x.sub(old[k]).mul(1 + relaxation)))
      if (tolerance === 0) return { primals, relaxed, duals }
      const change = primals.map((x, k) => old[k].sub(x))
      const converged = dot(change, change).real().lt(dot(primals, primals).real().mul(tolerance ** 2))
      return { primals, relaxed, duals, converged }
    })
    if (state.converged && (await state.converged.item())) break
    const status = { solution: state.primals, iterationNumber: iteration, dualStepsize: sigma, primalStepsize: tau, relaxation, objective }
    if (callback?.({ ...status, duals: state.duals, relaxed: state.relaxed }) === false) break
  }
  return step(state, ({ primals }) => primals)
}
