import type { ProximableFunctional } from '../../operators/Functional.ts'
import { ZeroFunctional } from '../../operators/functionals/ZeroFunctional.ts'
import { IdentityOp, LinearOperator } from '../../operators/LinearOperator.ts'
import { LinearOperatorMatrix } from '../../operators/LinearOperatorMatrix.ts'
import { ProximableFunctionalSeparableSum } from '../../operators/ProximableFunctionalSeparableSum.ts'
import { Generator, Tensor, step, tidy, tidyAsync, zeros } from '../../tensor/index.ts'
import { dot } from '../../utils/dot.ts'
import type { OptimizerCallback, OptimizerStatus } from './OptimizerStatus.ts'

export interface PDHGStatus extends OptimizerStatus {
  /** The objective `f(K x) + g(x)`. */
  objective: (...x: Tensor[]) => Tensor
  dualStepsize: number | Tensor
  primalStepsize: number | Tensor
  relaxation: number
  duals: Tensor[]
  relaxed: Tensor[]
}

export interface PDHGOptions {
  maxIterations?: number
  /** Tolerance of the relative change of the primal solution. With zero all iterations are run. */
  tolerance?: number
  primalStepsize?: number | Tensor
  dualStepsize?: number | Tensor
  /** Relaxation parameter, one is no relaxation. */
  relaxation?: number
  /** Relaxed primal variables of a previous run, for a warm start. */
  initialRelaxed?: Tensor[]
  /** Dual variables of a previous run, for a warm start. */
  initialDuals?: Tensor[]
  callback?: OptimizerCallback<PDHGStatus>
}

type Functional = ProximableFunctionalSeparableSum | ProximableFunctional | null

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
 * Primal-dual hybrid gradient algorithm for `min_x f(K x) + g(x)`.
 *
 * `operator` is the linear operator `K` or a matrix of operators with `m` rows and `n` columns; `null` is the
 * identity. `f` and `g` are proximable functionals or separable sums of `m` and `n` functionals; `null` is the
 * zero functional. `initialValues` and the result hold one tensor per column.
 *
 * If no step is given both are `0.95 / ||K||`; if one is given the other is chosen such that their product is
 * `0.95 / ||K||^2`. The norm is then estimated by power iterations.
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
