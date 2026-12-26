import { cgFixed } from '../algorithms/optimizers/cg.ts'
import { lbfgs } from '../algorithms/optimizers/lbfgs.ts'
import { evaluate, flattenParameters } from '../algorithms/optimizers/parameters.ts'
import type { Objective } from '../algorithms/optimizers/parameters.ts'
import { grad, noGrad, record, vjp } from '../tensor/index.ts'
import type { Tensor } from '../tensor/index.ts'

/** The parameters with those that are differentiated replaced by `tracked`, in order. */
function withTracked(parameters: Tensor[], tracked: Tensor[]): Tensor[] {
  let next = 0
  return parameters.map((p) => (p.requiresGrad ? tracked[next++] : p))
}

/** Minimises an objective starting from the initial values. */
export type OptimizeFunction = (objective: Objective, initialValues: Tensor[]) => Promise<Tensor[]>

/** LBFGS with a strong Wolfe line search, the default optimizer of `OptimizerOp`. */
export const defaultLbfgs: OptimizeFunction = (objective, initialValues) =>
  lbfgs(objective, initialValues, {
    learningRate: 1,
    maxIterations: 40,
    toleranceChange: 1e-6,
    toleranceGrad: 1e-6,
    historySize: 20,
    lineSearch: 'strongWolfe',
  })

/**
 * Differentiable minimisation: finds `x* = argmin_x f_p(x)`, differentiable with respect to the parameters `p`.
 *
 * `factory` returns the objective for given parameters: a function or operator of the variables that returns a
 * scalar. `initializer` returns the initial values of the variables for given parameters, and `optimize` performs
 * the minimisation, e.g. `(f, x0) => lbfgs(f, x0, { maxIterations: 10 })`.
 *
 * An optimizer reads values back to decide when to stop, so `forward` is async and this is not an `Operator`: it
 * cannot be composed and cannot be called inside the function given to `grad`. Use `backward` on a loss computed
 * from the result instead; tensors with `requiresGrad` are tracked. The derivative follows from the implicit
 * function theorem and is that of the exact minimiser. Its backward pass runs 50 iterations of the conjugate
 * gradient with the Hessian of the objective.
 */
export class OptimizerOp {
  readonly factory: (...parameters: Tensor[]) => Objective
  readonly initializer: (...parameters: Tensor[]) => Tensor[]
  readonly optimize: OptimizeFunction

  constructor(factory: (...parameters: Tensor[]) => Objective, initializer: (...parameters: Tensor[]) => Tensor[], optimize: OptimizeFunction = defaultLbfgs) {
    this.factory = factory
    this.initializer = initializer
    this.optimize = optimize
  }

  /** The minimiser for the given parameters, one tensor per variable. */
  async forward(...parameters: Tensor[]): Promise<Tensor[]> {
    const { factory } = this
    const detached = parameters.map((p) => p.detach())
    const solution = await this.optimize(
      factory(...detached),
      this.initializer(...detached).map((x) => x.detach()),
    )
    const tracked = parameters.filter((p) => p.requiresGrad)
    if (!tracked.length) return solution
    const { flat, unflatten } = flattenParameters(solution)
    const implicit = (gradOutput: Tensor): Tensor[] => {
      const fixed = unflatten(flat.detach())
      const gradient =
        (objective: Objective) =>
        (...x: Tensor[]): Tensor[] =>
          grad((...variables) => evaluate(objective, variables), x, true)
      const hessianInverseGrad = noGrad(() => {
        const objective = factory(...parameters.map((p) => p.detach()))
        const hessianVectorProduct = (...v: Tensor[]): Tensor[] => vjp(gradient(objective), fixed, v)[1]
        return cgFixed(hessianVectorProduct, unflatten(gradOutput), 50, { tolerance: 1e-6 })
      })
      // minus the mixed second derivative applied to the inverse Hessian times the gradient
      const mixed = vjp((...p) => gradient(factory(...withTracked(parameters, p)))(...fixed), tracked, hessianInverseGrad)[1]
      return mixed.map((g) => g.neg())
    }
    // the backward pass reads all parameters, also those without gradient
    record(flat, tracked, implicit, [flat, ...parameters])
    return unflatten(flat)
  }
}
