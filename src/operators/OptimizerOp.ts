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

/**
 * Function that minimises an objective starting from the initial values and resolves to the minimiser, one tensor per
 * variable.
 */
export type OptimizeFunction = (objective: Objective, initialValues: Tensor[]) => Promise<Tensor[]>

/**
 * LBFGS with a strong Wolfe line search, the default optimizer of `OptimizerOp`: learning rate 1, at most 40
 * iterations, tolerances `1e-6` for the change and for the gradient, and a history of 20.
 */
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
 * Differentiable minimisation: finds `x* = argmin_x f_p(x)`, differentiable with respect to the parameters `p` of the
 * functional `f`.
 *
 * `factory` returns the objective for given parameters: a function or operator of the variables that returns a scalar.
 * `initializer` returns the initial values of the variables for given parameters, and `optimize` performs the
 * minimisation, e.g. `(f, x0) => lbfgs(f, x0, { maxIterations: 10 })`. For example, to solve
 * `||q(x) - y||^2 + alpha ||x - xReg||^2` with the parameters `y`, `alpha` and `xReg`, the factory is
 *
 *     (y, alpha, xReg) => (x) =>
 *       q.forward(x).sub(y).abs().square().sum().add(x.sub(xReg).abs().square().sum().mul(alpha))
 *
 * and the initializer `(y, alpha, xReg) => [xReg]`.
 *
 * An optimizer reads values back to decide when to stop, so `forward` is async and this is not an `Operator`: it cannot
 * be composed and cannot be called inside the function given to `grad`. Use `backward` on a loss computed from the
 * result instead; tensors with `requiresGrad` are tracked. The derivative follows from the implicit function theorem
 * and is that of the exact minimiser. Its backward pass runs 50 iterations of the conjugate gradient with the Hessian
 * of the objective, which has to be positive definite.
 *
 * One of the building blocks of PINQI [ZIMM2024].
 *
 * References:
 * - [ZIMM2024] Zimmermann, Felix F., et al. (2024) PINQI. An End-to-End Physics-Informed Approach to Learned
 *   Quantitative MRI Reconstruction. IEEE TCI. https://doi.org/10.1109/TCI.2024.3388869
 */
export class OptimizerOp {
  /** Returns the objective for the parameters. */
  readonly factory: (...parameters: Tensor[]) => Objective
  /** Returns the initial values of the variables for the parameters. */
  readonly initializer: (...parameters: Tensor[]) => Tensor[]
  /** Performs the minimisation. */
  readonly optimize: OptimizeFunction

  /**
   * @param factory - Function that, given the parameters of the problem, returns the objective: a function or operator
   *   that takes the variables and returns a scalar.
   * @param initializer - Function that, given the parameters of the problem, returns the list of the initial values of
   *   the variables.
   * @param optimize - Function that performs the minimisation of an objective from initial values, by default
   *   `defaultLbfgs`. Bind all further settings of the optimizer in it.
   */
  constructor(factory: (...parameters: Tensor[]) => Objective, initializer: (...parameters: Tensor[]) => Tensor[], optimize: OptimizeFunction = defaultLbfgs) {
    this.factory = factory
    this.initializer = initializer
    this.optimize = optimize
  }

  /**
   * Find the minimiser.
   *
   * @param parameters - Parameters of the problem, passed to `factory` and `initializer`. Those with `requiresGrad`
   *   receive gradients from the result.
   * @returns The minimiser, one tensor per variable.
   */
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
