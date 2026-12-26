import type { ProximableFunctional } from '../../operators/Functional.ts'
import { outputLike, outputs } from '../../operators/Operator.ts'
import type { Output } from '../../operators/Operator.ts'
import { ProximableFunctionalSeparableSum } from '../../operators/ProximableFunctionalSeparableSum.ts'
import { tidy, valueAndGrad } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { dot } from '../../utils/dot.ts'
import type { OptimizerStatus } from './OptimizerStatus.ts'
import { evaluate } from './parameters.ts'
import type { Objective } from './parameters.ts'

/** Status that {@link pgd} passes to its callback. */
export interface PGDStatus extends OptimizerStatus {
  /** Stepsize of the iteration that just finished, after backtracking. */
  stepsize: number
  /** Evaluates the objective `f(x) + g(x)` at the given variables. */
  objective: (...x: Tensor[]) => Tensor
}

/** Options of {@link pgd}. */
export interface PGDOptions {
  /** Stepsize of the gradient step: constant without backtracking, otherwise the initial stepsize. Default 1. */
  stepsize?: number
  /** Number of iterations. Default 128. */
  maxIterations?: number
  /**
   * Factor in `[0, 1]` by which the stepsize is multiplied until the backtracking rule of [BE2009] is fulfilled.
   * Default 1, which disables backtracking.
   */
  backtrackFactor?: number
  /**
   * By default the momentum variable `t` is updated as in [BE2009], `t_{n+1} = (1 + sqrt(1 + 4 t_n^2)) / 2`. If
   * `true`, it is updated as suggested by [CHAM2015], `t_n = (n + a - 1) / a` for `n >= 1` with `a = 3`, which
   * ensures the convergence of the iterates. Default `false`.
   */
  convergentIteratesVariant?: boolean
  /** Called after each iteration. It may be async. If it returns `false`, the algorithm stops at that iteration. */
  callback?: (status: PGDStatus) => boolean | void | Promise<boolean | void>
}

/**
 * Proximal gradient descent with acceleration (FISTA) for solving `min_x f(x) + g(x)`.
 *
 * `f` is convex and differentiable with an `L`-Lipschitz gradient. `g` is convex, possibly non-smooth, with a
 * computable proximal mapping; it is a single functional or, for several variables, a
 * `ProximableFunctionalSeparableSum`. Each iteration computes
 *
 * ```text
 * x_{n+1} = prox_{s g}(y_n - s grad f(y_n))
 * y_{n+1} = x_{n+1} + (t_n - 1) / t_{n+1} (x_{n+1} - x_n)
 * ```
 *
 * with the stepsize `s` and `y_0 = x_0`, `t_0 = 1`.
 *
 * For a fixed stepsize the algorithm converges globally if the stepsize is in `(0, 1 / L)`. Often
 * `f(x) = 1/2 ||A x - y||^2` with a linear operator `A`; the condition is then `(0, 1 / ||A||_2^2)`. With
 * backtracking the stepsize is reduced until `f(x) <= f(y) + <grad f(y), x - y> + ||x - y||^2 / (2 s)`, up to
 * rounding errors, and a non-finite `f(x)` is not accepted.
 *
 * There is no convergence check: `maxIterations` iterations are run unless the callback returns `false`.
 *
 * References:
 * - [BE2009] Beck A, Teboulle M (2009) A Fast Iterative Shrinkage-Thresholding Algorithm for Linear Inverse
 *   Problems. SIAM Journal on Imaging Sciences. https://www.ceremade.dauphine.fr/~carlier/FISTA
 * - [CHAM2015] Chambolle A, Dossal C (2015) On the convergence of the iterates of "FISTA". Journal of Optimization
 *   Theory and Applications. https://inria.hal.science/hal-01060130v3
 *
 * @param f - Convex, differentiable functional.
 * @param g - Convex, possibly non-smooth functional with a computable proximal mapping.
 * @param initialValue - Initial value of the solution: a tensor, or a list with one tensor per variable.
 * @param options - See {@link PGDOptions}.
 * @returns An approximate solution of the minimization problem: a tensor if `initialValue` is a tensor and a list
 *   if it is a list.
 * @throws If `backtrackFactor` is outside of `[0, 1]` or if the stepsize becomes smaller than 1e-30.
 */
export async function pgd<T extends Output>(
  f: Objective,
  g: ProximableFunctional | ProximableFunctionalSeparableSum,
  initialValue: T,
  options: PGDOptions = {},
): Promise<T> {
  const { maxIterations = 128, backtrackFactor = 1, convergentIteratesVariant = false, callback } = options
  let stepsize = options.stepsize ?? 1
  if (!(backtrackFactor >= 0 && backtrackFactor <= 1)) throw new Error('Backtracking factor must be in the range [0, 1].')
  const backtracking = Math.abs(backtrackFactor - 1) > 1e-9
  const gSum = g instanceof ProximableFunctionalSeparableSum ? g : new ProximableFunctionalSeparableSum(g)
  const objective = (...x: Tensor[]): Tensor => evaluate(f, x).add(gSum.forward(...x))

  let state = { x: outputs(initialValue).map((x) => x.detach()), y: outputs(initialValue).map((x) => x.detach()) }
  let tOld = 1
  for (let iteration = 0; iteration < maxIterations; iteration++) {
    const { x: xOld, y } = state
    const [fY, gradient] = tidy(() => valueAndGrad((...p) => evaluate(f, p), y))
    let x: Tensor[] = []
    for (;;) {
      if (!(stepsize > 1e-30)) throw new Error(backtracking ? 'After backtracking, the stepsize became to small.' : 'Stepsize to small.')
      const step = stepsize
      x = tidy(() =>
        gSum.prox(
          y.map((yi, k) => yi.sub(gradient[k].mul(step))),
          step,
        ),
      )
      if (!backtracking) break
      const accepted = tidy(() => {
        const difference = x.map((xi, k) => xi.sub(y[k]))
        const quadraticApproximation = fY.add(dot(difference, difference).real().div(2 * step)).add(dot(gradient, difference).real())
        // allow for rounding errors, but do not accept infinite values
        const fX = evaluate(f, x)
        return fX.isFinite().logicalAnd(fX.le(quadraticApproximation.add(fX.abs().maximum(fY.abs()).mul(10 * 1.2e-7))))
      })
      const stepsizeIsOk = await accepted.item()
      accepted.dispose()
      if (stepsizeIsOk) break
      x.forEach((xi) => xi.dispose())
      stepsize *= backtrackFactor
    }
    let t = (1 + Math.sqrt(1 + 4 * tOld ** 2)) / 2
    if (convergentIteratesVariant) t = (iteration + 4) / 3
    const momentum = (tOld - 1) / t
    state = { x, y: tidy(() => x.map((xi, k) => xi.add(xi.sub(xOld[k]).mul(momentum)))) }
    for (const old of [fY, ...gradient, ...xOld, ...y]) old.dispose()
    tOld = t
    if (callback && (await callback({ solution: x, iterationNumber: iteration, stepsize, objective })) === false) break
  }
  state.y.forEach((y) => y.dispose())
  return outputLike(initialValue, state.x)
}
