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

export interface PGDStatus extends OptimizerStatus {
  stepsize: number
  /** The objective `f(x) + g(x)`. */
  objective: (...x: Tensor[]) => Tensor
}

export interface PGDOptions {
  /** Step of the gradient step; the initial step if backtracking is used. */
  stepsize?: number
  maxIterations?: number
  /** Factor in [0, 1] by which the step is reduced by the backtracking rule of Beck and Teboulle. One disables it. */
  backtrackFactor?: number
  /** Update the momentum as `t_n = (n + 2) / 3` (Chambolle and Dossal), for which the iterates converge. */
  convergentIteratesVariant?: boolean
  /** Called after each iteration. It may be async, and returning `false` stops the iterations. */
  callback?: (status: PGDStatus) => boolean | void | Promise<boolean | void>
}

/**
 * Accelerated proximal gradient descent (FISTA) for `min_x f(x) + g(x)`.
 *
 * `f` is convex and differentiable with an `L`-Lipschitz gradient, `g` is convex with a proximal mapping; for
 * several variables it is a separable sum. Without backtracking the step has to be in `(0, 1 / L)`. The result
 * is a tensor for an initial tensor and has one tensor per variable for a list.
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
