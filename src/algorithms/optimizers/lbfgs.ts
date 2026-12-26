import { item, stack, step, tensor, tidy, tidyAsync, valueAndGrad } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { report } from './OptimizerStatus.ts'
import type { OptimizerCallback, OptimizerStatus } from './OptimizerStatus.ts'
import { evaluate, flattenParameters } from './parameters.ts'
import type { Objective } from './parameters.ts'

export interface LBFGSStatus extends OptimizerStatus {
  /** Value of the objective. */
  residual: Tensor
}

export interface LBFGSOptions {
  learningRate?: number
  maxIterations?: number
  /** Maximum number of evaluations of the objective, by default 100. `null` allows `maxIterations * 5 / 4`. */
  maxEvaluations?: number | null
  /** Stop if the largest absolute gradient entry is below this value. */
  toleranceGrad?: number
  /** Stop if the objective or the parameters change by less than this value. */
  toleranceChange?: number
  /** Number of past updates used for the approximation of the Hessian. */
  historySize?: number
  /** Line search, `null` for a fixed step. */
  lineSearch?: 'strongWolfe' | null
  /** Called once per iteration. The tensors of the status are freed after the call: copy what is to be kept. */
  callback?: OptimizerCallback<LBFGSStatus>
}

/** Minimiser of the cubic through two points with values `f` and slopes `g`, clipped to `bounds`. */
function cubicInterpolate(x1: number, f1: number, g1: number, x2: number, f2: number, g2: number, bounds?: [number, number]): number {
  const [low, high] = bounds ?? [Math.min(x1, x2), Math.max(x1, x2)]
  const d1 = g1 + g2 - (3 * (f1 - f2)) / (x1 - x2)
  const d2Square = d1 ** 2 - g1 * g2
  if (d2Square < 0) return (low + high) / 2
  const d2 = Math.sqrt(d2Square)
  let position = x1 - (x1 - x2) * ((g1 + d2 - d1) / (g1 - g2 + 2 * d2))
  if (x1 <= x2) position = x2 - (x2 - x1) * ((g2 + d2 - d1) / (g2 - g1 + 2 * d2))
  return Math.min(Math.max(position, low), high)
}

/** The objective at a point: its value, its gradient, the slope `grad . d` along the search direction and `max |grad|`. */
interface Evaluation {
  loss: number
  grad: Tensor
  gtd: number
  gradMax: number
}

/** The values of the scalars that `fn` returns, with a single readback. */
async function read(fn: () => Tensor[]): Promise<Float32Array> {
  const scalars = tidy(() => stack(fn().map((scalar) => scalar.cast('float32'))))
  const values = (await scalars.data()) as Float32Array
  scalars.dispose()
  return values
}

/**
 * Line search for a step `t` along the direction with the slope `gtd` and the largest entry `dNorm` that fulfils
 * the strong Wolfe conditions. `objective(t)` evaluates at the step `t`; `start` is the evaluation at `t = 0`.
 */
async function strongWolfe(
  objective: (t: number) => Promise<Evaluation>,
  t: number,
  dNorm: number,
  start: Evaluation,
  maxLineSearch: number,
): Promise<[evaluation: Evaluation, t: number, evaluations: number]> {
  const [c1, c2, toleranceChange] = [1e-4, 0.9, 1e-9]
  const { loss: f, gtd } = start
  // the gradients of all evaluations are freed at the end, except the one returned
  return tidyAsync(async (own) => {
    let current = own(await objective(t))
    let evaluations = 1
    let [tPrev, previous] = [0, start]
    let done = false
    let iteration = 0
    let bracket: number[] = []
    let points: Evaluation[] = []
    // find an interval that contains a point fulfilling the conditions
    while (iteration < maxLineSearch) {
      if (current.loss > f + c1 * t * gtd || (iteration > 1 && current.loss >= previous.loss)) {
        ;[bracket, points] = [[tPrev, t], [previous, current]]
        break
      }
      if (Math.abs(current.gtd) <= -c2 * gtd) {
        ;[bracket, points] = [[t], [current]]
        done = true
        break
      }
      if (current.gtd >= 0) {
        ;[bracket, points] = [[tPrev, t], [previous, current]]
        break
      }
      const next = cubicInterpolate(tPrev, previous.loss, previous.gtd, t, current.loss, current.gtd, [t + 0.01 * (t - tPrev), t * 10])
      ;[tPrev, previous] = [t, current]
      t = next
      current = own(await objective(t))
      evaluations++
      iteration++
    }
    if (iteration === maxLineSearch) [bracket, points] = [[0, t], [start, current]]

    // shrink the interval until a point fulfils the conditions
    let insufficientProgress = false
    let [low, high] = points[0].loss <= points.at(-1)!.loss ? [0, 1] : [1, 0]
    while (!done && iteration < maxLineSearch) {
      if (Math.abs(bracket[1] - bracket[0]) * dNorm < toleranceChange) break
      t = cubicInterpolate(bracket[0], points[0].loss, points[0].gtd, bracket[1], points[1].loss, points[1].gtd)
      const [bracketMin, bracketMax] = [Math.min(...bracket), Math.max(...bracket)]
      const eps = 0.1 * (bracketMax - bracketMin)
      if (Math.min(bracketMax - t, t - bracketMin) < eps) {
        // the interpolation is close to a boundary
        if (insufficientProgress || t >= bracketMax || t <= bracketMin) {
          t = bracketMin + eps
          if (Math.abs(t - bracketMax) < Math.abs(t - bracketMin)) t = bracketMax - eps
          insufficientProgress = false
        } else insufficientProgress = true
      } else insufficientProgress = false
      current = own(await objective(t))
      evaluations++
      iteration++
      if (current.loss > f + c1 * t * gtd || current.loss >= points[low].loss) {
        ;[bracket[high], points[high]] = [t, current]
        ;[low, high] = points[0].loss <= points[1].loss ? [0, 1] : [1, 0]
        continue
      }
      if (Math.abs(current.gtd) <= -c2 * gtd) done = true
      else if (current.gtd * (bracket[high] - bracket[low]) >= 0) [bracket[high], points[high]] = [bracket[low], points[low]]
      ;[bracket[low], points[low]] = [t, current]
    }
    return [points[low], bracket[low], evaluations]
  })
}

/**
 * Minimise the scalar function `f` with the limited memory BFGS method, following `torch.optim.LBFGS`.
 *
 * Complex parameters are treated as pairs of real parameters. The callback is called after each iteration with
 * the accepted point, not for the trial points of the line search; if it returns `false` the algorithm stops there.
 */
export async function lbfgs(f: Objective, initialParameters: Tensor[], options: LBFGSOptions = {}): Promise<Tensor[]> {
  const { learningRate = 1, maxIterations = 100, toleranceGrad = 1e-7, toleranceChange = 1e-9, historySize = 10 } = options
  const { lineSearch = 'strongWolfe', callback } = options
  const maxEvaluations = (options.maxEvaluations === undefined ? 100 : options.maxEvaluations) ?? Math.floor((maxIterations * 5) / 4)
  const { flat, unflatten } = flattenParameters(initialParameters)
  let nIter = 0

  /** Evaluate at `x + t d`. */
  const objective = async (x: Tensor, t = 0, d?: Tensor): Promise<Evaluation> => {
    const [point, value, grad] = tidy(() => {
      const point = d ? x.add(d.mul(t)) : x.detach()
      return [point, ...valueAndGrad((p) => evaluate(f, unflatten(p)), [point])].flat()
    })
    const [loss, gtd, gradMax] = await read(() => [value, grad.vdot(d ?? grad), grad.abs().max()])
    step([point, value], () => undefined)
    if (!Number.isFinite(loss)) {
      grad.dispose()
      throw new Error(`Non-finite objective value encountered in LBFGS: ${loss}.`)
    }
    return { loss, grad, gtd, gradMax }
  }

  // every tensor that is alive between two iterations
  const state = { x: flat, current: undefined as unknown as Evaluation, previousGrad: undefined as Tensor | undefined, d: undefined as Tensor | undefined, hDiag: undefined as Tensor | undefined }
  const history: { y: Tensor; s: Tensor; ro: number }[] = []
  const run = async (): Promise<void> => {
    state.current = await objective(flat)
    let evaluations = 1
    if (state.current.gradMax <= toleranceGrad) return
    const firstStep = Math.min(1, 1 / (await item(() => state.current.grad.abs().sum()))) * learningRate
    let t = learningRate
    let previousGtd = 0
    while (nIter < maxIterations) {
      nIter++
      const { grad, loss } = state.current
      if (nIter === 1) state.d = grad.neg()
      else {
        const y = grad.sub(state.previousGrad!)
        const s = state.d!.mul(t)
        // y . s from the slopes along the direction at both ends of the step, which are already on the host
        const ys = t * (state.current.gtd - previousGtd)
        if (ys > 1e-10) {
          if (history.length === historySize) step(history.shift(), () => undefined)
          history.push({ y, s, ro: 1 / ys })
          state.hDiag = step(state.hDiag, () => y.vdot(y).reciprocal().mul(ys))
        } else step([y, s], () => undefined)
        // two-loop recursion for the product of the inverse Hessian approximation with the gradient
        state.d = step(state.d, () => {
          const alpha: Tensor[] = []
          let q = grad.neg()
          for (const [i, { y, s, ro }] of [...history.entries()].reverse()) {
            alpha[i] = s.vdot(q).mul(ro)
            q = q.sub(y.mul(alpha[i]))
          }
          let r = q.mul(state.hDiag ?? 1)
          for (const [i, { y, s, ro }] of history.entries()) r = r.add(s.mul(alpha[i].sub(y.vdot(r).mul(ro))))
          return r
        })
      }
      if (state.previousGrad !== grad) state.previousGrad?.dispose()
      state.previousGrad = grad
      const d = state.d!
      const [gtd, dNorm] = await read(() => [grad.vdot(d), d.abs().max()])
      previousGtd = gtd
      t = nIter === 1 ? firstStep : learningRate
      if (gtd > -toleranceChange) break

      let lineSearchEvaluations = 0
      if (lineSearch === 'strongWolfe') {
        const along = (step: number): Promise<Evaluation> => objective(state.x, step, d)
        ;[state.current, t, lineSearchEvaluations] = await strongWolfe(along, t, dNorm, { ...state.current, gtd }, maxEvaluations - evaluations)
        state.x = step(state.x, (x) => x.add(d.mul(t)))
      } else {
        state.x = step(state.x, (x) => x.add(d.mul(t)))
        // the value at the last point is only needed for the callback
        if (nIter !== maxIterations || callback) {
          state.current = await objective(state.x, 0, d)
          lineSearchEvaluations = 1
        }
      }
      evaluations += lineSearchEvaluations
      if (callback && report(callback, () => ({ solution: unflatten(state.x), residual: tensor(state.current.loss), iterationNumber: nIter })) === false) break
      if (nIter === maxIterations || evaluations >= maxEvaluations || state.current.gradMax <= toleranceGrad) break
      if (dNorm * t <= toleranceChange) break
      if (Math.abs(state.current.loss - loss) < toleranceChange) break
    }
  }

  try {
    await run()
  } catch (error) {
    step([state, history], () => undefined)
    throw error
  }
  return step([state, history], () => unflatten(state.x).map((p) => p.copy()))
}
