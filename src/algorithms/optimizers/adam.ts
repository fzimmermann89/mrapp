import { step, valueAndGrad, zeros } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { report } from './OptimizerStatus.ts'
import type { OptimizerCallback } from './OptimizerStatus.ts'
import { evaluate, flattenParameters } from './parameters.ts'
import type { Objective } from './parameters.ts'

/** Options of {@link adam}. */
export interface AdamOptions {
  /** Maximum number of iterations. Default 100. */
  maxIterations?: number
  /** Learning rate `eta`. Default 1e-3. */
  learningRate?: number
  /**
   * Stop if the objective changes by less than this between two iterations. Default 0, which disables the check
   * and avoids reading the objective back in each iteration.
   */
  toleranceChange?: number
  /** Decay rates `[beta1, beta2]` of the running averages of the gradient and of its square. Default `[0.9, 0.999]`. */
  betas?: [number, number]
  /** Term added to the denominator for numerical stability. Default 1e-8. */
  eps?: number
  /** Weight decay; an L2 penalty on the parameters unless `decoupledWeightDecay` is set. Default 0. */
  weightDecay?: number
  /** Use the maximum of all past second moment estimates, the AMSGrad variant [REDDI2019]. Default `false`. */
  amsgrad?: boolean
  /** Apply the weight decay to the parameters instead of adding it to the gradient, i.e. AdamW [LOS2019]. Default `false`. */
  decoupledWeightDecay?: boolean
  /** Called after each iteration. If it returns `false`, the algorithm stops at that iteration. */
  callback?: OptimizerCallback
}

/**
 * Adam for non-linear minimization problems.
 *
 * Adam [KING2015] (Adaptive Moment Estimation) is a first-order method for `min_theta f(theta)` that adapts the
 * step of each parameter using estimates of the first and second moments of the gradient `g_t`:
 *
 * ```text
 * m_t = beta1 m_{t-1} + (1 - beta1) g_t
 * v_t = beta2 v_{t-1} + (1 - beta2) g_t^2
 * mHat_t = m_t / (1 - beta1^t),  vHat_t = v_t / (1 - beta2^t)
 * theta_{t+1} = theta_t - eta mHat_t / (sqrt(vHat_t) + eps)
 * ```
 *
 * With `weightDecay`, `weightDecay * theta_t` is added to the gradient, or, for `decoupledWeightDecay` (AdamW
 * [LOS2019]), the parameters are first multiplied by `1 - eta * weightDecay`. With `amsgrad`, `v_t` is replaced by
 * the maximum of all `v` so far [REDDI2019]. The update follows `torch.optim.Adam` and `torch.optim.AdamW`.
 *
 * Complex parameters are treated as pairs of real parameters, as in PyTorch. The algorithm runs `maxIterations`
 * iterations unless the objective changes by less than `toleranceChange` or the callback returns `false`.
 *
 * References:
 * - [KING2015] Kingma DP, Ba J (2015) Adam: A Method for Stochastic Optimization. ICLR.
 *   https://doi.org/10.48550/arXiv.1412.6980
 * - [LOS2019] Loshchilov I, Hutter F (2019) Decoupled Weight Decay Regularization. ICLR.
 *   https://doi.org/10.48550/arXiv.1711.05101
 * - [REDDI2019] Reddi SJ, Kale S, Kumar S (2019) On the Convergence of Adam and Beyond. ICLR.
 *   https://doi.org/10.48550/arXiv.1904.09237
 *
 * @param f - Scalar-valued function to be minimized.
 * @param initialParameters - Parameters to start from. They are not changed; the optimization works on a copy.
 * @param options - See {@link AdamOptions}.
 * @returns The optimized parameters, with the shapes of `initialParameters`. Real parameters are float32.
 */
export async function adam(f: Objective, initialParameters: Tensor[], options: AdamOptions = {}): Promise<Tensor[]> {
  const { maxIterations = 100, learningRate = 1e-3, toleranceChange = 0, betas = [0.9, 0.999], eps = 1e-8 } = options
  const { weightDecay = 0, amsgrad = false, decoupledWeightDecay = false, callback } = options
  const { flat, unflatten } = flattenParameters(initialParameters)
  const [beta1, beta2] = betas
  let state = { x: flat, m: zeros(flat.shape), v: zeros(flat.shape), vMax: zeros(flat.shape), objective: zeros([]) }
  let oldObjective = Infinity
  for (let iteration = 0; iteration < maxIterations; iteration++) {
    state = step(state, ({ x, m, v, vMax }) => {
      let [objective, [grad]] = valueAndGrad((p) => evaluate(f, unflatten(p)), [x])
      if (weightDecay !== 0 && decoupledWeightDecay) x = x.mul(1 - learningRate * weightDecay)
      if (weightDecay !== 0 && !decoupledWeightDecay) grad = grad.add(x.mul(weightDecay))
      m = m.mul(beta1).add(grad.mul(1 - beta1))
      v = v.mul(beta2).add(grad.square().mul(1 - beta2))
      if (amsgrad) vMax = vMax.maximum(v)
      const denominator = (amsgrad ? vMax : v)
        .sqrt()
        .div(Math.sqrt(1 - beta2 ** (iteration + 1)))
        .add(eps)
      x = x.sub(m.div(denominator).mul(learningRate / (1 - beta1 ** (iteration + 1))))
      return { x, m, v, vMax, objective }
    })
    if (toleranceChange > 0) {
      const objective = await state.objective.item()
      if (Math.abs(oldObjective - objective) < toleranceChange) break
      oldObjective = objective
    }
    if (callback && report(callback, () => ({ solution: unflatten(state.x), iterationNumber: iteration })) === false) break
  }
  return step(state, ({ x }) => unflatten(x).map((p) => p.copy()))
}
