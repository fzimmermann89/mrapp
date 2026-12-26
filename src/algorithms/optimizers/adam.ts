import { step, valueAndGrad, zeros } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { report } from './OptimizerStatus.ts'
import type { OptimizerCallback } from './OptimizerStatus.ts'
import { evaluate, flattenParameters } from './parameters.ts'
import type { Objective } from './parameters.ts'

export interface AdamOptions {
  maxIterations?: number
  learningRate?: number
  /** Stop if the objective decreases by less than this in an iteration. Zero disables the check. */
  toleranceChange?: number
  /** Decay rates of the running averages of the gradient and of its square. */
  betas?: [number, number]
  eps?: number
  weightDecay?: number
  /** Use the maximum of all past second moment estimates (AMSGrad). */
  amsgrad?: boolean
  /** Apply the weight decay to the parameters instead of the gradient (AdamW). */
  decoupledWeightDecay?: boolean
  callback?: OptimizerCallback
}

/**
 * Minimise the scalar function `f` with Adam, or AdamW for `decoupledWeightDecay`.
 *
 * Complex parameters are treated as pairs of real parameters, as in PyTorch.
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
