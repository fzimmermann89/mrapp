import { test } from 'node:test'
import * as m from '../src/index.ts'
import { assertClose, c, loadFixture, useGPU } from './helpers.ts'

const { adam, bicg, cgFixed, lbfgs } = m.algorithms

useGPU()

/** Rosenbrock function of a real and a complex parameter. */
const rosenbrock = (x: m.Tensor, z: m.Tensor): m.Tensor => {
  const y = z.real().add(z.imag().square().mul(0.5))
  return x.sub(1).square().add(y.sub(x.square()).square().mul(100))
}

test('adam, lbfgs, bicg and cg match the Python package', async () => {
  const ref = loadFixture('optimizers')
  const start = [m.tensor(-1.2), m.tensor(c(1, 0.5))]
  const pair = ([x, z]: m.Tensor[]): m.Tensor => m.stack([x.cast('complex64'), z])
  await assertClose(pair(await adam(rosenbrock, start, { maxIterations: 20, learningRate: 0.05 })), ref.adam, 1e-3)
  const adamw = await adam(rosenbrock, start, { maxIterations: 20, learningRate: 0.05, weightDecay: 0.1, decoupledWeightDecay: true, amsgrad: true })
  await assertClose(pair(adamw), ref.adamw, 1e-3)
  await assertClose(pair(await lbfgs(rosenbrock, start, { maxIterations: 8 })), ref.lbfgs, 2e-2, 2e-3)
  // every evaluation of the objective by lbfgs has the value it has in torch: line search, limits, fixed step, batch
  const trace = async (f: (...x: m.Tensor[]) => m.Tensor, x0: m.Tensor[], options: Parameters<typeof lbfgs>[2]): Promise<[m.Tensor[], m.Tensor]> => {
    const losses: Promise<number>[] = []
    const result = await lbfgs((...x) => {
      const value = f(...x)
      losses.push(value.item())
      return value
    }, x0, options)
    return [result, m.tensor(await Promise.all(losses))]
  }
  const decay = (amplitude: m.Tensor, rate: m.Tensor): m.Tensor => amplitude.mul(ref.decay_times.mul(rate).neg().exp()).sub(ref.decay_data).square().sum()
  const [, search] = await trace(rosenbrock, start, { maxIterations: 8 })
  await assertClose(search, ref.trace_search, 2e-2, 1e-4)
  const [limited, limitedTrace] = await trace(rosenbrock, start, { maxIterations: 6, maxEvaluations: 7 })
  await assertClose(limitedTrace, ref.trace_limited, 2e-2, 1e-4)
  await assertClose(pair(limited), ref.lbfgs_limited, 2e-2, 2e-3)
  const [fixed, fixedTrace] = await trace(rosenbrock, start, { maxIterations: 6, lineSearch: null, learningRate: 1e-3 })
  await assertClose(fixedTrace, ref.trace_fixed, 1e-3, 1e-5)
  await assertClose(pair(fixed), ref.lbfgs_fixed, 1e-3, 1e-4)
  const [batch, batchTrace] = await trace(decay, [m.ones([16]), m.ones([16])], { maxIterations: 30 })
  await assertClose(batchTrace, ref.trace_batch, 2e-2, 1e-4)
  await assertClose(m.stack(batch), ref.lbfgs_batch, 1e-2, 1e-3)
  const solution = await bicg((x) => ref.matrix.matmul(x.unsqueeze(-1)).squeeze(-1), ref.rhs, { maxIterations: 3, tolerance: 1e-12 })
  await assertClose(solution, ref.bicg, 1e-2, 1e-3)
  // the conjugate gradient is differentiable in its right hand side: the cotangent is a row of the inverse
  const spd = m.tensor([[4, 1], [1, 3]])
  const solve = (rhs: m.Tensor): m.Tensor => cgFixed((x) => spd.matmul(x.unsqueeze(-1)).squeeze(-1), rhs, 4)
  await assertClose(m.vjp(solve, [m.tensor([1, 2])], [m.tensor([1, 0])])[1][0], [3 / 11, -1 / 11], 1e-4)
  // the callback can stop the iterations
  let calls = 0
  await lbfgs(rosenbrock, start, { callback: () => ++calls < 2 })
  await adam(rosenbrock, start, { callback: () => ++calls < 4 })
  await assertClose(m.tensor(calls), 4)
  // lbfgs stops at an accepted point and not at a trial point of the line search, and cg reports the preconditioned
  // residual of the residual it is passed with
  const [stopped] = await lbfgs((x) => x.square().sum(), [m.tensor([0.1])], { learningRate: 10, callback: () => false })
  await assertClose(stopped.abs().lt(0.1), m.tensor([true]))
  const half = (x: m.Tensor): m.Tensor => x.mul(0.5)
  const pairs: m.Tensor[] = []
  const collect = ({ residual, preconditionedResidual }: m.algorithms.CGStatus): void => void pairs.push(m.keep(preconditionedResidual[0].sub(residual[0].mul(0.5)).abs().max()))
  await m.algorithms.cg((x) => spd.matmul(x.unsqueeze(-1)).squeeze(-1), m.tensor([1, 2]), { preconditionerInverse: half, callback: collect, tolerance: 0, maxIterations: 2 })
  await assertClose(m.stack(pairs), [0, 0], 0, 1e-6)
})
