import assert from 'node:assert/strict'
import { test } from 'node:test'
import * as m from '../src/index.ts'
import { assertClose, loadFixture, useGPU } from './helpers.ts'

const { adam, admmL2, admmLinear, bicg, cg, lbfgs, pdhg, pgd } = m.algorithms
const { L1Norm, L2NormSquared } = m.operators.functionals
const { FastFourierOp, FiniteDifferenceOp, IdentityOp, LinearOperatorMatrix } = m.operators

useGPU()

const ref = (): Record<string, m.Tensor> => loadFixture('proximalOptimizers')
const fft = (): m.operators.FastFourierOp => new FastFourierOp({ dims: [-2, -1] })
const nabla = (): m.operators.FiniteDifferenceOp => new FiniteDifferenceOp([-2, -1], 'forward')

test('pgd matches the Python package', async () => {
  const { kspace, a, b, ...expected } = ref()
  const ones = m.ones([6, 6], 'complex64')
  const f = new L2NormSquared({ target: kspace }).compose(fft())
  const g = new L1Norm().rmul(0.1)
  await assertClose(await pgd(f, g, ones, { stepsize: 0.4, maxIterations: 5 }), expected.pgd_fixed, 1e-3, 1e-4)
  let stepsize = 0
  const options = { stepsize: 1.5, maxIterations: 5, backtrackFactor: 0.5, convergentIteratesVariant: true }
  const backtracked = await pgd(f, g, ones, { ...options, callback: (status) => void (stepsize = status.stepsize) })
  await assertClose(backtracked, expected.pgd_backtrack, 1e-3, 1e-4)
  await assertClose(m.tensor(stepsize), expected.pgd_stepsize)
  // two variables with a separable sum, f given as a function, and an async callback that stops
  const coupled = (x: m.Tensor, y: m.Tensor): m.Tensor => x.sub(a).square().sum().add(x.mul(y).sub(b).square().sum())
  const sum = new L1Norm().rmul(0.1).hstack(new L2NormSquared().rmul(0.5))
  const [x, y] = await pgd(coupled, sum, [a, b], { stepsize: 0.05, maxIterations: 5 })
  await assertClose(x, expected.pgd_two_x, 1e-3, 1e-4)
  await assertClose(y, expected.pgd_two_y, 1e-3, 1e-4)
  let calls = 0
  await pgd(coupled, sum, [a, b], { stepsize: 0.05, callback: async () => ++calls < 3 })
  assert.equal(calls, 3)
  await assert.rejects(pgd(f, g, ones, { backtrackFactor: 2 }))
})

test('pdhg matches the Python package', async () => {
  const { image, ...expected } = ref()
  const f = new L2NormSquared({ target: image }).hstack(new L1Norm().rmul(0.2))
  const operator = new IdentityOp().vstack(nabla())
  const start = [m.zeros([6, 6])]
  const steps = { primalStepsize: 0.3, dualStepsize: 0.3, relaxation: 0.9 }
  let status: m.algorithms.PDHGStatus | undefined
  const [solution] = await pdhg(f, null, operator, start, { ...steps, maxIterations: 6, callback: (s) => void (status = m.keep(s)) })
  await assertClose(solution, expected.pdhg, 1e-3, 1e-4)
  await assertClose(status!.objective(solution), f.forward(...operator.forward(solution)), 1e-4)
  // a warm start continues a previous run
  const [first] = await pdhg(f, null, operator, start, { ...steps, maxIterations: 3, callback: (s) => void (status = m.keep(s)) })
  const warm = { ...steps, maxIterations: 3, initialRelaxed: status!.relaxed, initialDuals: status!.duals }
  await assertClose((await pdhg(f, null, operator, [first], warm))[0], expected.pdhg, 1e-3, 1e-4)
  // step sizes from the operator norm, and stopping by the tolerance
  const [converged] = await pdhg(f, null, operator, start, { maxIterations: 2000, tolerance: 1e-6 })
  await assertClose(converged, expected.pdhg_converged, 1e-2, 1e-3)
  const single = await pdhg(new L1Norm().rmul(0.3), new L2NormSquared({ target: image }).rmul(0.5), fft(), [image.cast('complex64')], {
    maxIterations: 6,
    primalStepsize: 0.5,
  })
  await assertClose(single[0], expected.pdhg_single, 1e-3, 1e-4)
  await assert.rejects(pdhg(f, null, operator, [image, image]))
  await assert.rejects(pdhg(f, new L1Norm(), null, start))
})

test('admmLinear and admmL2 match the Python package', async () => {
  const { image, kspace, ...expected } = ref()
  const linear = await admmLinear(new L2NormSquared({ target: image }).rmul(0.5), new L1Norm().rmul(0.2), nabla(), m.zeros([6, 6]), {
    tau: 1,
    mu: 0.1,
    maxIterations: 8,
  })
  await assertClose(linear, expected.admm_linear, 1e-3, 1e-4)
  await assert.rejects(admmLinear(new L1Norm(), new L1Norm(), null, image, { tau: -1, mu: 1 }))

  const g = new L1Norm().rmul(0.1)
  const ones = m.ones([6, 6], 'complex64')
  let status: m.algorithms.ADMML2Status | undefined
  const solution = await admmL2(g, fft(), kspace, nabla(), ones, { tau: m.tensor(0.5), maxIterations: 4, callback: (s) => void (status = m.keep(s)) })
  await assertClose(solution, expected.admm_l2, 2e-3, 2e-4)
  await assertClose(status!.objective!(solution), status!.dataFidelity().add(g.forward(nabla().forward(solution))), 1e-4)
  await assertClose(status!.primalResidual[0], nabla().forward(solution).sub(status!.z[0]), 1e-3, 1e-4)
  // a function instead of the functional, with the residual criterion
  const update = (values: m.Tensor[], sigma: number | m.Tensor): m.Tensor[] => values.map((v) => g.prox(v, sigma))
  let iterations = 0
  const residual = await admmL2(update, fft(), kspace, nabla(), ones, {
    tau: 0.5,
    maxIterations: 200,
    tolerance: 1e-2,
    stoppingCriterion: 'residual',
    callback: (s) => void (iterations = s.iterationNumber + 1),
  })
  await assertClose(residual, expected.admm_l2_residual, 1e-2, 1e-3)
  assert.ok(iterations < 200 && status!.objective !== undefined)
  await assert.rejects(admmL2(() => [], fft(), kspace, nabla(), ones, { tau: 0.5 }))
})

test('ConjugateGradientOp has the solution and OptimizerOp the solution and gradients of the Python package', async () => {
  const expected = ref()
  const track = (x: m.Tensor): m.Tensor => Object.assign(x.detach(), { requiresGrad: true })
  const sensitivity = new m.operators.SensitivityOp(expected.csm)
  const parameters = [m.tensor(0.5), expected.cg_x0, expected.cg_y]
  const operatorFactory = (alpha: m.Tensor): m.operators.LinearOperator => sensitivity.gram.add(alpha)
  const rhsFactory = (alpha: m.Tensor, x0: m.Tensor, y: m.Tensor): m.Tensor[] => [sensitivity.adjoint(y).add(x0.mul(alpha))]
  const solver = new m.operators.ConjugateGradientOp(operatorFactory, rhsFactory, { tolerance: 1e-7, maxIterations: 30 })
  await assertClose(solver.forward(...parameters)[0], expected.cg_solution, 1e-3, 1e-4)
  await assertClose(solver.solve(parameters.map(track), [expected.cg_solution])[0], expected.cg_solution, 1e-3, 1e-4)
  assert.equal(solver.forward(...parameters.map(track))[0].requiresGrad, false)

  const inputs = [expected.opt_target, m.tensor(0.7), expected.opt_x_reg].map(track)
  const factory =
    (target: m.Tensor, weight: m.Tensor, xReg: m.Tensor) =>
    (x: m.Tensor): m.Tensor => x.add(x.pow(3).mul(0.3)).sub(target).square().sum().add(x.sub(xReg).square().sum().mul(weight))
  const op = new m.operators.OptimizerOp(factory, (_target, _weight, xReg) => [xReg])
  const [minimizer] = await op.forward(...inputs)
  await assertClose(minimizer, expected.opt_solution, 1e-3, 1e-4)
  const [target, weight, xReg] = m.backward([minimizer.mul(expected.opt_w).sum()], inputs, [m.ones([])])
  await assertClose(target!, expected.opt_grad_target, 1e-2, 1e-3)
  await assertClose(weight!, expected.opt_grad_weight, 1e-2, 1e-3)
  await assertClose(xReg!, expected.opt_grad_x_reg, 1e-2, 1e-3)
  // a parameter without gradient is read by the backward pass, so the scope of the caller keeps it with the result
  const scoped: m.Tensor[] = []
  const [again] = await m.tidyAsync((own) => op.forward(inputs[0], own(() => scoped[scoped.push(m.ones([]).mul(0.7)) - 1]), inputs[2]))
  assert.equal(scoped[0].disposed, false)
  const gradients = m.backward([again.mul(expected.opt_w).sum()], [inputs[0], inputs[2]], [m.ones([])])
  await assertClose(gradients[0]!, expected.opt_grad_target, 1e-2, 1e-3)
  await assertClose(gradients[1]!, expected.opt_grad_x_reg, 1e-2, 1e-3)
})

test('denoising algorithms match the Python package', async () => {
  const { noisy, ...expected } = ref()
  const { analysisDenoising, synthesisDenoising, totalVariationDenoising, waveletDenoising } = m.algorithms
  await assertClose(await totalVariationDenoising(noisy, [-2, -1], [0.2, m.tensor(0.4)], { maxIterations: 400 }), expected.tv, 1e-2, 2e-3)
  await assertClose(await analysisDenoising(noisy, nabla(), 0.3, { maxIterations: 400 }), expected.analysis, 1e-2, 2e-3)
  await assertClose(await synthesisDenoising(noisy, fft(), 0.5, { maxIterations: 50 }), expected.synthesis, 1e-2, 2e-3)
  const lowPass = await synthesisDenoising(noisy, fft(), m.tensor(0.5), { tolerance: 1e-6, lowPassOperator: nabla().rmul(0.5) })
  await assertClose(lowPass, expected.synthesis_low_pass, 1e-2, 2e-3)
  await assertClose(waveletDenoising(noisy, [-2, -1], 0.3, { waveletName: 'db2' }), expected.wavelet, 1e-3, 1e-4)
  await assertClose(waveletDenoising(noisy.real(), [-1], m.tensor(0.3), { waveletName: 'haar', level: 2 }), expected.wavelet_level, 1e-3, 1e-4)
  assert.throws(() => waveletDenoising(noisy, [-1, -1], 0.3))
  assert.throws(() => waveletDenoising(noisy, [-1], -1, { waveletName: 'haar' }))
  await assert.rejects(analysisDenoising(noisy, nabla(), m.tensor([0.1, 0.2, 0.3])))
  await assert.rejects(synthesisDenoising(noisy, fft(), -1))
})

test('optimizers, operator norms, convolutions and derivatives free their intermediate tensors', async () => {
  const rng = new m.Generator(0)
  const [image, real, tau] = [rng.randn([16, 16], 'complex64'), rng.randn([16, 16]), m.tensor(0.5)]
  const [l1, l2, identity, fourier, gradient] = [new L1Norm(), new L2NormSquared({ target: real }), new IdentityOp(), fft(), nabla()]
  // a Gram operator with many eigenvalues, with which cg and bicg do not converge in the iterations of the test
  const [sum, stacked, gram] = [l2.hstack(l1), identity.vstack(gradient), fourier.mul(real.abs().add(0.5)).gram.add(0.1)]
  const quadratic = (x: m.Tensor): m.Tensor => x.sub(1).square().sum()
  const [input, grid] = [rng.randn([1, 1, 8, 8]).transpose(), rng.rand([1, 8, 8, 2]).flip(1)]
  const [kernel, consistency] = [rng.randn([3, 3, 1, 2], 'complex64').permute([3, 2, 0, 1]), new m.nn.dataConsistency.ConjugateGradientDC(0.5)]
  const convolved = (k: m.Tensor): m.Tensor => m.convTranspose(m.conv(image.unsqueeze(0), k, { channelDim: 0 }), k, { channelDim: 0 })
  const runs: Record<string, () => unknown> = {
    cg: () => cg(gram, image, { maxIterations: 4, tolerance: 1e-9, initialValue: image, preconditionerInverse: identity }),
    bicg: () => bicg(gram, [image], { maxIterations: 4 }),
    adam: () => adam(quadratic, [real], { maxIterations: 4, callback: () => {} }),
    lbfgs: () => lbfgs(quadratic, [real], { maxIterations: 4 }),
    pgd: () => pgd(l2, l1, real, { maxIterations: 4, backtrackFactor: 0.5 }),
    pdhg: () => pdhg(sum, l1, stacked, [real], { maxIterations: 4, tolerance: 1e-9 }),
    admmLinear: () => admmLinear(l2, l1, gradient, real, { tau: 1, mu: 0.1, maxIterations: 4, tolerance: 1e-9 }),
    admmL2: () => admmL2(l1, fourier, image, gradient, image, { tau, maxIterations: 3, cgMaxIterations: 3, callback: () => {} }),
    operatorNorm: () => stacked.operatorNorm([real]),
    gridSample: () => m.operators.gridSample(input, grid),
    conv: () => m.valueAndGrad((k: m.Tensor) => convolved(k).abs().sum(), [kernel]),
    dataConsistency: () => consistency.forward(image, image, fourier),
    valueAndGrad: () => m.valueAndGrad((x: m.Tensor) => x.exp().cast('int32').cast('float32').mul(x).sum(), [real]),
  }
  const live = async (): Promise<number> => {
    await m.backend.sync()
    const { allocatedBytes, pooledBytes } = m.backend.statistics()
    return allocatedBytes - pooledBytes
  }
  for (const [name, run] of Object.entries(runs)) {
    const sizes: number[] = []
    for (let repeat = 0; repeat < 3; repeat++) {
      for (const result of [await run()].flat(2)) (result as m.Tensor).dispose()
      sizes.push(await live())
    }
    assert.ok(sizes[2] <= sizes[0], `${name} leaks ${sizes[2] - sizes[0]} bytes`)
  }
})
