import assert from 'node:assert/strict'
import { test } from 'node:test'
import * as m from '../src/index.ts'
import type { Tensor } from '../src/index.ts'
import { assertClose, loadFixture, useGPU } from './helpers.ts'

const { functionals: F, ProximableFunctionalSeparableSum, ScaledProximableFunctional } = m.operators

useGPU()

/** Compare value, prox and prox of the conjugate with the fixture and check the Moreau identity. */
async function check(f: m.operators.ProximableFunctional, x: Tensor, sigma: number | Tensor, ref: Record<string, Tensor>, key: string) {
  await assertClose(f.forward(x), ref[`${key}_value`], 1e-4, 1e-4)
  const prox = f.prox(x, sigma)
  await assertClose(prox, ref[`${key}_prox`], 1e-4, 1e-4)
  await assertClose(f.proxConvexConj(x, sigma), ref[`${key}_pcc`], 1e-4, 1e-4)
  const inverse = sigma instanceof m.Tensor ? sigma.reciprocal() : 1 / sigma
  const moreau = prox.add(f.proxConvexConj(x.div(sigma), inverse).mul(sigma))
  await assertClose(moreau, x.cast(moreau.dtype).expand(moreau.shape), 1e-3, 1e-3)
}

test('elementary functionals, prox and prox of the conjugate match the Python package', async () => {
  const ref = loadFixture('functionals')
  const configs = {
    default: { x: ref.real, options: {}, sigma: 0.7 },
    batched: { x: ref.cplx, options: { target: ref.target_cplx, weight: ref.weight, dims: [0, -1], divideByN: true, keepdim: true }, sigma: 0.7 },
    mean: { x: ref.cplx, options: { target: ref.target_real, weight: m.complex(0.5, -2), divideByN: true }, sigma: 0.3 },
    tensor_sigma: { x: ref.real, options: { target: ref.target_cplx, dims: -1 }, sigma: ref.sigma },
  }
  for (const cls of [F.L1Norm, F.L1NormViewAsReal, F.L2NormSquared, F.MSE, F.ZeroFunctional]) {
    for (const [name, { x, options, sigma }] of Object.entries(configs)) await check(new cls(options), x, sigma, ref, `${cls.name}_${name}`)
  }
  const l21 = {
    default: { x: ref.real, options: { groupDims: -1 }, sigma: 0.7 },
    batched: { x: ref.cplx, options: { ...configs.batched.options, weight: ref.group_weight, dims: 0, groupDims: -1 }, sigma: ref.sigma },
    groups: { x: ref.cplx, options: { target: 0.1, weight: -2, dims: [], groupDims: [0, 2] }, sigma: 0.3 },
  }
  for (const [name, { x, options, sigma }] of Object.entries(l21)) await check(new F.L21Norm(options), x, sigma, ref, `L21Norm_${name}`)

  const gradient = (f: m.operators.Operator<[Tensor]>, x: Tensor): Tensor => m.grad((t) => f.forward(t).sum(), [x])[0]
  await assertClose(gradient(new F.L2NormSquared(configs.batched.options), ref.cplx), ref.L2NormSquared_grad, 1e-4, 1e-4)
  await assertClose(gradient(new F.L1Norm(configs.batched.options), ref.cplx), ref.L1Norm_grad, 1e-4, 1e-4)
  await assertClose(gradient(new F.L21Norm(l21.batched.options), ref.cplx), ref.L21Norm_grad, 1e-4, 1e-4)
  // zero groups have a zero gradient and are fixed points
  const zero = m.zeros([2, 3])
  await assertClose(gradient(new F.L21Norm({ groupDims: -1 }), zero), zero)
  await assertClose(new F.L21Norm({ groupDims: -1 }).prox(zero), zero)

  assert.throws(() => new F.L1Norm().prox(ref.real, -1), /sigma/)
  assert.throws(() => new F.L1Norm().proxConvexConj(ref.real, ref.cplx), /sigma/)
  assert.throws(() => new F.L21Norm({ groupDims: [] }), /nonempty/)
  assert.throws(() => new F.L21Norm({ groupDims: -1, dims: 2 }).forward(ref.real), /disjoint/)
  assert.throws(() => new F.L21Norm({ groupDims: -1, weight: ref.real }).forward(ref.real), /singleton/)
  assert.throws(() => new F.L21Norm({ groupDims: -1, target: ref.real.index('new') }).prox(ref.real), /expand/)
})

test('scaled functional and separable sum', async () => {
  const ref = loadFixture('functionals')
  const scaled = new F.L1Norm({ target: ref.target_real }).rmul(2.5)
  assert.ok(scaled instanceof ScaledProximableFunctional)
  await check(scaled, ref.real, 0.4, ref, 'scaled')
  await assertClose(new F.L1Norm({ target: ref.target_real }).rmul(m.tensor(2.5)).proxConvexConj(ref.real, 0.4), ref.scaled_pcc, 1e-4, 1e-4)
  assert.throws(() => new F.L1Norm().rmul(-1).prox(ref.real), /non-negative/)
  assert.throws(() => new F.L1Norm().rmul(m.complex(0, 1)))

  const sum = new F.L1Norm().hstack(new F.L2NormSquared({ target: ref.target_cplx }).rmul(0.5).hstack(new F.ZeroFunctional()))
  assert.ok(sum instanceof ProximableFunctionalSeparableSum)
  assert.equal(sum.length, 3)
  assert.equal(sum.hstack(sum).hstack(new F.MSE()).length, 7)
  assert.ok([...sum][2] instanceof F.ZeroFunctional)
  const x = [ref.real, ref.cplx, ref.real]
  await assertClose(sum.forward(...x), ref.sum_value, 1e-4, 1e-4)
  const [prox, pcc] = [sum.prox(x, 0.4), sum.proxConvexConj(x, 0.4)]
  for (let i = 0; i < 3; i++) {
    await assertClose(prox[i], ref[`sum_prox_${i}`], 1e-4, 1e-4)
    await assertClose(pcc[i], ref[`sum_pcc_${i}`], 1e-4, 1e-4)
  }
  assert.throws(() => sum.forward(ref.real), /number of inputs/)
})

test('nuclear norm', async () => {
  const ref = loadFixture('functionals')
  const batched = { target: ref.matrix_target, weight: ref.matrix_weight, divideByN: true, keepdim: true }
  await check(new F.NuclearNorm(), ref.matrices.real(), 0.7, ref, 'NuclearNorm_default')
  await check(new F.NuclearNorm(batched), ref.matrices, ref.matrix_sigma, ref, 'NuclearNorm_batched')
  await check(new F.NuclearNorm({ target: ref.matrix_target, dims: [] }), ref.matrices, 0.3, ref, 'NuclearNorm_each')
  const nuclear = new F.NuclearNorm(batched)
  await assertClose(m.grad((x) => nuclear.forward(x).sum(), [ref.matrices])[0], ref.NuclearNorm_grad, 1e-3, 1e-3)
  const proxGradient = m.grad((x) => nuclear.prox(x, ref.matrix_sigma).abs().square().sum(), [ref.matrices])[0]
  await assertClose(proxGradient, ref.NuclearNorm_prox_grad, 1e-2, 1e-3)
  const pccGradient = m.grad((x) => nuclear.proxConvexConj(x, ref.matrix_sigma).abs().square().sum(), [ref.matrices])[0]
  await assertClose(pccGradient, ref.NuclearNorm_pcc_grad, 1e-2, 1e-3)
  assert.throws(() => new F.NuclearNorm({ dims: -1 }).forward(ref.matrices), /exclude/)
  assert.throws(() => new F.NuclearNorm({ weight: ref.matrices }).forward(ref.matrices))
  assert.throws(() => new F.NuclearNorm().prox(ref.matrices, ref.matrices.real()))
})

test('Rician likelihood, SSIM and NCC with gradients', async () => {
  const ref = loadFixture('functionals')
  const gradient = (f: m.operators.Operator<[Tensor]>, x: Tensor): Tensor => m.grad((t) => f.forward(t).sum(), [x])[0]
  const rician = new F.RicianNegLogLikelihood(ref.observed, ref.noise_std, { weight: ref.rician_weight, dims: [0, -1], divideByN: true, keepdim: true })
  await assertClose(rician.forward(ref.amplitude), ref.rician_value, 1e-3, 1e-3)
  await assertClose(gradient(rician, ref.amplitude), ref.rician_grad, 2e-3, 2e-3)
  await assertClose(new F.RicianNegLogLikelihood(2, 0.5).forward(ref.amplitude), ref.rician_scalar, 1e-3, 1e-3)
  assert.throws(() => new F.RicianNegLogLikelihood(1, 0), /noiseStd/)
  assert.throws(() => new F.RicianNegLogLikelihood(-1, 1), /target/)
  assert.throws(() => new F.RicianNegLogLikelihood(1, 1).forward(ref.cplx), /float32/)

  const { image, noisy, mask } = ref
  for (const reduction of ['full', 'volume', 'none'] as const) {
    const cases = {
      ssim: new F.SSIM(image, { windowSize: 3, reduction }),
      ssim_mask: new F.SSIM(image, { weight: mask, windowSize: 3, reduction }),
      ncc: new F.NCC(image, { reduction }),
      ncc_mask: new F.NCC(image, { weight: mask, reduction }),
      ncc_window: new F.NCC(image, { windowSize: 3, reduction }),
      ncc_window_mask: new F.NCC(image, { weight: mask, windowSize: 3, reduction }),
    }
    for (const [name, f] of Object.entries(cases)) await assertClose(f.forward(noisy), ref[`${name}_${reduction}`], 2e-3, 2e-3)
  }
  await assertClose(new F.SSIM(image, { dataRange: 2, windowSize: 5, k1: 0.02, k2: 0.05 }).forward(noisy), ref.ssim_range, 1e-3, 1e-3)
  await assertClose(new F.SSIM(ref.image_cplx, { weight: mask, windowSize: 3 }).forward(ref.noisy_cplx), ref.ssim_cplx, 1e-3, 1e-3)
  await assertClose(new F.NCC(ref.image_cplx, { weight: mask, windowSize: 3 }).forward(ref.noisy_cplx), ref.ncc_cplx, 1e-3, 1e-3)
  await assertClose(gradient(new F.SSIM(image, { weight: mask, windowSize: 3 }), noisy), ref.ssim_grad, 1e-2, 1e-4)
  await assertClose(gradient(new F.NCC(image, { weight: mask, windowSize: 3 }), noisy), ref.ncc_grad, 1e-2, 1e-4)
  await assertClose(gradient(new F.NCC(image), noisy), ref.ncc_global_grad, 1e-2, 1e-4)
  await assertClose(new F.NCC(image).forward(image), 1, 1e-4)
  await assertClose(new F.SSIM(image, { windowSize: 5 }).forward(image), 1, 1e-4)
})
