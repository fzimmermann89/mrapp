import assert from 'node:assert/strict'
import { test } from 'node:test'
import * as m from '../src/index.ts'
import type { Shape, Tensor } from '../src/index.ts'
import { assertAdjoint, assertClose, loadFixture, useGPU } from './helpers.ts'

const { CartesianSamplingOp, FastFourierOp, FourierOp, FourierGramOp, NonUniformFastFourierOp } = m.operators
const { MultiFrequencyFourierOp, TimeSegmentedFourierOp, ConjugatePhaseFourierOp } = m.operators
const { KTrajectory, SpatialDimension } = m.data

useGPU()

const size = (shape: Shape): number => shape.reduce((a, b) => a * b, 1)

/** The complex values of `pattern` in `fixtures/fourier.py`. */
function pattern(shape: Shape, seed: number): Tensor {
  const values = Float32Array.from({ length: 2 * size(shape) }, (_, j) => (j % 2 ? Math.cos(0.7 * (j >> 1) + seed * seed) : Math.sin(1.1 * (j >> 1) + seed)))
  return m.tensor(values, { shape, dtype: 'complex64' })
}

/** About `n` evenly spaced values, as `pick` in `fixtures/fourier.py`. */
const pick = (x: Tensor, n = 48): Tensor => x.flatten().index([0, null, Math.max(1, Math.floor(x.size / n))])

/** Golden angle radial trajectory (ky, kx) with shape `(other, 1, 1, spokes, samples)`. */
function radial(nOther: number, nSpokes: number, nSamples: number, spacing: number): [Tensor, Tensor] {
  const shape = [nOther, 1, 1, nSpokes, nSamples]
  const component = (f: (angle: number) => number): Tensor =>
    m.tensor(
      Float32Array.from({ length: size(shape) }, (_, i) => {
        const [other, spoke, sample] = [Math.floor(i / nSpokes / nSamples), Math.floor(i / nSamples) % nSpokes, i % nSamples]
        return (sample - nSamples / 2) * spacing * f(2.39996 * (spoke + 3 * other))
      }),
      { shape },
    )
  return [component(Math.sin), component(Math.cos)]
}

const wave = (shape: Shape, amplitude: number, frequency: number, phase: number): Tensor =>
  m.tensor(Float32Array.from({ length: size(shape) }, (_, i) => amplitude * Math.sin(frequency * i + phase)), { shape })

const vector = (values: number[], shape: Shape): Tensor => m.tensor(Float32Array.from(values), { shape })

/** Assert that the picked values of `actual` match `expected` with a relative l2 error below `tolerance`. */
async function assertPicked(actual: Tensor, expected: Tensor, tolerance: number): Promise<void> {
  const picked = pick(actual)
  assert.deepEqual([...picked.shape], [...expected.shape])
  const error = (await picked.sub(expected).norm().item()) / (await expected.norm().item())
  assert.ok(error < tolerance, `relative error ${error} exceeds ${tolerance}`)
}

const zero = (): Tensor => m.zeros([1, 1, 1, 1, 1])

test('non-uniform transforms along one, two and three directions match the Python package', async () => {
  const ref = loadFixture('fourier')
  const [ky, kx] = radial(2, 8, 32, 0.8)
  const nufft2d = await NonUniformFastFourierOp.create(['y', 'x'], [24, 20], [32, 28], { kz: zero(), ky, kx })
  await assertPicked(nufft2d.forward(pattern([2, 2, 1, 24, 20], 0.5)), ref.nufft2d_forward, 2e-5)
  await assertPicked(nufft2d.adjoint(pattern([2, 2, 1, 8, 32], 1.5)), ref.nufft2d_adjoint, 2e-5)
  await assertAdjoint(nufft2d, [2, 2, 1, 24, 20], [2, 2, 1, 8, 32])

  const [kz3, ky3, kx3] = [wave([1, 1, 1, 12, 16], 5, 0.9, 0.1), wave([1, 1, 1, 12, 16], 4, 1.3, 1), wave([1, 1, 1, 12, 16], 6, 0.37, 2)]
  const nufft3d = await NonUniformFastFourierOp.create(['x', 'z', 'y'], [14, 12, 10], new SpatialDimension(12, 10, 14), { kz: kz3, ky: ky3, kx: kx3 })
  await assertPicked(nufft3d.forward(pattern([2, 12, 10, 14], 0.5)), ref.nufft3d_forward, 2e-5)
  await assertPicked(nufft3d.adjoint(pattern([2, 1, 12, 16], 1.5)), ref.nufft3d_adjoint, 2e-5)
  await assertAdjoint(nufft3d, [2, 12, 10, 14], [2, 1, 12, 16])

  const nufft1d = await NonUniformFastFourierOp.create([-1], [16], [18], { kz: zero(), ky: zero(), kx: wave([1, 1, 1, 1, 20], 7, 0.5, 0.3) })
  await assertPicked(nufft1d.forward(pattern([2, 3, 4, 16], 0.5)), ref.nufft1d_forward, 2e-5)
  await assertPicked(nufft1d.adjoint(pattern([2, 3, 4, 20], 1.5)), ref.nufft1d_adjoint, 2e-5)
  await assertAdjoint(nufft1d, [2, 3, 4, 16], [2, 3, 4, 20])

  // other oversampling, no directions, and the adjoint as derivative
  const coarse = await NonUniformFastFourierOp.create(['y', 'x'], [24, 20], [32, 28], { kz: zero(), ky, kx }, 1.25)
  await assertPicked(coarse.forward(pattern([2, 2, 1, 24, 20], 0.5)), ref.nufft2d_forward, 1e-4)
  await assertAdjoint(coarse, [2, 2, 1, 24, 20], [2, 2, 1, 8, 32])
  const identity = await NonUniformFastFourierOp.create([], [], [], { kz: zero(), ky, kx })
  assert.equal(identity.forward(ky), ky)
  const y = pattern([2, 2, 1, 8, 32], 1.5)
  const [gradient] = m.grad((x) => nufft2d.forward(x).sub(y).abs().square().sum(), [pattern([2, 2, 1, 24, 20], 0.5)])
  await assertClose(gradient, nufft2d.adjoint(nufft2d.forward(pattern([2, 2, 1, 24, 20], 0.5)).sub(y)).mul(2), 1e-3, 1e-3)
})

test('Toeplitz Gram operators of the non-uniform transform match the Python package', async () => {
  const ref = loadFixture('fourier')
  const [ky, kx] = radial(2, 8, 32, 0.8)
  const nufft = await NonUniformFastFourierOp.create(['y', 'x'], [24, 20], [32, 28], { kz: zero(), ky, kx })
  const img = pattern([2, 2, 1, 24, 20], 0.5)
  await assertPicked(nufft.gram.forward(img), ref.nufft2d_gram, 1e-4)
  await assertPicked(nufft.H.forward(nufft.forward(img)), ref.nufft2d_gram, 1e-4)
  const weight = pattern([2, 1, 1, 8, 32], 2.5).real().abs()
  await assertPicked(nufft.toeplitz({ weight }).forward(img), ref.nufft2d_weighted_gram, 1e-4)
  const subspace = nufft.toeplitz({ subspace: pattern([2, 2], 3.5) })
  await assertPicked(subspace.forward(img), ref.nufft2d_subspace_gram, 1e-4)
  await assertAdjoint(subspace, [2, 2, 1, 24, 20], [2, 2, 1, 24, 20])
})

test('Cartesian sampling and the Fourier operator of Cartesian trajectories match the Python package', async () => {
  const ref = loadFixture('fourier')
  const ky = vector([-5, -3, -1, 0, 2, 4, -4, -2, -1, 1, 1, 3], [2, 1, 1, 6, 1])
  const traj = new KTrajectory(zero(), ky, m.arange(-4, 4).reshape([1, 1, 1, 1, 8]))
  const encoding = new SpatialDimension(1, 10, 12)
  const sampling = await CartesianSamplingOp.create(encoding, traj)
  await assertClose(pick(sampling.forward(pattern([2, 2, 1, 10, 12], 0.5))), ref.sampling_forward)
  await assertClose(pick(sampling.adjoint(pattern([2, 2, 1, 6, 8], 1.5))), ref.sampling_adjoint)
  await assertClose(sampling.gram.mask!, ref.sampling_mask)
  await assertAdjoint(sampling, [2, 2, 1, 10, 12], [2, 2, 1, 6, 8])

  const fourier = await FourierOp.create(new SpatialDimension(1, 8, 10), encoding, traj)
  assert.deepEqual([fourier.fftDims, fourier.nufftDims], [[-2, -1], []])
  const img = pattern([2, 2, 1, 8, 10], 0.5)
  await assertClose(pick(fourier.forward(img)), ref.cartesian_forward, 1e-3, 1e-4)
  await assertClose(pick(fourier.adjoint(pattern([2, 2, 1, 6, 8], 1.5))), ref.cartesian_adjoint, 1e-3, 1e-4)
  await assertClose(pick(fourier.gram.forward(img)), ref.cartesian_gram, 1e-3, 1e-4)
  await assertAdjoint(fourier, [2, 2, 1, 8, 10], [2, 2, 1, 6, 8])

  // points outside of the encoding matrix are ignored
  const outside = await CartesianSamplingOp.create(encoding, new KTrajectory(zero(), ky, m.arange(-8, 8).reshape([1, 1, 1, 1, 16])))
  await assertClose(pick(outside.forward(pattern([2, 2, 1, 10, 12], 0.5))), ref.outside_forward)
  await assertClose(pick(outside.adjoint(pattern([2, 2, 1, 6, 16], 1.5))), ref.outside_adjoint)
  await assertAdjoint(outside, [2, 2, 1, 10, 12], [2, 2, 1, 6, 16])

  // sorted, fully sampled data needs no indexing
  const full = await CartesianSamplingOp.create(encoding, new KTrajectory(zero(), m.arange(-5, 5).reshape([1, 1, 1, 10, 1]), m.arange(-6, 6).reshape([1, 1, 1, 1, 12])))
  assert.equal(full.needsIndexing, false)
  assert.equal(full.gram.mask, null)
})

test('Fourier operator of a stack of stars combines FFT and NUFFT as the Python package', async () => {
  const ref = loadFixture('fourier')
  const [ky, kx] = radial(1, 6, 16, 1.0)
  const traj = new KTrajectory(vector([-2, -1, 0, 2], [1, 1, 4, 1, 1]), ky, kx)
  const stars = await FourierOp.create(new SpatialDimension(4, 12, 12), new SpatialDimension(6, 16, 16), traj)
  assert.deepEqual([stars.fftDims, stars.nufftDims], [[-3], [-2, -1]])
  const img = pattern([1, 2, 4, 12, 12], 0.5)
  await assertPicked(stars.forward(img), ref.stars_forward, 2e-5)
  await assertPicked(stars.adjoint(pattern([1, 2, 4, 6, 16], 1.5)), ref.stars_adjoint, 2e-5)
  assert.ok(stars.gram instanceof FourierGramOp)
  await assertPicked(stars.gram.forward(img), ref.stars_gram, 1e-4)
  await assertAdjoint(stars, [1, 2, 4, 12, 12], [1, 2, 4, 6, 16])

  // Cartesian directions that are not aligned with the k-space dimensions use the NUFFT
  const rotated = await FourierOp.create(new SpatialDimension(4, 12, 12), new SpatialDimension(6, 16, 16), new KTrajectory(m.arange(16).remainder(5).sub(2).reshape([1, 1, 1, 1, 16]), ky, kx))
  assert.deepEqual([rotated.fftDims, rotated.nufftDims], [[], [-3, -2, -1]])
  const fromKData = await FourierOp.fromKData({ header: { reconMatrix: new SpatialDimension(4, 12, 12), encodingMatrix: new SpatialDimension(6, 16, 16) }, traj })
  await assertPicked(fromKData.forward(img), ref.stars_forward, 2e-5)
})

test('B0-informed Fourier operators match the Python package', async () => {
  const ref = loadFixture('fourier')
  const img = pattern([2, 1, 6, 8], 0.5)
  const b0Map = wave([1, 6, 8], 30, 0.7, 0)
  const readoutTimes = m.linspace(0, 4e-3, 8)
  const fft = new FastFourierOp({ dims: [-2, -1] })
  const operators = {
    mfi: await MultiFrequencyFourierOp.create(fft, b0Map, readoutTimes, { nBins: 4 }),
    tsr: await TimeSegmentedFourierOp.create(fft, b0Map, readoutTimes, { nSegments: 4, nDesignFrequencies: 8 }),
    cp: new ConjugatePhaseFourierOp(fft, b0Map, readoutTimes),
  }
  for (const [name, operator] of Object.entries(operators)) {
    await assertPicked(operator.forward(img), ref[`${name}_forward`], 1e-3)
    await assertPicked(operator.adjoint(img), ref[`${name}_adjoint`], 1e-3)
    await assertAdjoint(operator, [2, 1, 6, 8], [2, 1, 6, 8])
  }
  await assert.rejects(MultiFrequencyFourierOp.create(fft, b0Map, readoutTimes, { nBins: 0 }))
  await assert.rejects(TimeSegmentedFourierOp.create(fft, b0Map, readoutTimes, { nSegments: 0 }))
})
