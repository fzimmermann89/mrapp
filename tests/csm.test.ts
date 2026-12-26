import assert from 'node:assert/strict'
import { test } from 'node:test'
import * as m from '../src/index.ts'
import { assertClose, c, loadFixture, useGPU } from './helpers.ts'

const { arange, cat, einsum, stack, tensor, where } = m
const { Ring, prepareAcs, prewhitenKspace, rovir } = m.algorithms
const { espirit, inati, walsh } = m.algorithms.csm
const { CsmData, IData, IHeader, KData, KHeader, KNoise, KTrajectory, KTrajectoryRadial2D, SpatialDimension } = m.data
const { EllipsePhantom, birdcage2d } = m.phantoms

useGPU()

let ref: Record<string, m.Tensor>
const matrix = new SpatialDimension(1, 16, 16)
/** Every `step`-th voxel in y and x, as stored in the fixture. */
const sub = (x: m.Tensor, step = 3): m.Tensor => x.index('...', [null, null, step], [null, null, step])
/** Coil images of the ellipse phantom with birdcage sensitivities, shape (coils, z, y, x). */
const coilImages = (): m.Tensor => new EllipsePhantom().imageSpace(matrix).mul(birdcage2d(3, matrix)).select(0, 0)
/** Maps are defined up to a phase per voxel: compare the projectors on them. */
const assertSameMaps = (actual: m.Tensor, expected: m.Tensor, atol: number): Promise<void> => {
  const projector = (csm: m.Tensor): m.Tensor => einsum('... c z y x, ... d z y x -> ... c d z y x', csm, csm.conj())
  return assertClose(projector(actual), projector(expected), 0, atol)
}

/** Cartesian k-space data of the coil images that are undersampled outside of the lines -4, ..., 4. */
function cartesianKData(): InstanceType<typeof KData> {
  const lines = [-8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6]
  const kspace = new m.operators.FastFourierOp({ dims: [-2, -1] }).forward(coilImages())
  const header = new KHeader({
    reconMatrix: new SpatialDimension(1, 12, 12),
    encodingMatrix: matrix,
    reconFov: new SpatialDimension(1, 0.75, 0.75),
    encodingFov: new SpatialDimension(1, 1, 1),
  })
  const data = kspace.indexSelect(
    -2,
    lines.map((line) => line + 8),
  )
  return new KData(header, data.unsqueeze(0), new KTrajectory(m.zeros([1, 1, 1, 1, 1]), tensor(lines).reshape([1, 1, 1, 12, 1]), arange(-8, 8).reshape([1, 1, 1, 1, 16])))
}

test('walsh, inati and the factories of CsmData match the Python package', async () => {
  ref ??= loadFixture('csm')
  const coilImg = coilImages()
  const echoes = stack([coilImg, coilImg.flip(-1).mul(c(0, 0.6))])
  await assertClose(sub(walsh(coilImg, 5)), ref.walsh, 1e-3, 1e-3)
  const pooled = walsh(echoes, new SpatialDimension(1, 3, 5), { alignPhase: false, extrapolate: true, poolDim: 0 })
  await assertSameMaps(sub(pooled), ref.walsh_pool, 2e-3)
  await assertClose(sub(inati(coilImg, 5)), ref.inati, 1e-3, 1e-3)
  await assertClose(sub(inati(coilImg, 3, { nIterations: 4, extrapolate: true })), ref.inati_extrapolate, 1e-3, 1e-3)
  // coils of opposite phase, whose sum vanishes
  const opposite = walsh(tensor([1, -1]).reshape([2, 1, 1, 1]).expand([2, 1, 8, 8]), 3)
  await assertClose(opposite.index(null, 0, 4, 4).abs().flatten(), [Math.SQRT1_2, Math.SQRT1_2])
  assert.throws(() => inati(coilImg, 4), /odd/)
  assert.throws(() => walsh(echoes, 5, { poolDim: 1 }), /leading dimension/)

  const idata = new IData(echoes, new IHeader({ resolution: new SpatialDimension(1, 1, 1) }))
  const csmWalsh = CsmData.fromIDataWalsh(idata, { downsampledSize: 8 })
  await assertClose(sub(csmWalsh.data), ref.csm_walsh, 1e-3, 1e-3)
  const csmInati = CsmData.fromIDataInati(idata, { smoothingWidth: 3, nIterations: 5, downsampledSize: new SpatialDimension(1, 8, 12) })
  await assertClose(sub(csmInati.data), ref.csm_inati, 1e-3, 1e-3)
  assert.ok(csmInati instanceof CsmData)
  assert.deepEqual(csmInati.asOperator().adjoint(echoes).shape, [2, 1, 1, 16, 16])
})

test('acs, prewhitening and espirit match the Python package', async () => {
  ref ??= loadFixture('csm')
  const kdata = cartesianKData()
  const acs = await kdata.acs()
  assert.deepEqual(acs.shape, [1, 3, 1, 9, 9])
  await assertClose(sub(acs, 2), ref.acs_auto, 1e-3, 1e-4)
  await assertClose(await prepareAcs(kdata, new SpatialDimension(1, 4, 6)), ref.acs_size, 1e-3, 1e-4)
  await assert.rejects(kdata.acs(12), /No adequately covered/)
  await assert.rejects(kdata.acs(17), /no larger than the encoding matrix/)

  const whitened = kdata.prewhiten(ref.noise, 2.0)
  await assertClose(sub(whitened.data), ref.prewhitened, 1e-3, 1e-4)
  const noise = new KNoise(ref.noise.reshape([1, 3, 1, 1, 24]))
  await assertClose(prewhitenKspace(kdata, noise).data.mul(Math.SQRT2), whitened.data, 1e-4, 1e-5)

  const csm = await CsmData.fromKDataEspirit(kdata, { kernelWidth: 4, singularValueThreshold: 0.05 })
  assert.deepEqual(csm.data.shape, [1, 3, 1, 12, 12])
  await assertSameMaps(sub(csm.data), ref.csm_espirit, 1e-3)
  await assert.rejects(CsmData.fromKDataEspirit(kdata, { calibrationSize: 4 }), /at least kernelWidth/)

  // 3D on an image grid whose largest axis is y
  const profile = tensor([
    [c(1), c(0.8, 0.3), c(0.5), c(0, -0.2)],
    [c(0, 0.3), c(1), c(0.7, -0.4), c(0.6)],
  ])
  const small = coilImages().index([0, 2], null, [null, null, 2], [null, null, 2])
  const kspace = new m.operators.FastFourierOp().forward(small.mul(profile.reshape([2, 4, 1, 1])))
  const maps = espirit(kspace.index(null, null, [1, 7], [1, 7]), new SpatialDimension(4, 10, 8), { kernelWidth: 3, cropThreshold: 0.5, nIterations: 12 })
  assert.deepEqual(maps.shape, [2, 4, 10, 8])
  await assertSameMaps(sub(maps, 2), ref.espirit_3d, 1e-3)
  assert.throws(() => espirit(kspace, new SpatialDimension(1, 2, 2)), /at least as large/)
})

test('rovir matches the Python package', async () => {
  ref ??= loadFixture('csm')
  const coilImg = coilImages()
  const roi = arange(16).lt(8).expand([1, 16, 16])
  const compression = await rovir(coilImg, roi, { nCompressedCoils: 2 })
  // the rows are defined up to a phase
  await assertClose(compression.matrix.matmul(ref.rovir.adjoint()).abs(), [[1, 0], [0, 1]], 0, 5e-3)
  assert.deepEqual(compression.forward(coilImg.unsqueeze(0)).shape, [1, 2, 1, 16, 16])
  await assert.rejects(rovir(coilImg, roi.lt(0), { nCompressedCoils: 2 }), /does not contain any voxels/)
  await assert.rejects(rovir(coilImg, roi.ge(0), { nCompressedCoils: 2 }), /background voxels/)
})

/** Multi-coil radial data acquired with the gradient delays `delay`, but with the nominal trajectory. */
async function radialKData(delay: m.Tensor, nSpokes: number, k0Center = 128, reverseOdd = false, nK0 = 256): Promise<InstanceType<typeof KData>> {
  const calculator = new KTrajectoryRadial2D()
  const k1Idx = arange(nSpokes).reshape([1, 1, 1, nSpokes, 1])
  const nominal = await calculator.calculate({ nK0, k0Center, k1Idx })
  let [ky, kx] = [nominal.ky.div(2), nominal.kx.div(2)]
  const odd = k1Idx.remainder(2).eq(1)
  if (reverseOdd) [ky, kx] = [where(odd, ky.flip(-1), ky), where(odd, kx.flip(-1), kx)]
  const angle = k1Idx.mul(calculator.angle).add(odd.cast('float32').mul(reverseOdd ? Math.PI : 0))
  const [shiftY, shiftX] = einsum('shift yx, yx ... -> shift ...', delay, stack([angle.sin(), angle.cos()])).unbind(0)
  const centers = [
    [0.2, 0.2],
    [-0.2, 0.2],
    [0.2, -0.2],
    [-0.2, -0.2],
  ]
  const coils = centers.map(([centerX, centerY]) =>
    new EllipsePhantom([
      { centerX, centerY, radiusX: 0.15, radiusY: 0.1, intensity: 1.0 },
      { centerX: 0.0, centerY: 0.0, radiusX: 0.3, radiusY: 0.35, intensity: 0.3 },
    ]).kspace(ky.add(shiftY), kx.add(shiftX)),
  ).map((k) => k.mul(Math.sqrt(k.size))) // the scaling of the Python version that wrote the references
  const [fov, size] = [new SpatialDimension(0.01, 1.0, 1.0), new SpatialDimension(1, nK0 / 2, nK0 / 2)]
  const header = new KHeader({ reconFov: fov, encodingFov: fov, encodingMatrix: size, reconMatrix: size })
  return new KData(header, cat(coils, 1), new KTrajectory(nominal.kz, ky, kx))
}

test('Ring finds gradient delays as the Python package', async () => {
  ref ??= loadFixture('csm')
  const delay = tensor([
    [0.3, 0.05],
    [0.05, -0.2],
  ])
  const kdata = await radialKData(delay, 16)
  const ring = await Ring.create(kdata)
  await assertClose(ring.delay, ref.ring, 0, 2e-3)
  await assertClose(ring.delay, delay, 0, 0.02)
  const corrected = ring.correct(kdata)
  assert.ok(corrected instanceof KData)
  const ky = corrected.traj.ky.index('...', [null, null, 64])
  await assertClose(ky, ref.ring_corrected_ky, 1e-3, 1e-2)
  await assertClose(ring.correct(kdata.traj).ky, corrected.traj.ky)
  await assertClose((await Ring.create(corrected)).delay, m.zeros([2, 2]), 0, 0.02)

  const reversed = await Ring.create(await radialKData(delay, 6, 100.3, true), { nIntersections: 3 })
  await assertClose(reversed.delay, ref.ring_reversed, 0, 2e-3)
  await assert.rejects(Ring.create(await radialKData(delay, 2)), /three different directions/)
  await assert.rejects(Ring.create(kdata, { searchRadius: 200 }), /not covered/)
})

test('non-Cartesian data are gridded for the ACS and reconstructed for walsh and inati as in Python', async () => {
  ref ??= loadFixture('csm')
  const kdata = await radialKData(m.zeros([2, 2]), 24, 16, false, 32)
  await assertClose(sub(await kdata.acs(), 2), ref.acs_radial, 1e-3, 1e-3)
  await assertClose(sub(await kdata.acs(6), 2), ref.acs_radial_size, 1e-3, 1e-3)
  const noise = new KNoise(cat([ref.noise, ref.noise.index([0, 1]).flip(-1).mul(c(0, 1))]).reshape([1, 4, 1, 1, 24]))
  const csmWalsh = await CsmData.fromKDataWalsh(kdata, { noise, smoothingWidth: 3 })
  await assertClose(sub(csmWalsh.data, 4), ref.csm_kdata_walsh, 2e-3, 2e-3)
  const csmInati = await CsmData.fromKDataInati(kdata, { smoothingWidth: 3, nIterations: 3 })
  await assertClose(sub(csmInati.data, 4), ref.csm_kdata_inati, 2e-3, 2e-3)
})
