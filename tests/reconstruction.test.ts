import assert from 'node:assert/strict'
import { fileURLToPath } from 'node:url'
import { test } from 'node:test'
import * as m from '../src/index.ts'
import { assertClose, loadFixture, useGPU } from './helpers.ts'

const { arange, cat, stack, tensor, zeros } = m
const { CsmData, IHeader, KData, KHeader, KNoise, KTrajectory, KTrajectoryCartesian, KTrajectoryIsmrmrd, KTrajectoryRadial2D, SpatialDimension } = m.data
const { FastFourierOp, FiniteDifferenceOp, FourierOp } = m.operators
const { EllipsePhantom, birdcage2d } = m.phantoms
const {
  DirectReconstruction,
  GaussianSplatReconstruction,
  GrappaReconstruction,
  LowRankReconstruction,
  PlugAndPlayReconstruction,
  RegularizedIterativeSENSEReconstruction,
  TotalVariationRegularizedReconstruction,
} = m.algorithms.reconstruction

useGPU()

type KDataType = InstanceType<typeof KData>
let ref: Record<string, m.Tensor>
const matrix = new SpatialDimension(1, 16, 16)
const LINES = [-8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6]
/** Every `step`-th voxel in y and x, as stored in the fixture. */
const sub = (x: m.Tensor, step = 3): m.Tensor => x.index('...', [null, null, step], [null, null, step])
/** Birdcage sensitivities and the coil images of the ellipse phantom, shape (coils, z, y, x). */
const maps = (): m.Tensor => birdcage2d(3, matrix).select(0, 0)
const coilImages = (): m.Tensor => new EllipsePhantom().imageSpace(matrix).select(0, 0).mul(maps())
/** Compare with a tolerance relative to the largest magnitude of the reference. */
const assertImage = async (actual: m.Tensor, expected: m.Tensor, tolerance: number): Promise<void> =>
  assertClose(actual, expected, 0, tolerance * (await expected.abs().max().item()))

/** Cartesian k-space data `(*other, coils, 1, lines, n)` of coil images with the phase encoding lines `lines`. */
function cartesianKData(image: m.Tensor, lines: number[], recon: number): KDataType {
  const n = image.shape.at(-1)!
  const kspace = new FastFourierOp({ dims: [-2, -1] }).forward(image)
  const header = new KHeader({
    reconMatrix: new SpatialDimension(1, recon, recon),
    encodingMatrix: new SpatialDimension(1, n, n),
    reconFov: new SpatialDimension(1, recon / n, recon / n),
    encodingFov: new SpatialDimension(1, 1, 1),
  })
  const data = kspace.indexSelect(
    -2,
    lines.map((line) => line + n / 2),
  )
  const traj = new KTrajectory(zeros([1, 1, 1, 1, 1]), tensor(lines).reshape([1, 1, 1, lines.length, 1]), arange(-n / 2, n / 2).reshape([1, 1, 1, 1, n]))
  return new KData(header, data, traj)
}

/** Radial data of four coils that see different ellipses. */
async function radialKData(nSpokes = 24, nK0 = 32): Promise<KDataType> {
  const k1Idx = arange(nSpokes).reshape([1, 1, 1, nSpokes, 1])
  const nominal = await new KTrajectoryRadial2D().calculate({ nK0, k0Center: nK0 / 2, k1Idx })
  const [ky, kx] = [nominal.ky.div(2), nominal.kx.div(2)]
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
    ]).kspace(ky, kx),
  ).map((k) => k.mul(Math.sqrt(k.size))) // the scaling of the Python version that wrote the references
  const [fov, size] = [new SpatialDimension(0.01, 1.0, 1.0), new SpatialDimension(1, nK0 / 2, nK0 / 2)]
  const header = new KHeader({ reconFov: fov, encodingFov: fov, encodingMatrix: size, reconMatrix: size })
  return new KData(header, cat(coils, 1), new KTrajectory(nominal.kz, ky, kx))
}

test('direct and iterative SENSE reconstructions match the Python package', async () => {
  ref ??= loadFixture('reconstruction')
  const kdata = await radialKData()
  const noise = new KNoise(ref.noise.reshape([1, 4, 1, 1, 24]))
  const direct = await DirectReconstruction.create({ kdata, noise })
  await assertImage(sub((await direct.forward(kdata)).data), ref.direct, 1e-3)
  const coils = await DirectReconstruction.create({ kdata, csm: null })
  assert.equal(coils.csmOp, null)
  await assertImage(sub((await coils.forward(kdata)).data), ref.direct_coils, 1e-3)
  await assertImage(sub((await coils.directReconstruction(kdata, { csm: new CsmData(direct.csmOp!.csm, new IHeader({ resolution: new SpatialDimension(1, 1, 1) })), noise })).data), ref.direct, 1e-3)

  // given maps are prewhitened as the data are
  const given = birdcage2d(4, kdata.header.reconMatrix)
  const white = await RegularizedIterativeSENSEReconstruction.create({ kdata, noise, csm: new m.operators.SensitivityOp(given) })
  await assertClose(white.csmOp!.csm, m.algorithms.prewhitenTensor(given, noise))
  const sense = await RegularizedIterativeSENSEReconstruction.create({ kdata, nIterations: 6 })
  const regularized = await RegularizedIterativeSENSEReconstruction.create({ kdata, noise, nIterations: 6, regularizationWeight: 0.5, regularizationData: 0.2 })
  // two reconstructions that run at the same time do not free each other's tensors
  const images = await Promise.all([sense.forward(kdata), regularized.forward(kdata)])
  await assertImage(sub(images[0].data), ref.sense, 2e-3)
  await assertImage(sub(images[1].data), ref.sense_regularized, 2e-3)
  // without density compensation the iteration starts from zeros
  const operator = await RegularizedIterativeSENSEReconstruction.create({
    fourierOp: await FourierOp.fromKData(kdata),
    csm: direct.csmOp,
    nIterations: 4,
    regularizationWeight: 0.1,
    regularizationOp: new FiniteDifferenceOp([-2, -1]),
  })
  assert.equal(operator.dcfOp, null)
  await assertImage(sub((await operator.forward(kdata)).data), ref.sense_operator, 2e-3)
  // the method of the density compensation can be selected and is kept for a new trajectory
  const pipe = await m.data.DcfData.fromTrajPipe(kdata.traj, kdata.header.encodingMatrix)
  await assertClose(sense.dcfOp!.matrix, pipe.data, 0, 0)
  await assertClose((await (await DirectReconstruction.create({ kdata, csm: null, dcf: 'pipe' })).recalculateFourierOp(kdata)).dcfOp!.matrix, pipe.data, 0, 0)
  assert.equal(direct.dcfMethod, 'voronoi')
  assert.equal((await DirectReconstruction.create({ kdata, csm: null, dcf: null })).dcfOp, null)
  await assert.rejects(DirectReconstruction.create({}), /Either kdata or fourierOp/)
  await assert.rejects(DirectReconstruction.create({ fourierOp: direct.fourierOp }), /kdata needs to be defined/)
})

test('total variation, plug-and-play and low-rank reconstructions match the Python package', async () => {
  ref ??= loadFixture('reconstruction')
  const kdata = cartesianKData(coilImages().unsqueeze(0), LINES, 12)
  const csm = new CsmData(maps().index(null, null, [2, 14], [2, 14]).unsqueeze(0), new IHeader({ resolution: new SpatialDimension(1, 1, 1) }))
  const tv = await TotalVariationRegularizedReconstruction.create({ kdata, maxIterations: 400, regularizationDim: [-2, -1], regularizationWeight: [0.02, 0.05] })
  await assertImage(sub((await tv.forward(kdata)).data), ref.tv, 5e-3)
  await assert.rejects(TotalVariationRegularizedReconstruction.create({ regularizationDim: [-1, -1], regularizationWeight: 1 }), /Repeated values/)
  await assert.rejects(TotalVariationRegularizedReconstruction.create({ regularizationDim: [-1], regularizationWeight: [1, 2] }), /same length/)

  const pnp = await PlugAndPlayReconstruction.create({
    kdata,
    csm,
    noise: new KNoise(ref.noise.index([0, 3]).reshape([1, 3, 1, 1, 24])),
    denoiser: (x) => x.mul(0.8).add(x.flip(-1).mul(0.2)),
    tau: 1.0,
    maxIterations: 10,
    cgMaxIterations: 20,
  })
  await assertImage(sub((await pnp.forward(kdata)).data), ref.pnp, 2e-3)

  const img = coilImages()
  const weights = [
    [new m.Complex(1), new m.Complex(0)],
    [new m.Complex(0.7), new m.Complex(0, 0.3)],
    [new m.Complex(0, 0.4), new m.Complex(0.8)],
  ]
  const series = cartesianKData(stack(weights.map(([a, b]) => img.mul(a).add(img.flip(-1).mul(b)))), LINES, 12)
  const lowRank = await LowRankReconstruction.create({ kdata: series, csm, seriesDim: 0, regularizationWeight: 0.5, maxIterations: 300 })
  await assertImage(sub((await lowRank.forward(series)).data), ref.lowrank, 2e-3)
  const local = await LowRankReconstruction.create({ kdata: series, csm, seriesDim: -5, regularizationWeight: 0.1, patchSize: [5, 5], stride: [3, 3], maxIterations: 300 })
  await assertImage(sub((await local.forward(series)).data), ref.lowrank_local, 2e-3)
  await assert.rejects(LowRankReconstruction.create({ seriesDim: 0, regularizationWeight: 1, stride: [2, 2] }), /stride requires patchSize/)
  await assert.rejects(LowRankReconstruction.create({ seriesDim: 0, regularizationWeight: -1 }), /nonnegative/)
})

test('GRAPPA matches the Python package', async () => {
  ref ??= loadFixture('reconstruction')
  const img = coilImages()
  const lines = [-8, -6, -4, -2, 0, 2, 4, 6]
  const kdata = cartesianKData(img.unsqueeze(0), lines, 16)
  const acs = new FastFourierOp({ dims: [-2, -1] }).forward(img).index('...', [4, 12], null)
  const grappa = await GrappaReconstruction.create(kdata, acs, [1, 3, 5], { csm: null })
  assert.equal(grappa.kernels.shape[0], await ref.grappa_n_patterns.item())
  await assertImage(grappa.interpolate(kdata).index('...', [null, null, 3], [null, null, 3]), ref.grappa_kspace, 1e-3)
  await assertImage(sub((await grappa.forward(kdata)).data), ref.grappa, 1e-3)
  const combined = await GrappaReconstruction.create(kdata, acs, [1, 3, 5], { regularization: 0.1 })
  await assertImage(sub((await combined.forward(kdata)).data), ref.grappa_combined, 1e-3)
  const mask = [0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0]
  await assertImage(GrappaReconstruction.calibrate(acs, { mask, shape: [1, 3, 5] }, { regularization: 1e-3 }), ref.grappa_kernel, 5e-3)
  // without regularization the pseudoinverse is used, and acquired samples are kept
  const exact = GrappaReconstruction.calibrate(acs, { mask, shape: [1, 3, 5] }, { regularization: 0 })
  assert.deepEqual(exact.shape, [3, 3, 1, 3, 5])
  const filled = grappa.interpolate(kdata)
  await assertClose(filled.index('...', [null, null, 2], null), kdata.data, 1e-5, 1e-6)

  await assert.rejects(GrappaReconstruction.create(kdata, acs.index([0, 2]), [1, 3, 5]), /same number of coils/)
  await assert.rejects(GrappaReconstruction.create(await radialKData(), acs, [1, 3, 5]), /requires Cartesian data/)
  assert.throws(() => GrappaReconstruction.calibrate(acs, { mask: [0, 1, 0], shape: [1, 1, 3] }), /exclude the center/)
  await assert.rejects(combined.recalculateCsm(kdata, undefined, new KNoise(ref.noise.reshape([1, 4, 1, 1, 24]))), /Prewhiten acquisition and ACS together/)
})

test('Gaussian splat reconstruction matches the Python package', async () => {
  ref ??= loadFixture('reconstruction')
  const small = new SpatialDimension(1, 8, 8)
  const image = new EllipsePhantom().imageSpace(small).select(0, 0).mul(birdcage2d(2, small).select(0, 0))
  const kspace = new FastFourierOp({ dims: [-2, -1] }).forward(image)
  const fov = new SpatialDimension(1, 1, 1)
  const header = new KHeader({ reconMatrix: small, encodingMatrix: small, reconFov: fov, encodingFov: fov })
  const kdata = new KData(header, kspace.unsqueeze(0), await KTrajectoryCartesian.fullysampled(small))
  const options = { kdata, nGaussians: 64, maxIterations: 40, seed: 0 }
  const iterations: number[] = []
  const splat = await GaussianSplatReconstruction.create({ ...options, csm: null, callback: (status: { iterationNumber: number }) => void iterations.push(status.iterationNumber) })
  await assertImage((await splat.forward(kdata)).data, ref.splat, 5e-3)
  assert.equal(iterations.length, 40)
  const [coefficients, centers, widths] = await splat.fit(kdata)
  assert.deepEqual([coefficients.shape, centers.shape, widths.shape], [[1, 2, 64], [1, 2, 64], [1, 2, 64]])
  const analytic = await GaussianSplatReconstruction.create({ ...options, csm: null, analytic: true })
  await assertImage((await analytic.forward(kdata)).data, ref.splat_analytic, 5e-3)
  const combined = await GaussianSplatReconstruction.create(options)
  await assertImage((await combined.forward(kdata)).data, ref.splat_combined, 5e-3)
  await assert.rejects(GaussianSplatReconstruction.create({ analytic: true, fourierOp: splat.fourierOp }), /Analytic Gaussian encoding/)
  await assert.rejects((await GaussianSplatReconstruction.create({ kdata, nGaussians: 65 })).forward(kdata), /cannot exceed the number of voxels/)
})

test('ISMRMRD files are reconstructed as in the Python package', async () => {
  ref ??= loadFixture('reconstruction')
  const path = (name: string): string => fileURLToPath(new URL(`./fixtures/ismrmrd_${name}.h5`, import.meta.url))
  const files = { cartesian: new KTrajectoryCartesian(), radial: new KTrajectoryIsmrmrd() }
  for (const [name, trajectory] of Object.entries(files)) {
    const start = performance.now()
    const kdata = await KData.fromFile(path(name), trajectory)
    const direct = await (await DirectReconstruction.create({ kdata })).forward(kdata)
    const sense = await (await RegularizedIterativeSENSEReconstruction.create({ kdata, nIterations: 4 })).forward(kdata)
    await sense.data.data()
    console.log(`${name}: read and reconstructed in ${(performance.now() - start).toFixed(0)} ms`)
    await assertImage(sub(direct.data, 2), ref[`file_${name}_direct`], 1e-3)
    await assertImage(sub(sense.data, 2), ref[`file_${name}_sense`], 2e-3)
  }
})
