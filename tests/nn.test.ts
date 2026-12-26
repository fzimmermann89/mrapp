import assert from 'node:assert/strict'
import { fileURLToPath } from 'node:url'
import { test } from 'node:test'
import * as m from '../src/index.ts'
import { assertClose, loadFixture, useGPU } from './helpers.ts'

const { ComplexAsChannel, OnnxModel } = m.nn
const { ModlReconstruction, PlugAndPlayReconstruction } = m.algorithms.reconstruction

useGPU()

const path = (name: string): string => fileURLToPath(new URL(`./fixtures/${name}`, import.meta.url))
/** Compare with a tolerance relative to the largest magnitude of the reference. */
const assertRelative = async (actual: m.Tensor, expected: m.Tensor, tolerance: number): Promise<void> =>
  assertClose(actual, expected, 0, tolerance * (await expected.abs().max().item()))

test('ONNX models give the output of PyTorch', async () => {
  const ref = loadFixture('nn')
  // networks of mr2.nn, the usual layers of convolutional networks, and the export of older versions of PyTorch
  for (const name of ['cnn', 'unet', 'attention_gated_unet', 'restormer', 'zoo', 'zoo_legacy']) {
    const model = await OnnxModel.load(path(`nn/${name}.onnx`))
    assert.deepEqual([model.inputs, model.outputs], [['x'], ['y']])
    await assertRelative((await model.forward(ref.x))[0], ref[name], 1e-4)
    await model.dispose()
  }
  // exported with dynamic dimensions: any batch and image size, also for a view that is not contiguous
  const dynamic = await OnnxModel.load(new URL('./fixtures/nn/unet_dynamic.onnx', import.meta.url))
  await assertRelative((await dynamic.forward(ref.x))[0], ref.unet_dynamic, 1e-4)
  await assertRelative((await dynamic.forward(ref.x_other.flip(-1).flip(-1)))[0], ref.unet_dynamic_other, 1e-4)
  // the memory of a result is given back with its tensor
  const live = (): number => m.backend.statistics().allocatedBytes - m.backend.statistics().pooledBytes
  const before = live()
  const [y] = await dynamic.forward(ref.x_other)
  y.dispose()
  assert.equal(live(), before)
  await assert.rejects(dynamic.forward(ref.x, ref.x), /has 1 inputs/)
  // an input that is disposed while the network runs is still read, and its memory is not given to another tensor
  const scoped = m.copy(ref.x)
  const pending = dynamic.forward(scoped)
  scoped.dispose()
  const other = m.copy(m.zeros(ref.x.shape))
  await assertRelative((await pending)[0], ref.unet_dynamic, 1e-4)
  other.dispose()
  await assert.rejects(dynamic.forward(ref.x.cast('bool')), /unsupported dtype bool/)
})

test('denoising, plug-and-play and unrolled reconstruction with an ONNX network', async () => {
  const ref = loadFixture('nn')
  const network = new ComplexAsChannel(await OnnxModel.load(path('nn/cnn.onnx')))
  /** Residual network on images `(other, coils, z, y, x)` with a single slice. */
  const denoiser = async (image: m.Tensor): Promise<m.Tensor> => m.step([await network.forward(image.squeeze(-3))], ([residual]) => image.add(residual.unsqueeze(-3).mul(0.1)))
  await assertRelative(await denoiser(ref.image), ref.denoised, 1e-4)

  const kdata = await m.data.KData.fromFile(path('ismrmrd_radial.h5'), new m.data.KTrajectoryIsmrmrd())
  const pnp = await PlugAndPlayReconstruction.create({ kdata, denoiser, tau: 1.0, maxIterations: 5, cgMaxIterations: 20 })
  await assertRelative((await pnp.forward(kdata)).data, ref.pnp, 2e-3)
  const modl = await ModlReconstruction.create({ kdata, network: denoiser, regularizationWeight: 0.5, nIterations: 3 })
  await assertRelative((await modl.forward(kdata)).data, ref.modl, 2e-3)
  // one network and weight per iteration
  const unshared = await ModlReconstruction.create({ fourierOp: modl.fourierOp, csm: modl.csmOp, dcf: modl.dcfOp!, network: [denoiser, denoiser, denoiser], regularizationWeight: [0.5, 0.5, 0.5] })
  assert.equal(unshared.nIterations, 3)
  await assertRelative((await unshared.forward(kdata)).data, ref.modl, 2e-3)
  // the starting image of a few CG iterations
  const started = await ModlReconstruction.create({ fourierOp: modl.fourierOp, csm: modl.csmOp, network: denoiser, regularizationWeight: 0.5, nIterations: 0, initialIterations: 5 })
  const acquisition = modl.fourierOp.compose(modl.csmOp!)
  await assertRelative((await started.forward(kdata)).data, await m.algorithms.cg(acquisition.gram, acquisition.adjoint(kdata.data), { maxIterations: 5 }), 1e-5)
  // explicit sensitivity maps are prewhitened with the noise, as the data are
  const coils = kdata.data.shape[1]
  const noise = new m.data.KNoise(m.eye(coils).add(0.5).cast('complex64').reshape([1, coils, 1, 1, coils]))
  const whitened = await ModlReconstruction.create({ fourierOp: modl.fourierOp, csm: modl.csmOp, noise, network: denoiser, regularizationWeight: 0.5 })
  await assertRelative(whitened.csmOp!.csm, m.algorithms.prewhitenTensor(modl.csmOp!.csm, noise), 1e-5)
  assert.throws(() => new m.nn.dataConsistency.ConjugateGradientDC(0), /positive/)
})
