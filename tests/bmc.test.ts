import assert from 'node:assert/strict'
import { test } from 'node:test'
import { Tensor, grad, stack, tensor } from '../src/index.ts'
import { SpatialDimension } from '../src/data/SpatialDimension.ts'
import * as BMC from '../src/operators/models/BMC.ts'
import { SliceGaussian } from '../src/utils/sliceProfiles.ts'
import { GYROMAGNETIC_RATIO_PROTON } from '../src/utils/unitConversion.ts'
import { assertClose, c, loadFixture, useGPU } from './helpers.ts'

useGPU()

let ref: Record<string, Tensor>

/** Compare the signals and the gradients of the sum of their squared magnitudes with the Python package. */
async function assertReference(name: string, model: (...p: Tensor[]) => Tensor[], count: number, rtol = 2e-3): Promise<void> {
  const parameters = Array.from({ length: count }, (_, i) => ref[`${name}_parameter${i}`])
  for (const [i, signal] of model(...parameters).entries()) await assertClose(signal, ref[`${name}_signal${i}`], rtol, rtol)
  const loss = (...p: Tensor[]): Tensor => model(...p).reduce((total, s) => total.add(s.abs().square().sum()), tensor(0))
  // the matrix exponentials of both packages are accurate to about 1e-4 of the signal in single precision
  for (const [i, g] of grad(loss, parameters).entries()) await assertClose(g, ref[`${name}_grad${i}`], 1e-2, 1e-3)
}

test('Bloch-McConnell saturation experiments match the Python package', async () => {
  ref ??= loadFixture('bmc')
  const larmor = (GYROMAGNETIC_RATIO_PROTON * 3.0) / 1e6
  const cest = new BMC.BMCSequence([
    new BMC.ConstantRFBlock(2.0, 2e-6 * GYROMAGNETIC_RATIO_PROTON),
    new BMC.SpoilBlock(6.5e-3),
    new BMC.LongitudinalReadoutBlock(0),
  ])
  const staticOffResonance = ref.offsets.mul(-2 * Math.PI * larmor)
  const run = (sequence: BMC.BMCSequence, p: Tensor[], options: ConstructorParameters<typeof BMC.Parameters>[4]): Tensor[] =>
    sequence.call(new BMC.Parameters(p[0], p[1], p[2], p[3], options))[1]
  await assertReference('cest', (...p) => run(cest, p, { chemicalShift: p[4], staticOffResonance }), 5)
  await assertClose(cest.duration, ref.cest_duration)

  const train = new BMC.BMCSequence([new BMC.ResetBlock()])
  for (let i = 0; i < 3; i++) {
    const options = { rfPhase: ref[`train_phase${i}`].unsqueeze(0), rfFrequency: ref.train_offsets.unsqueeze(0), dt: 1e-3 }
    train.append(new BMC.PiecewiseRFBlock(ref.envelope, options)).append(new BMC.DelayBlock(5e-3))
  }
  train.append(new BMC.SpoilBlock(6.5e-3)).append(new BMC.LongitudinalReadoutBlock(0)).append(new BMC.AcquisitionBlock())
  await assertReference('train', (...p) => run(train, p, { chemicalShift: p[4] }), 5)
  await assertClose(train.duration, ref.train_duration)

  const mtSequence = new BMC.BMCSequence([
    new BMC.ConstantRFBlock(0.3, 40.0, { rfPhase: 0.3, rfFrequency: [500.0, 2000.0, -1000.0] }),
    new BMC.AcquisitionBlock(),
    new BMC.DelayBlock(0.01),
    new BMC.LongitudinalReadoutBlock(0),
    new BMC.AcquisitionBlock(0),
  ])
  const lineshapes = { lorentzian: new BMC.LorentzianMT(1, 1e-5), super_lorentzian: new BMC.SuperLorentzianMT(1, 1e-5, 31) }
  for (const [name, mtSaturation] of Object.entries(lineshapes)) {
    await assertClose(mtSaturation.call(tensor([0.0, 1e3, -2e4])), ref[`${name}_lineshape`], 1e-4, 0)
    await assertReference(name, (...p) => run(mtSequence, p, { relativeB1: p[4], mtSaturation }), 5)
  }
})

test('Bloch-McConnell isochromats match the Python package', async () => {
  ref ??= loadFixture('bmc')
  const line = tensor([-3, -2, -1, 0, 1, 2, 3])
  const positions = new SpatialDimension(line.mul(1e-3), line.div(3e3), tensor([5e-4]))
  const single = new BMC.Parameters(tensor([1.0]), tensor([1.2]), tensor([0.08]), tensor([[0.0]]), { chemicalShift: tensor([20.0]) })
  const withB1 = new BMC.Parameters(single.equilibriumMagnetization, single.t1, single.t2, single.exchangeRate, { relativeB1: ref.b1 })
  const excitation = new BMC.BMCSequence([
    new BMC.SliceSelectiveRFBlock(ref.envelope, new SliceGaussian(4e-3), positions, { rfPhase: 0.2, dt: 1e-4 }),
    new BMC.AcquisitionBlock(0),
  ])
  const readout = new BMC.BMCSequence([
    new BMC.GradientBlock(2e-3, positions, { gradientZ: 0.004, gradientY: -0.002, gradientX: 0.001 }),
    new BMC.AcquisitionBlock(0),
    new BMC.AcquisitionBlock(),
  ])
  const [excited, [excitedSignal]] = excitation.call(withB1, BMC.initialState(single).expand([7, 1, 3]))
  await assertClose(excited, ref.excited, 1e-3, 1e-4)
  await assertClose(excitedSignal, ref.excited_signal, 1e-3, 1e-4)
  const [dephased, [dephasedSignal, dephasedPools]] = readout.call(single, excited)
  await assertClose(dephased, ref.dephased, 1e-3, 1e-3)
  await assertClose(dephasedSignal, ref.dephased_signal, 1e-3, 1e-3)
  await assertClose(dephasedPools, ref.dephased_pools, 1e-3, 1e-3)
  await assertClose(readout.duration, ref.readout_duration)

  const extra = BMC.gradientToExtraOffResonance([0.004, 0.01], undefined, 0.001, positions)
  await assertClose(extra, ref.extra, 1e-5, 1e-2)
  const explicit = new BMC.PiecewiseRFBlock(ref.envelope.reshape([12, 1, 1]), { dt: new Array(12).fill([[1e-4]]), extraOffResonance: extra.unsqueeze(0) })
  const [explicitState] = explicit.call(single, BMC.initialState(single).expand([2, 7, 1, 3]).unsqueeze(-3))
  await assertClose(explicitState, ref.explicit_state, 1e-3, 1e-4)
  const [matrix, recovery] = BMC.systemMatrix(single, 30.0, 0.4, 100.0, extra)
  await assertClose(matrix, ref.system_matrix, 1e-5, 1e-3)
  await assertClose(recovery, ref.system_c)

  // without relaxation the system matrix is singular: a pulse of 2.5 Hz for 0.1 s is a 90° rotation about x
  const lossless = new BMC.Parameters(tensor([1.0]), tensor([Infinity]), tensor([Infinity]), tensor([[0.0]]))
  const pulse = new BMC.BMCSequence([new BMC.ConstantRFBlock(0.1, 2.5), new BMC.AcquisitionBlock(0), new BMC.DelayBlock(1)])
  const [rotated, [transverse]] = pulse.call(lossless)
  await assertClose(rotated, [[[0, 1, 0]]], 1e-4, 1e-5)
  await assertClose(transverse, tensor([c(0, 1)]).squeeze(), 1e-4, 1e-5)
  const energy = (m0: Tensor): Tensor => pulse.call(new BMC.Parameters(m0, lossless.t1, lossless.t2, lossless.exchangeRate))[1][0].abs().square().sum()
  await assertClose(grad(energy, [tensor([1.0])])[0], [2], 1e-4)

  // voxels and isochromats are different axes, also if there are as many of one as of the other: a batch of voxels
  // gives the states of the separate voxels
  const across = new SpatialDimension(tensor([-2e-3, 0, 2e-3]), tensor([0]), tensor([0]))
  const selective = new BMC.BMCSequence([
    new BMC.SliceSelectiveRFBlock([200.0, 400.0], new SliceGaussian(3e-3), across, { dt: 5e-4 }),
    new BMC.GradientBlock(2e-3, across, { gradientZ: 5e-3 }),
  ])
  const simulate = (pick: (x: Tensor) => Tensor): Tensor => {
    const [t1, t2] = [pick(tensor([[0.8, 0.9], [0.6, 1.0], [0.7, 0.5]])), pick(tensor([[0.04, 0.09], [0.06, 0.03], [0.05, 0.08]]))]
    const options = { chemicalShift: tensor([0.0, 30.0]), staticOffResonance: pick(tensor([-20.0, 10.0, 40.0])), relativeB1: pick(tensor([0.9, 1.1, 1.0])) }
    const mtSaturation = new BMC.LorentzianMT(1, pick(tensor([1e-4, 5e-4, 2e-4])))
    const parameters = new BMC.Parameters(tensor([1.0, 0.3]), t1, t2, tensor([[0.0, 20.0], [60.0, 0.0]]), { ...options, mtSaturation })
    return selective.call(parameters, BMC.initialState(parameters).expand([...options.relativeB1.shape, 3, 2, 3]))[0]
  }
  await assertClose(simulate((x) => x), stack([0, 1, 2].map((voxel) => simulate((x) => x.select(0, voxel)))), 1e-4, 1e-5)

  assert.throws(() => new BMC.PiecewiseRFBlock(1), /leading time dimension/)
  assert.throws(() => new BMC.PiecewiseRFBlock([1, 2], { dt: [1, 2, 3] }).call(single), /dt must have leading dimension/)
  assert.throws(() => new BMC.AcquisitionBlock(3).call(single), /poolIndex out of bounds/)
  assert.throws(() => readout.call(single), /Isochromat axis mismatch/)
  assert.throws(() => new BMC.GradientBlock(1, new SpatialDimension(tensor([[0], [1]]), tensor([[0, 1, 2]]), tensor([0]))), /must each have length 1/)
})
