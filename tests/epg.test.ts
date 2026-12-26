import assert from 'node:assert/strict'
import { test } from 'node:test'
import { Tensor, grad, stack, tensor } from '../src/index.ts'
import * as EPG from '../src/operators/models/EPG.ts'
import { CardiacFingerprinting } from '../src/operators/models/cMRF.ts'
import { MultiEchoSpinEcho } from '../src/operators/models/MESE.ts'
import { NeuroMRF } from '../src/operators/models/NeuroMRF.ts'
import { assertClose, loadFixture, useGPU } from './helpers.ts'

useGPU()

let ref: Record<string, Tensor>

/** Compare the signal and the gradients of its summed squared magnitude with the Python package. */
async function assertReference(name: string, model: (...p: Tensor[]) => Tensor, parameters: Tensor[], every = 1, rtol = 5e-4): Promise<void> {
  await assertClose(model(...parameters).index([null, null, every]), ref[`${name}_signal`], rtol, 1e-4)
  const gradients = grad((...p) => model(...p).abs().square().sum(), parameters)
  for (const [i, g] of gradients.entries()) {
    const expected = ref[`${name}_grad${i}`]
    await assertClose(g, expected, 5 * rtol, 5 * rtol * (await expected.abs().max().item()))
  }
}

test('EPG blocks match the Python package', async () => {
  ref ??= loadFixture('epg')
  const { m0, t1, t2, b1 } = ref
  const blocks = [
    new EPG.RFBlock(1.0, 0.3),
    new EPG.DelayBlock(0.01),
    new EPG.GradientDephasingBlock(),
    new EPG.RFBlock([[0.5], [2.0]], -1.0),
    new EPG.InversionBlock(0.02),
    new EPG.RFBlock(0.7, 0.0),
    new EPG.T1RhoPrepBlock(0.04),
    new EPG.RFBlock(0.4, 0.2),
    new EPG.T2PrepBlock(0.1),
    new EPG.RFBlock(0.6, 1.0),
    new EPG.GradientDephasingBlock(),
  ]
  const basic = new EPG.EPGSequence()
  for (const block of blocks) basic.append(block).append(new EPG.AcquisitionBlock())
  const [states, signals] = basic.call(new EPG.Parameters(m0, t1, t2, b1, ref.t1_rho), 6)
  await assertClose(stack(signals), ref.basic_signal, 1e-3, 1e-5)
  await assertClose(states, ref.basic_states, 1e-3, 1e-5)
  await assertClose(basic.duration, ref.basic_duration)

  const fisp = new EPG.FispBlock(ref.flip_angles.reshape([9, 1, 1]), ref.rf_phases.reshape([9, 1, 1]), ref.te, ref.tr)
  await assertReference('fisp', (...p) => stack(fisp.call(new EPG.Parameters(p[0], p[1], p[2], p[3]), 10)[1]), [m0, t1, t2, b1])
  await assertClose(fisp.duration, ref.fisp_duration)
  const tse = new EPG.TseBlock(ref.flip_angles.add(1), ref.rf_phases, 0.01)
  await assertReference('tse', (...p) => stack(tse.call(new EPG.Parameters(p[0], p[1], p[2], p[3]), 10)[1]), [m0, t1, t2, b1])
  await assertClose(tse.duration, ref.tse_duration)

  // broadcasting of scalar sequence parameters and real tissue parameters
  const real = tensor(Float32Array.from({ length: 30 }, (_, i) => 0.5 + i / 30))
  const [, broadcast] = new EPG.FispBlock(new Array<number>(20).fill(1), 1, 1, 1).call(new EPG.Parameters(real, real, real, real))
  assert.deepEqual([broadcast.length, ...broadcast[0].shape], [20, 30])
  assert.equal(broadcast[0].dtype, 'complex64')

  assert.throws(() => EPG.initialState([1, 2], 1), /at least 2/)
  assert.throws(() => new EPG.FispBlock([[1, 1]], 0, [[1, 1, 1]], 1), /Shapes of flipAngles/)
  assert.throws(() => new EPG.FispBlock([1, 1], 0, [2, 2], [1, 1]), /should be smaller than repetition time/)
  assert.throws(() => new EPG.FispBlock([1, 1], 0, -1, 1), /Negative echo time/)
  assert.throws(() => new EPG.FispBlock([1, 1], 0, Float32Array.of(2, 2), Float32Array.of(1, 1)), /should be smaller than repetition time/)
  assert.throws(() => new EPG.TseBlock([1, 1], [1, 1, 1], 1), /Shapes of flipAngles/)
  assert.throws(() => new EPG.TseBlock(1, 1, -1), /Negative echo time/)
  assert.throws(() => new EPG.DelayBlock(-1), /Negative delay time/)
})

test('MESE, cardiac and neuro fingerprinting match the Python package', async () => {
  ref ??= loadFixture('epg')
  const { m0, t1, t2, b1 } = ref
  const flipAngles = ref.flip_angles.add(1)
  const mese = new MultiEchoSpinEcho(flipAngles, ref.rf_phases, { echoTime: 0.015, nStates: 12 })
  await assertReference('mese', (...p) => mese.forward(p[0], p[1], p[2], p[3]), [m0, t1, t2, b1])
  const meseNoB1 = new MultiEchoSpinEcho(flipAngles, ref.rf_phases)
  await assertReference('mese_no_b1', (...p) => meseNoB1.forward(p[0], p[1], p[2]), [m0, t1, t2])

  const cmrf = new CardiacFingerprinting({ acquisitionTimes: await ref.acquisition_times.data() })
  const first = [m0, t1, t2].map((x) => x.index(0, [0, 2]))
  assert.deepEqual(cmrf.forward(first[0], first[1], first[2]).shape, [705, 2])
  await assertReference('cmrf', (...p) => cmrf.forward(p[0], p[1], p[2]), first, 11)
  assert.throws(() => new CardiacFingerprinting({ acquisitionTimes: [0, 1, 2] }), /Invalid number of acquisition times/)
  assert.throws(() => new CardiacFingerprinting({ acquisitionTimes: Array.from({ length: 15 }, (_, i) => 0.1 * i) }), /would start before/)

  const neuro = new NeuroMRF()
  const second = [m0, t1, t2, b1.abs()].map((x) => x.index(1, [0, 2]))
  await assertReference('neuro', (...p) => neuro.forward(p[0], p[1], p[2], p[3]), second, 7)
})
