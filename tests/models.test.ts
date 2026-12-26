import assert from 'node:assert/strict'
import { test } from 'node:test'
import * as m from '../src/index.ts'
import type { Tensor } from '../src/index.ts'
import { assertClose, loadFixture, useGPU } from './helpers.ts'

const { DictionaryMatchOp, DifferentiableDictionaryMatchOp, LookupTableOp, models } = m.operators

useGPU()

/** Scalar loss of the fixture: the sum of the squared magnitudes of all outputs. */
const loss = (...outputs: Tensor[]): Tensor => outputs.map((o) => o.abs().square().sum()).reduce((a, b) => a.add(b))

/** The tensors `<prefix>0`, `<prefix>1`, ... of a fixture. */
const numbered = (ref: Record<string, Tensor>, prefix: string): Tensor[] =>
  Object.keys(ref)
    .filter((key) => new RegExp(`^${prefix}\\d$`).test(key))
    .sort()
    .map((key) => ref[key])

test('signal models and their gradients match the Python package', async () => {
  const ref = loadFixture('models')
  const build: Record<string, (...a: Tensor[]) => m.operators.SignalModel> = {
    InversionRecovery: (ti) => new models.InversionRecovery(ti),
    SaturationRecovery: (time) => new models.SaturationRecovery(time),
    MonoExponentialDecay: (time) => new models.MonoExponentialDecay(time),
    MOLLI: (ti) => new models.MOLLI(ti),
    SpoiledGRE: (flipAngle, echoTime, repetitionTime) => new models.SpoiledGRE(flipAngle, echoTime, repetitionTime),
    WASABI: (offsets) => new models.WASABI(offsets),
    WASABITI: (offsets, recoveryTime) => new models.WASABITI(offsets, recoveryTime),
    TransientSteadyStateWithPreparation: (samplingTime, repetitionTime, m0ScalingPreparation, delayAfterPreparation) =>
      new models.TransientSteadyStateWithPreparation(samplingTime, repetitionTime, { m0ScalingPreparation, delayAfterPreparation }),
  }
  for (const [name, create] of Object.entries(build)) {
    const model = create(...numbered(ref, `${name}_arg`))
    const params = numbered(ref, `${name}_param`)
    await assertClose(model.forward(...params), ref[`${name}_signal`], 1e-3, 1e-4).catch((error: Error) => assert.fail(`${name}: ${error.message}`))
    const grads = m.grad((...p) => loss(model.forward(...p)), params)
    for (const [k, g] of grads.entries()) {
      await assertClose(g, ref[`${name}_grad${k}`], 2e-3, 1e-3).catch((error: Error) => assert.fail(`${name} gradient ${k}: ${error.message}`))
    }
  }
  const model = build.InversionRecovery(ref.InversionRecovery_arg0)
  const [, [tangent]] = m.jvp((...p) => model.forward(...p), numbered(ref, 'InversionRecovery_param'), numbered(ref, 'jvp_tangent'))
  await assertClose(tangent, ref.jvp, 1e-3, 1e-4)
  // numbers and arrays as constructor arguments, default options and shapes
  const signal = new models.WASABITI([-100, 0, 100], 2).forward(m.zeros([4, 1]), m.ones([1, 3]), m.ones([4, 3]))
  assert.deepEqual([...signal.shape], [3, 4, 3])
  assert.equal(m.utils.msToS(20), 0.02)
  await assertClose(m.utils.degToRad(m.tensor([180])), [Math.PI])
})

test('dictionary matching matches the Python package', async () => {
  const ref = loadFixture('models')
  const model = new models.InversionRecovery(ref.match_ti)
  const [first, second] = [ref.match_t1_dictionary.narrow(0, 0, 25), ref.match_t1_dictionary.narrow(0, 25, 15)]
  for (const [indexOfScalingParameter, key] of [[0, 'scaled'], [null, 'unscaled']] as const) {
    const op = new DictionaryMatchOp(model, { indexOfScalingParameter, batchSize: 4 })
    assert.throws(() => op.forward(ref.match_signal), /No keys/)
    await op.append(m.ones([1]), first)
    await op.append(m.ones([1]), second)
    await assert.rejects(new DictionaryMatchOp(model).append(m.zeros([1]), first), /finite, positive inverse norms/)
    const result = op.forward(ref.match_signal)
    const expected = numbered(ref, `match_${key}`)
    assert.equal(result.length, 2)
    for (const [k, x] of result.entries()) await assertClose(x, expected[k], 1e-3, 1e-4)
    assert.throws(() => m.grad((s) => loss(...op.forward(s)), [ref.match_signal]), /not differentiable/)

    const differentiable = new DifferentiableDictionaryMatchOp(model, { indexOfScalingParameter, batchSize: 4 })
    assert.throws(() => differentiable.forward(ref.match_signal), /No keys/)
    differentiable.append(m.ones([1]), first).append(m.ones([1]), second)
    for (const [k, partial] of differentiable.partials.entries()) await assertClose(partial, ref[`diff_${key}_partial${k}`], 1e-3, 1e-4)
    const signal = ref[`diff_${key}_signal`]
    const prior = key === 'scaled' ? [ref.prior0, ref.prior1] : [m.ones([2, 3]), ref.prior1]
    const priorPrecision = [ref.precision0, ref.precision1]
    for (const [name, options] of [['plain', {}], ['prior', { prior, priorPrecision }]] as const) {
      const [params, approximation] = differentiable.forward(signal, { ...options, returnSignal: true })
      for (const [k, x] of params.entries()) await assertClose(x, ref[`diff_${key}_${name}${k}`], 5e-3, 1e-3)
      await assertClose(approximation, ref[`diff_${key}_${name}_approximation`], 5e-3, 1e-3)
      const [gradient] = m.grad((s) => loss(...differentiable.forward(s, options)), [signal])
      await assertClose(gradient, ref[`diff_${key}_${name}_grad`], 1e-2, 2e-3)
    }
    if (key === 'unscaled') {
      const [, t1] = differentiable.forward(signal, { prior, priorPrecision: ref.precision1 })
      await assertClose(t1, ref.diff_single_precision, 5e-3, 1e-3)
      assert.throws(() => differentiable.forward(signal, { prior }), /both/)
    }
  }
})

test('lookup table interpolation and its gradients match the Python package', async () => {
  const ref = loadFixture('models')
  const molli = new models.MOLLI([0.2, 1.0, 2.5])
  const lookups = {
    lookup1: new LookupTableOp(new models.InversionRecovery(ref.match_ti), [[0.2, 2.0, 30]], { indexOfScalingParameter: 0 }),
    lookup2: new LookupTableOp(molli, [[0.5, 2.0, 2], [0.3, 2.0, 21]], { indexOfScalingParameter: 0 }),
    lookup3: new LookupTableOp((a, c, t1) => molli.forward(a, c, t1), [[0.5, 2.0, 4], [0.5, 2.0, 5], [0.3, 2.0, 6]]),
  }
  for (const [name, op] of Object.entries(lookups)) {
    const params = numbered(ref, `${name}_param`)
    await assertClose(op.forward(...params), ref[`${name}_result`], 1e-3, 1e-4)
    const grads = m.grad((...p) => loss(op.forward(...p)), params)
    for (const [k, g] of grads.entries()) await assertClose(g, ref[`${name}_grad${k}`], 5e-3, 1e-3)
  }
  assert.throws(() => new LookupTableOp(molli, [[0, 1, 1]]), /two grid points/)
  assert.throws(() => lookups.lookup1.forward(ref.lookup1_param0), /expects 2 input parameters/)
})
