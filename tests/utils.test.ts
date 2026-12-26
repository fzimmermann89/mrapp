import assert from 'node:assert/strict'
import { test } from 'node:test'
import * as m from '../src/index.ts'
import { assertClose, c, loadFixture, useGPU } from './helpers.ts'

const { splitIdx, summarizeObject, summarizeValues, vectorNorm } = m.utils

useGPU()

test('splitIdx, vectorNorm and varimax match the Python package', async () => {
  const ref = loadFixture('utils')
  await assertClose(splitIdx(ref.idx, 5), ref.split)
  await assertClose(splitIdx(ref.idx, 6, 2), ref.split_overlap)
  await assertClose(splitIdx(ref.idx, 6, 2, true), ref.split_cyclic)
  assert.throws(() => splitIdx(ref.idx, 3, 3), /Overlap/)

  await assertClose(vectorNorm(ref.x, -1), ref.norm)
  await assertClose(vectorNorm(ref.x), ref.norm_all)
  assert.deepEqual(vectorNorm(ref.x, -1, true).shape, [3, 1])
  // the gradient is zero at zero vectors
  await assertClose(m.grad((x) => vectorNorm(x, -1).sum(), [ref.x.real()])[0], ref.norm_grad)
  await assertClose(m.grad((x) => vectorNorm(x, -1).sum(), [ref.x])[0].index(1), m.zeros([4], 'complex64'))

  await assertClose(m.algorithms.varimax(ref.phi), ref.varimax, 2e-3, 2e-3)
  await assertClose(m.algorithms.varimax(ref.phi, 0.5, 3), ref.orthomax, 1e-3, 1e-3)
})

test('summarizeValues and summarizeObject', async () => {
  const ref = loadFixture('utils')
  const expected = async (key: string): Promise<string> => String.fromCodePoint(...(await ref[key].data()))
  const values = m.arange(8).reshape([2, 4])
  assert.equal(await summarizeValues(values), await expected('summary_range'))
  assert.equal(await summarizeValues(m.tensor([1.5, -2.25, 1000])), await expected('summary_short'))
  assert.equal(await summarizeValues(values.mul(1e-5).add(1e-7)), await expected('summary_scientific'))
  assert.equal(await summarizeValues(m.arange(-3, 9, 1, 'int32'), 3), await expected('summary_int'))
  assert.equal(await summarizeValues(m.full([2, 2], 0.25)), await expected('summary_constant'))
  assert.equal(await summarizeValues(m.tensor(12345)), await expected('summary_scalar'))
  assert.equal(await summarizeValues(m.arange(8).mul(c(0.5, -1.25))), await expected('summary_complex'))
  assert.equal(await summarizeValues(m.arange(5).mul(c(0.5, -1.25)).add(c(0, 2))), await expected('summary_complex_short'))
  assert.equal(await summarizeValues(m.full([3], c(1, -2.5))), await expected('summary_complex_constant'))
  assert.equal(await summarizeValues(m.zeros([0])), 'Tensor<0>, []')
  assert.equal(await summarizeValues([true, false]), 'Array<2>, [ true, false]')
  assert.equal(await summarizeObject([1, 2, 3]), 'Array<3>, [1., 2., 3.]')
  assert.equal(await summarizeObject(m.ones([2], 'bool')), 'Tensor<2>, constant true')
  assert.equal(await summarizeObject(new m.operators.IdentityOp()), 'IdentityOp(...)')
  assert.equal(await summarizeObject(['a', 1]), 'a,1')
  assert.equal(await summarizeObject({ shortString: () => 'short' }), 'short')
})
