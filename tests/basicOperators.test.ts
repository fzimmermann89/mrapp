import assert from 'node:assert/strict'
import { test } from 'node:test'
import * as m from '../src/index.ts'
import { assertAdjoint, assertClose, loadFixture, useGPU } from './helpers.ts'

const {
  AveragingOp,
  CasoratiOp,
  ConstraintsOp,
  DensityCompensationOp,
  DownSamplingOp,
  EinsumOp,
  FiniteDifferenceOp,
  IdentityOp,
  Jacobian,
  MagnitudeOp,
  MultiBandOp,
  Operator,
  PatchOp,
  PhaseOp,
  RearrangeOp,
  SymmetrizedGradientOp,
} = m.operators
const { broadcastRight, broadcastShapesExcept, broadcastedConcatenate, broadcastedRearrange, fillRange, padOrCrop, ravelMultiIndex, rearrange, reduceView, reshapeBroadcasted, slidingWindow, unsqueezeAt } = m.utils

useGPU()

test('magnitude, phase and constraints operators match the Python package', async () => {
  const ref = loadFixture('basicOperators')
  await assertClose(new MagnitudeOp().forward(ref.x)[0], ref.magnitude)
  await assertClose(new PhaseOp().forward(ref.x)[0], ref.phase)
  const constraints = new ConstraintsOp(
    [
      [-1, 2],
      [0.5, null],
      [null, 1.5],
      [null, null],
    ],
    2,
    0.5,
  )
  const constrained = constraints.forward(ref.x, ref.r, ref.r, ref.r, ref.r)
  assert.equal(constrained.length, 5)
  assert.equal(constrained[4], ref.r)
  for (let i = 0; i < 4; i++) await assertClose(constrained[i], ref[`constrained${i}`], 1e-3, 1e-4)
  const unconstrained = constraints.inverse.forward(...constrained)
  for (let i = 0; i < 4; i++) await assertClose(unconstrained[i], ref[`unconstrained${i}`], 2e-3, 1e-3)
  assert.equal(constraints.inverse.inverse, constraints)
  assert.throws(() => new ConstraintsOp([[1, 0]]))
  await assertClose(new PhaseOp().compose(constraints).forward(ref.x)[0], ref.constrained0.angle(), 1e-3, 1e-4)
  // gradient of the softplus branch: d/dr (lower + softplus(r)) = sigmoid(beta r)
  const [grad] = m.grad((r) => constraints.forward(ref.x, r)[1].sum(), [ref.r])
  await assertClose(grad, ref.r.mul(0.5).sigmoid(), 1e-3, 1e-4)
})

test('einsum operators', async () => {
  const ref = loadFixture('basicOperators')
  const einsum = new EinsumOp(ref.matrix)
  await assertClose(einsum.forward(ref.vector), ref.einsum, 1e-3, 1e-4)
  await assertClose(einsum.H.forward(ref.einsum), ref.einsum_adjoint, 1e-3, 1e-4)
  await assertAdjoint(einsum, [2, 2, 3], [2, 2, 4])
  const mixed = new EinsumOp(ref.real_matrix, 'i j, ... j -> ... i')
  await assertClose(mixed.forward(ref.vector), ref.einsum_mixed, 1e-3, 1e-4)
  await assertAdjoint(mixed, [5, 3], [5, 4])
  assert.throws(() => new EinsumOp(ref.matrix, 'i j -> i'))

  const dcf = new DensityCompensationOp({ data: ref.dcf })
  await assertClose(dcf.forward(ref.x), ref.dcf_out)
  const root = dcf.sqrt()
  assert.ok(root instanceof DensityCompensationOp)
  await assertClose(root.forward(ref.x), ref.dcf_sqrt)
  await assertAdjoint(dcf, [2, 3], [2, 3])

  const k = m.arange(-2, 2).reshape([1, 1, 4, 1]).expand([2, 1, 1, 4, 2])
  const multiband = MultiBandOp.fromCaipi(k, 3, 3)
  await assertClose(multiband.forward(ref.multiband_x), ref.multiband, 1e-3, 1e-4)
  await assertAdjoint(multiband, [2, 3, 2, 1, 4, 2], [2, 2, 1, 4, 2])
  await assertClose(new MultiBandOp(k, [0, 1 / 3, 2 / 3]).forward(ref.multiband_x), ref.multiband, 1e-3, 1e-4)
  assert.throws(() => new MultiBandOp(k.squeeze(1), [0]))
  assert.throws(() => MultiBandOp.fromCaipi(k, 2, 0.5))
})

test('rearranging and reshaping', async () => {
  const ref = loadFixture('basicOperators')
  const y = ref.y
  const op = new RearrangeOp('... h w -> ... (w h)', { h: 4, w: 6 })
  await assertClose(op.forward(y), ref.rearrange_op)
  await assertClose(op.adjoint(ref.rearrange_op), y)
  await assertAdjoint(op, [2, 2, 4, 6], [2, 2, 24])
  await assertClose(rearrange(y, 'b c (p h) w -> p w 1 (b c) h', { p: 2 }), ref.rearrange_split)
  await assertClose(rearrange(y, 'a ... w -> (...) 1 w a'), ref.rearrange_ellipsis)
  assert.throws(() => rearrange(y, 'a b c d -> a b c'))
  assert.throws(() => rearrange(y, 'a b (c e) d -> a b c d e'))

  const casorati = new CasoratiOp(0, [4, 6])
  await assertClose(casorati.forward(y), ref.casorati)
  await assertClose(casorati.adjoint(ref.casorati), y)
  await assertAdjoint(casorati, [2, 2, 4, 6], [2, 24, 2])
  assert.ok(casorati.gram instanceof IdentityOp)
  const joint = new CasoratiOp(-1, [2, 2], [1, 0])
  await assertClose(joint.forward(y), ref.casorati_joint)
  await assertAdjoint(joint, [2, 2, 4, 6], [4, 4, 6])
  assert.throws(() => casorati.forward(ref.x))

  // helpers
  const expanded = m.arange(6).reshape([1, 2, 1, 3]).expand([4, 2, 5, 3])
  const reshaped = reshapeBroadcasted(expanded, [2, 2, 2, 5, 3])
  assert.deepEqual(reshaped.strides.slice(0, 2), [0, 0])
  assert.deepEqual(reshapeBroadcasted(expanded, [4, 10, 3]).strides[0], 0)
  await assertClose(reshapeBroadcasted(expanded, [4, 10, -1]), expanded.reshape([4, 10, 3]))
  await assertClose(reshaped, expanded.reshape([2, 2, 2, 5, 3]))
  assert.deepEqual([...reduceView(expanded).shape], [1, 2, 1, 3])
  assert.deepEqual([...reduceView(expanded, [0]).shape], [1, 2, 5, 3])
  assert.deepEqual([...unsqueezeAt(y, -2, 2).shape], [2, 2, 4, 1, 1, 6])
  assert.deepEqual(
    broadcastRight(m.zeros([1, 2, 3]), m.zeros([1, 2]), m.zeros([2])).map((t) => [...t.shape]),
    [
      [2, 2, 3],
      [2, 2, 3],
      [2, 2, 3],
    ],
  )
  const phases = m.arange(8).reshape([1, 1, 8, 1])
  const split = broadcastedRearrange(phases, '... (phase k1) k0 -> phase ... k1 k0', { broadcastedShape: [1, 3, 8, 5], sizes: { phase: 2 } })
  assert.deepEqual([...split.shape], [2, 1, 1, 4, 1])
  await assertClose(split, phases.reshape([2, 1, 1, 4, 1]))
  const kept = broadcastedRearrange(phases, '... (phase k1) k0 -> phase ... k1 k0', { broadcastedShape: [1, 3, 8, 5], reduceViews: false, sizes: { phase: 2 } })
  assert.deepEqual([...kept.shape], [2, 1, 3, 4, 5])
  assert.deepEqual([...broadcastedConcatenate([expanded, expanded], 1).shape], [1, 4, 1, 3])
  assert.deepEqual([...broadcastedConcatenate([expanded, expanded], 1, false).shape], [4, 4, 5, 3])
  assert.deepEqual(broadcastShapesExcept([[2, 1, 3], [4, 1]], -2), [[2, 1, 3], [2, 4, 3]])
  await assertClose(fillRange([2, 3], -1), m.tensor([0, 1, 2, 0, 1, 2], { shape: [2, 3], dtype: 'int32' }))
  const flat = ravelMultiIndex([m.tensor([1, 0], { dtype: 'int32' }), m.tensor([2, 3], { dtype: 'int32' })], [2, 4])
  await assertClose(flat, m.tensor([6, 3], { dtype: 'int32' }))
})

test('averaging and downsampling', async () => {
  const ref = loadFixture('basicOperators')
  const idx = [[0, 1, -1], { start: 1, step: 2 }, [true, false, false, true, false, true], m.tensor([2], { dtype: 'int32' })]
  const averaging = new AveragingOp(-1, idx, 6)
  await assertClose(averaging.forward(ref.y), ref.averaging)
  await assertClose(averaging.adjoint(ref.averaging), ref.averaging_adjoint)
  await assertAdjoint(averaging, [2, 2, 4, 6], [2, 2, 4, 4])
  const all = new AveragingOp(1)
  assert.throws(() => all.adjoint(ref.averaging_all))
  await assertClose(all.forward(ref.y), ref.averaging_all)
  const rows = new AveragingOp(0, m.tensor([0, 1, 1, 2], { shape: [2, 2], dtype: 'int32' }), 3)
  await assertAdjoint(rows, [3, 2], [2, 2])
  assert.throws(() => new AveragingOp(-1, [[]]).forward(ref.y))
  assert.throws(() => averaging.forward(ref.x))

  const down = new DownSamplingOp([-1, 2], [6, 4], [4, 3])
  await assertClose(down.forward(ref.y), ref.down, 1e-3, 1e-4)
  await assertClose(down.adjoint(ref.down), ref.down_adjoint, 1e-3, 1e-4)
  await assertAdjoint(down, [2, 2, 4, 6], [2, 2, 3, 4])
  const aligned = new DownSamplingOp([-2], [4], [3], true)
  await assertClose(aligned.forward(ref.y), ref.down_aligned, 1e-3, 1e-4)
  await assertAdjoint(aligned, [2, 4, 6], [2, 3, 6])
  await assertClose(new DownSamplingOp(1, [2], [3]).forward(ref.y), ref.up, 1e-3, 1e-4)
  assert.throws(() => down.forward(ref.x))
  // the adjoint is used as derivative
  const [grad] = m.grad((t) => down.forward(t).mul(ref.down).sum(), [ref.y])
  await assertClose(grad, ref.down_adjoint, 1e-3, 1e-4)
})

test('finite differences and padding', async () => {
  const ref = loadFixture('basicOperators')
  for (const [mode, key] of [['forward', 'forward'], ['backward', 'backward'], ['central', 'central'], ['secondDifference', 'second_difference']] as const) {
    for (const padMode of ['zeros', 'circular'] as const) {
      const op = new FiniteDifferenceOp([-1, 0], mode, padMode)
      await assertClose(op.forward(ref.f), ref[`fd_${key}_${padMode}`], 1e-3, 1e-4)
      await assertAdjoint(op, [3, 4], [2, 3, 4])
    }
  }
  await assertClose(new FiniteDifferenceOp([-1, 0], 'central').adjoint(ref.fd_central_zeros), ref.fd_adjoint, 1e-3, 1e-4)
  assert.throws(() => new FiniteDifferenceOp([-1]).adjoint(ref.fd_central_zeros))

  const symmetrized = new SymmetrizedGradientOp([-2, -1])
  await assertClose(symmetrized.forward(ref.v), ref.symmetrized, 1e-3, 1e-4)
  await assertAdjoint(symmetrized, [2, 3, 4], [2, 2, 3, 4])
  const circular = new SymmetrizedGradientOp([1, -1], 'forward', 'circular')
  await assertClose(circular.forward(ref.v), ref.symmetrized_circular, 1e-3, 1e-4)
  await assertAdjoint(circular, [2, 3, 4], [2, 2, 3, 4])
  assert.throws(() => new SymmetrizedGradientOp([0, 1]))
  assert.throws(() => symmetrized.forward(ref.f))

  for (const mode of ['constant', 'reflect', 'replicate', 'circular'] as const) {
    await assertClose(padOrCrop(ref.f, [5, 2], [0, -1], mode, 1.5), ref[`pad_${mode}`])
  }
})

test('patches', async () => {
  const ref = loadFixture('basicOperators')
  const y = ref.y
  const options = { dims: [1, -1], stride: [1, 2], dilation: [1, 2] }
  await assertClose(slidingWindow(y, [2, 3], options), ref.window)
  // the derivative of the view sums overlapping windows
  const [grad] = m.grad((t) => slidingWindow(t, 2, { dims: -1 }).sum(), [y])
  await assertClose(grad.index(0, 0, 0), [1, 2, 2, 2, 2, 1])
  assert.throws(() => slidingWindow(y, [2, 2], { dims: [0, -4] }))
  assert.throws(() => slidingWindow(y, 7, { dims: -1 }))

  const overlap = new PatchOp([-1, 2], [3, 2], { stride: [2, 1], dilation: [1, 2] })
  assert.throws(() => overlap.adjoint(ref.patch_overlap))
  await assertClose(overlap.forward(y), ref.patch_overlap)
  await assertClose(overlap.adjoint(ref.patch_overlap), ref.patch_overlap_adjoint)
  await assertAdjoint(overlap, [2, 2, 4, 6], [4, 2, 2, 2, 3])
  const tiles = new PatchOp([2, 3], [2, 3])
  await assertClose(tiles.forward(y), ref.patch_tiles)
  await assertClose(tiles.adjoint(ref.patch_tiles), y)
  await assertAdjoint(tiles, [2, 2, 4, 6], [4, 2, 2, 2, 3])
  const grid = new PatchOp(-1, 4, { stride: 1, flattenPatches: false, domainSize: 6 })
  await assertClose(grid.adjoint(grid.forward(y)), ref.patch_grid_adjoint)
  await assertAdjoint(grid, [2, 2, 4, 6], [3, 2, 2, 4, 4])
  assert.throws(() => grid.forward(ref.x))
  assert.throws(() => new PatchOp([1, 1], 2))
})

test('jacobian of a nonlinear operator', async () => {
  const ref = loadFixture('basicOperators')
  class Nonlinear extends Operator<[m.Tensor]> {
    forward(a: m.Tensor): m.Tensor {
      return a.sin().mul(a.flip(-1)).cumsum(0).add(a.pow(3))
    }
  }
  const jacobian = new Jacobian(new Nonlinear(), ref.x0)
  await assertClose(jacobian.forward(ref.tangent), ref.jvp, 1e-3, 1e-4)
  await assertClose(jacobian.adjoint(ref.tangent), ref.vjp, 1e-3, 1e-4)
  await assertClose(jacobian.H.forward(ref.tangent), ref.vjp, 1e-3, 1e-4)
  await assertClose(jacobian.taylor(ref.x0.add(ref.tangent.mul(0.1))), ref.taylor, 1e-3, 1e-4)
  await assertClose(jacobian.gaussNewton(ref.tangent), ref.gauss_newton, 1e-3, 1e-3)
  await assertClose(jacobian.valueAtX0, ref.value_at_x0, 1e-3, 1e-4)
  assert.equal(jacobian.valueAtX0, jacobian.valueAtX0)
  await assertAdjoint(jacobian, [3, 4], [3, 4], 'float32')
})
