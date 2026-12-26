import assert from 'node:assert/strict'
import { test } from 'node:test'
import * as m from '../src/index.ts'
import { assertAdjoint, assertClose, loadFixture, useGPU } from './helpers.ts'

const { ConvolutionOp, PCACompressionOp, WaveletOp } = m.operators
const filters = m.utils

useGPU()

test('conv and convTranspose match PyTorch', async () => {
  const ref = loadFixture('conv')
  const cases: [string, m.ConvOptions][] = [
    ['conv1', { stride: 2, padding: 1 }],
    ['conv2', { stride: [2, 1], padding: [1, 0], dilation: [1, 2] }],
    ['conv3', { padding: [1, [1, 1], 0] }],
  ]
  for (const [name, geometry] of cases) {
    const [x, kernel, y] = [ref[`${name}_x`], ref[`${name}_kernel`], ref[`${name}_y`]]
    const options = { ...geometry, channelDim: 1 }
    await assertClose(m.conv(x, kernel, options), y, 1e-4, 1e-4)
    const outputSize = x.shape.slice(2)
    await assertClose(m.convTranspose(y, kernel, { ...options, outputSize }), ref[`${name}_transposed`], 1e-4, 1e-4)
    const loss = (a: m.Tensor, k: m.Tensor): m.Tensor => m.conv(a, k, options).abs().square().sum()
    const [gradX, gradKernel] = m.grad(loss, [x.cast(y.dtype), kernel.cast(y.dtype)])
    await assertClose(gradX, ref[`${name}_grad_x`], 1e-3, 1e-3)
    await assertClose(gradKernel, ref[`${name}_grad_kernel`], 1e-3, 1e-3)
    // the gradient of the transpose with respect to its kernel, against the one through the convolution
    const pairing = (k: m.Tensor): m.Tensor => m.convTranspose(y, k, { ...options, outputSize }).mul(x).sum().real()
    const viaConv = (k: m.Tensor): m.Tensor => y.mul(m.conv(x, k, options)).sum().real()
    await assertClose(m.grad(pairing, [kernel.cast(y.dtype)])[0], m.grad(viaConv, [kernel.cast(y.dtype)])[0], 1e-3, 1e-3)
  }
  // a kernel without channels acts on every element of the other dimensions, along any dimensions
  const x = ref.conv2_x
  const kernel = m.tensor([
    [1, 2],
    [3, -1],
    [0.5, 4],
  ])
  const shared = m.conv(x.permute([2, 0, 3, 1]), kernel, { dims: [0, 2], stride: [2, 1], padding: [[1, 0], 1] })
  const expected = m.conv(x.reshape([2, 1, 4, 5]), kernel.reshape([1, 1, 3, 2]), { channelDim: 1, stride: [2, 1], padding: [[1, 0], 1] })
  await assertClose(shared, expected.reshape([1, 2, 2, 6]).permute([2, 0, 3, 1]))
})

test('padNd and its adjoint', async () => {
  const x = m.tensor([
    [1, 2, 3],
    [4, 5, 6],
  ])
  await assertClose(m.padNd(x, [[2, 1]], { mode: 'reflect' }), [
    [3, 2, 1, 2, 3, 2],
    [6, 5, 4, 5, 6, 5],
  ])
  await assertClose(m.padNd(x, [[1, 2]], { mode: 'circular', dims: [0] }), [
    [4, 5, 6],
    [1, 2, 3],
    [4, 5, 6],
    [1, 2, 3],
    [4, 5, 6],
  ])
  await assertClose(m.padNd(x, [[1, -1]], { mode: 'replicate' }), [
    [1, 1, 2],
    [4, 4, 5],
  ])
  await assertClose(m.padNd(x, [[0, 1]], { value: 7 }), [
    [1, 2, 3, 7],
    [4, 5, 6, 7],
  ])
  assert.deepEqual([...(await m.padNd(x.index(0), [[1, 0]], { value: -Infinity }).data())], [-Infinity, 1, 2, 3])
  const rng = new m.Generator(1)
  for (const mode of ['constant', 'circular', 'reflect', 'replicate'] as const) {
    const widths: [number, number][] = [
      [2, 1],
      [0, 3],
    ]
    const [u, v] = [rng.randn([3, 4, 5], 'complex64'), rng.randn([3, 7, 8], 'complex64')]
    const padded = m.padNd(u, widths, { mode })
    const adjoint = m.adjointPadNd(v, widths, { mode })
    await assertClose(padded.vdot(v), u.vdot(adjoint), 1e-3, 1e-3)
    await assertClose(m.vjp((t) => m.padNd(t, widths, { mode }), [u], [v])[1][0], adjoint, 1e-4, 1e-4)
  }
})

test('ConvolutionOp', async () => {
  const ref = loadFixture('conv')
  const modes = [
    ['constant', true],
    ['circular', false],
    ['reflect', true],
    ['replicate', false],
  ] as const
  for (const [padMode, correlation] of modes) {
    const op = new ConvolutionOp(ref.op_kernel, { padMode, correlation })
    await assertClose(op.forward(ref.op_x), ref[`op_${padMode}`], 1e-4, 1e-4)
    await assertClose(op.adjoint(ref.op_v), ref[`op_${padMode}_adjoint`], 1e-4, 1e-4)
    await assertAdjoint(op, [2, 3, 4, 5], [2, 3, 4, 5])
  }
  // other layout of the dimensions, four spatial dimensions, gradient with respect to the kernel
  const moved = new ConvolutionOp(ref.op_kernel, { dims: [0, -1], channelDim: 1, padMode: 'reflect' })
  await assertClose(moved.forward(ref.op_x.permute([2, 0, 1, 3])), ref.op_reflect.permute([2, 0, 1, 3]), 1e-4, 1e-4)
  await assertAdjoint(moved, [4, 2, 3, 5], [4, 2, 3, 5])
  const x = new m.Generator(0).randn([1, 2, 4, 3, 2, 2], 'complex64')
  const four = new ConvolutionOp(m.tensor([1, 2, m.complex(0, -3)]).reshape([1, 1, 3, 1, 1, 1]), { correlation: false })
  await assertClose(four.forward(x), x.roll(-1, 2).add(x.mul(2)).sub(x.roll(1, 2).mul(m.complex(0, 3))), 1e-4, 1e-4)
  await assertAdjoint(four, x.shape, x.shape)
  const loss = (k: m.Tensor): m.Tensor => {
    const op = new ConvolutionOp(k, { padMode: 'reflect', correlation: false })
    return op.forward(ref.op_x).abs().square().sum().add(op.adjoint(ref.op_v).abs().square().sum())
  }
  const [gradient] = m.grad(loss, [ref.op_kernel])
  const direction = new m.Generator(2).randn(ref.op_kernel.shape, 'complex64')
  const eps = 1e-2
  const difference = loss(ref.op_kernel.add(direction.mul(eps))).sub(loss(ref.op_kernel.sub(direction.mul(eps)))).div(2 * eps)
  await assertClose(gradient.vdot(direction).real(), difference, 1e-2, 1e-2)
  assert.throws(() => new ConvolutionOp(m.ones([1, 1, 2])), /odd/)
})

test('WaveletOp matches the Python package', async () => {
  const ref = loadFixture('conv')
  const cases: [string, m.operators.WaveletOpOptions][] = [
    ['wave1', { domainShape: [8], dims: [-1], waveletName: 'haar' }],
    ['wave2', { domainShape: [6, 10], waveletName: 'db2', level: 2 }],
    ['wave3', { domainShape: [4, 4, 4], dims: [-3, -2, -1], waveletName: 'db2', level: 1 }],
    ['wave4', { domainShape: [4, 6], dims: [0, 2], waveletName: 'sym2', level: 1 }],
    ['wave5', { waveletName: 'coif1', level: 1 }],
    ['wave6', { domainShape: [10], dims: [-1], waveletName: 'bior2.2', level: 1 }],
    ['wave7', { domainShape: [4, 2], waveletName: 'rbio1.3', level: 0 }],
    ['wave8', { domainShape: [16], dims: [-1], waveletName: 'db4', level: 2 }],
  ]
  for (const [name, options] of cases) {
    const op = new WaveletOp(options)
    const [x, y] = [ref[`${name}_x`], ref[`${name}_y`]]
    await assertClose(op.forward(x), y, 1e-4, 1e-4)
    if (`${name}_adjoint` in ref) {
      await assertClose(op.adjoint(y), ref[`${name}_adjoint`], 1e-4, 1e-4)
      await assertAdjoint(op, x.shape, y.shape)
      assert.equal(op.coefficientsShape!.reduce((total, shape) => total + m.sizeOf(shape), 0), y.shape[Math.min(...op.dims.map((d) => (d + x.rank) % x.rank))])
    }
  }
  assert.throws(() => new WaveletOp({ domainShape: [10], dims: [-1], waveletName: 'bior2.2', level: 1 }).adjoint(ref.wave6_y), /Biorthogonal/)
  assert.throws(() => new WaveletOp({ waveletName: 'coif1', level: 1 }).adjoint(ref.wave5_y), /domainShape/)
  assert.throws(() => new WaveletOp({ domainShape: [4, 4] }), /too small/)
  assert.throws(() => new WaveletOp({ domainShape: [5, 8], level: 0 }), /even/)
  assert.throws(() => new WaveletOp({ domainShape: [6], dims: [-1], waveletName: 'haar', level: 2 }).adjoint(m.zeros([8])), /Expected 7 coefficients/)
  assert.throws(() => new WaveletOp({ dims: [-1, 1], level: 1 }).forward(m.zeros([4, 8])), /unique/)
  assert.deepEqual(new WaveletOp({ domainShape: [6, 10], waveletName: 'db2', level: 2 }).coefficientsShape, [[3, 4], [3, 4], [3, 4], [3, 4], [4, 6], [4, 6], [4, 6]])
  // an orthogonal wavelet without boundary effects is an isometry with a left inverse
  const x = new m.Generator(3).randn([2, 8, 16, 4], 'complex64')
  for (const waveletName of ['haar', 'db4'] as const) {
    const op = new WaveletOp({ domainShape: [8, 16], dims: [1, 2], waveletName, level: waveletName === 'haar' ? 2 : 1 })
    const y = op.forward(x)
    await assertClose(y.norm(), x.norm(), 1e-4)
    await assertClose(op.adjoint(y), x, 1e-3, 1e-4)
  }
  assert.equal(m.operators.waveletNames.length, 106)
  assert.equal(m.operators.waveletFilters('dmey').decLo.length, 62)
})

test('filters match the Python package', async () => {
  const ref = loadFixture('conv')
  const x = ref.filter_x
  const ramp = m.tensor([1, 2, 3, 4])
  await assertClose(filters.filterSeparable(x, [ramp, ref.filter_kernel], [-1, -2], 'none'), ref.filter_none, 1e-4, 1e-4)
  await assertClose(filters.filterSeparable(x, [ramp], [1], 'circular'), ref.filter_circular, 1e-4, 1e-4)
  await assertClose(filters.gaussianFilter(x, [1.0, 0.5], [-1, -2], { padMode: 'reflect' }), ref.gaussian, 1e-4, 1e-4)
  await assertClose(filters.gaussianFilter(x, 0.7), ref.gaussian_all, 1e-4, 1e-4)
  await assertClose(filters.uniformFilter(x, [3, 4], [0, 2]), ref.uniform, 1e-4, 1e-4)
  await assertClose(filters.uniformFilter(x, 3, -1, { padValue: 1.5 }), ref.uniform_value, 1e-4, 1e-4)
  await assertClose(filters.uniformFilter(x, 11, -1, { padMode: 'replicate' }), ref.uniform_replicate, 1e-4, 1e-4)
  assert.throws(() => filters.gaussianFilter(x, [1, -1], [0, 1]), /positive/)
  await assertClose(filters.gaborFilters2d(3, [5, 4], 1.5, 0.2), ref.gabor, 1e-4, 1e-5)
  await assertClose(filters.dctFilters([2, 3]), ref.dct, 1e-4, 1e-5)
  await assertClose(filters.dctMatrix(3).div(Math.SQRT2), ref.dct.index([0, 3], 0), 1e-4, 1e-5)
  await assertClose(filters.fftFilters([2, 3]), ref.fft, 1e-4, 1e-5)
  await assertClose(filters.hannWindow(ref.coordinate, 3), ref.hann, 1e-4, 1e-5)
  await assertClose(filters.gaussianWindow(ref.coordinate, 1.5), ref.gaussian_window, 1e-4, 1e-5)
  const radial = filters.radialHannWindow([ref.coordinate.unsqueeze(1), ref.coordinate.unsqueeze(0)], [3, 2])
  await assertClose(radial, ref.radial_hann, 1e-4, 1e-5)
})

test('PCACompressionOp', async () => {
  const ref = loadFixture('conv')
  for (const centering of [true, false]) {
    const key = centering ? 'pca_True' : 'pca_False'
    const op = new PCACompressionOp(ref.pca_data, 3, { centering })
    const compressed = op.forward(ref.pca_x)
    assert.deepEqual([...op.compressionMatrix.shape], [2, 1, 3, 4])
    await assertClose(compressed.abs(), ref[`${key}_abs`], 1e-3, 1e-3)
    await assertClose(op.adjoint(compressed), ref[key], 1e-3, 1e-3)
    await assertAdjoint(op, [5, 2, 7, 4], [5, 2, 7, 3])
    // the varimax rotation stays in the principal subspace
    const rotated = new PCACompressionOp(ref.pca_data, 3, { centering, rotate: true })
    await assertClose(rotated.adjoint(rotated.forward(ref.pca_x)), ref[key], 1e-3, 1e-3)
    assert.throws(() => op.forward(ref.pca_x.index(0, 0)), /fully expanded/)
  }
})
