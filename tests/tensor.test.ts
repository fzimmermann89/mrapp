import assert from 'node:assert/strict'
import { test } from 'node:test'
import * as m from '../src/index.ts'
import { assertClose, backendOptions, c, useGPU } from './helpers.ts'

useGPU()

test('element-wise operations broadcast and promote', async () => {
  const a = m.tensor([[1, 2, 3], [4, 5, 6]])
  const b = m.tensor([10, 20, 30])
  await assertClose(a.add(b), [[11, 22, 33], [14, 25, 36]])
  await assertClose(a.mul(2).sub(1), [[1, 3, 5], [7, 9, 11]])
  await assertClose(a.transpose().add(m.tensor([[1], [2], [3]])), [[2, 5], [4, 7], [6, 9]])
  const z = m.tensor([c(1, 2), c(3, -1)])
  await assertClose(z.mul(c(0, 1)), [c(-2, 1), c(1, 3)])
  await assertClose(z.mul(z.conj()), [c(5), c(10)])
  await assertClose(z.abs(), [Math.sqrt(5), Math.sqrt(10)])
  await assertClose(z.div(z), [c(1), c(1)])
  await assertClose(z.exp().log(), z)
  await assertClose(z.sqrt().square(), z)
  await assertClose(a.add(z.index(0)), [[c(2, 2), c(3, 2), c(4, 2)], [c(5, 2), c(6, 2), c(7, 2)]])
  assert.equal(a.gt(2).dtype, 'bool')
  await assertClose(m.where(a.gt(2), a, 0), [[0, 0, 3], [4, 5, 6]])
  await assertClose(m.tensor([-2, 3]).pow(3), [-8, 27])
  await assertClose(m.tensor([0.5, -1]).erf(), [0.5204999, -0.8427008])
  // complex division where the square of the divisor leaves the range of float32
  const extreme = m.tensor([c(1e20, 1e20), c(3e-21, -4e-21)])
  await assertClose(extreme.div(extreme), [c(1), c(1)])
  await assertClose(extreme.index(1).reciprocal().mul(1e-20), c(1.2, 1.6))
  // an omitted bound keeps integers, and complex numbers have no order
  const integers = m.tensor(Int32Array.from([-1, 2, 7]))
  assert.deepEqual([integers.clamp(0).dtype, integers.clamp(undefined, 3).dtype, integers.clamp(0, 3).dtype], ['int32', 'int32', 'int32'])
  await assertClose(integers.clamp(0), m.tensor(Int32Array.from([0, 2, 7])))
  for (const ordered of [() => z.maximum(z), () => z.minimum(z), () => z.clamp(0, 1), () => z.atan2(z)]) assert.throws(ordered, /complex/)
  // a NaN stays one, as in PyTorch
  const nan = m.tensor([NaN, -1, 2])
  assert.deepEqual([...(await nan.clamp(0, 1).data()), ...(await nan.maximum(0).data()), ...(await nan.minimum(nan.flip(0)).data()), ...(await nan.relu().data())], [NaN, 0, 1, NaN, 0, 2, NaN, -1, NaN, NaN, 0, 2])
  // integers beyond 2^24, which float32 does not hold: scalars, a written value and division rounded down
  const large = m.tensor(Int32Array.from([100000001, -7, 7]))
  const [divisor, modulus] = [m.tensor(Int32Array.from([1, 2, -2])), m.tensor(Int32Array.from([100000000, 3, -3]))]
  assert.deepEqual([...(await large.add(16777217).data()), ...(await large.clamp(0, 2147483647).data())], [116777218, 16777210, 16777224, 100000001, 0, 7])
  assert.deepEqual([...(await large.floorDivide(divisor).data()), ...(await large.remainder(modulus).data())], [100000001, -4, -4, 1, 2, -2])
  assert.deepEqual([...(await m.filled([2], 16777217, 'int32').data())], [16777217, 16777217])
  // kernels with two and three buffers in one pass, the last writing the buffer that the first one has returned
  const first = a.add(b)
  first.dispose()
  const [second, third] = [m.arange(40).neg(), a.mul(b)]
  assert.equal(third.storage.buffer, first.storage.buffer)
  await assertClose(third, [[10, 40, 90], [40, 100, 180]])
  await assertClose(second.index([6, 8]), [-6, -7])
})

test('views and indexing', async () => {
  const x = m.arange(24).reshape([2, 3, 4])
  assert.equal(m.tensor([]).dtype, 'float32')
  const converted = m.tensor(x, { dtype: 'int32', shape: [6, 4] })
  assert.deepEqual([converted.dtype, converted.shape, m.tensor(x) === x], ['int32', [6, 4], true])
  assert.throws(() => x.reshape([-2, -12]), /Cannot reshape/)
  await assertClose(x.index(1, [1, null], [null, null, 2]), [[16, 18], [20, 22]])
  await assertClose(x.index('...', -1), [[3, 7, 11], [15, 19, 23]])
  await assertClose(x.index(0, 0, [null, null, -1]), [3, 2, 1, 0])
  await assertClose(x.permute([2, 0, 1]).index(1), [[1, 5, 9], [13, 17, 21]])
  await assertClose(x.flip([0, 2]).index(0, 0), [15, 14, 13, 12])
  await assertClose(x.index(0, [null, 2], [null, 2]).pad([[1, 0], [0, 1]]), [[0, 0, 0], [0, 1, 0], [4, 5, 0]])
  await assertClose(x.index(0, 0).roll(1, 0), [3, 0, 1, 2])
  await assertClose(m.arange(5).fftshift([0]), [3, 4, 0, 1, 2])
  await assertClose(m.arange(5).fftshift([0]).ifftshift([0]), m.arange(5))
  await assertClose(m.cat([x.index(0, 0), x.index(1, 2)]), [0, 1, 2, 3, 20, 21, 22, 23])
  await assertClose(m.stack([x.index(0, 0, [0, 2]), x.index(1, 2, [0, 2])], 1), [[0, 20], [1, 21]])
  // positions and masks: one dimension, pairs of neighbouring and of separated dimensions
  await assertClose(x.index(0, '...', Int32Array.of(-1, 0)), [[3, 0], [7, 4], [11, 8]])
  await assertClose(x.index(1, Int32Array.of(0, 2), Int32Array.of(1, 3)), [13, 23])
  assert.deepEqual(x.index(null, Int32Array.of(0, 2), Int32Array.of(1, 3)).shape, [2, 2])
  await assertClose(x.index(Int32Array.of(1, 0), [0, 2], Int32Array.of(2)), [[14, 18], [2, 6]])
  await assertClose(x.index(0, await m.hostMask(x.index(0).gt(8))), [9, 10, 11])
  assert.deepEqual(x.index(null, m.tensor([[0, 1], [2, 0]], { dtype: 'int32' })).shape, [2, 2, 2, 4])
  const [picked] = m.grad((t) => t.index(1, Int32Array.of(0, 0), Int32Array.of(1, 1)).sum(), [x])
  await assertClose(picked.index(1, 0), [0, 2, 0, 0])
  assert.throws(() => x.index(Int32Array.of(2)), /out of range/)
  assert.throws(() => x.index(Int32Array.of(0, 1), Int32Array.of(0, 1, 2)), /paired/)
  await assertClose(x.indexSelect(2, [3, 0]).index(0), [[3, 0], [7, 4], [11, 8]])
  await assertClose(m.arange(4).indexAdd(0, [1, 1, 0, 1], 3), [2, 4, 0])
  await assertClose(x.permute([2, 1, 0]).indexAdd(0, [1, 1, 0, 1], 2).index(null, 0, 1), [14, 40])
  await assertClose(m.embed(m.tensor([1, 2]), [2, 5], 1, [4, null, -3]), [[0, 0, 0, 0, 0], [0, 2, 0, 0, 1]])
  await assertClose(x.index(0, 0).rsub(1), [1, 0, -1, -2])
  assert.deepEqual(m.zeros([2, 1, 3]).squeeze().unsqueeze(0).shape, [1, 2, 3])
  await assertClose(m.tensor([c(1, 2), c(3, 4)]).flip(0).viewAsReal(), [[3, 4], [1, 2]])
  await assertClose(x.reshape([12, 2]).flip(0).viewAsComplex().index([0, 2]), [c(22, 23), c(20, 21)])
  await assertClose(x.index(0).cumsum(0).index(-1), [12, 15, 18, 21])
  await assertClose(m.arange(2000).reshape([2, 1000]).cumsum(1).index(null, [997, 1000, 2]), [[497503, 499500], [1495503, 1499500]])
  // a reshape that has to copy does not keep the host values of the indices
  const order = m.tensor(Int32Array.from([0, 1, 2, 3, 4, 5]), { shape: [2, 3] })
  assert.deepEqual([order.reshape([6]).host, order.transpose().reshape([6]).host], [order.host, undefined])
  // values that are being read outlive their tensor, whose memory is not reused before
  const pending = m.arange(4).add(1)
  const values = pending.data()
  pending.dispose()
  m.arange(4).neg().dispose()
  assert.deepEqual([...(await values)], [1, 2, 3, 4])
})

test('reductions and contractions', async () => {
  await assertClose(m.zeros([0, 3]).sum(0), [0, 0, 0])
  await assertClose(m.arange(1000).reshape([4, 250]).max(1), [249, 499, 749, 999])
  const x = m.arange(24).reshape([2, 3, 4])
  await assertClose(x.sum(), 276)
  await assertClose(x.sum([0, 2]), [60, 92, 124])
  await assertClose(x.mean(1, true).index(0), [[4, 5, 6, 7]])
  await assertClose(x.max(2), [[3, 7, 11], [15, 19, 23]])
  // the extreme values are found on both backends
  const infinite = m.tensor([[-Infinity, -Infinity], [Infinity, Infinity]])
  assert.deepEqual([...(await infinite.max(1).data()), ...(await infinite.min(1).data())], [-Infinity, Infinity, -Infinity, Infinity])
  assert.equal(await m.tensor(Int32Array.from([-2147483648, -2147483648])).max().item(), -2147483648)
  await assertClose(x.argmax(1).cast('float32'), [[2, 2, 2, 2], [2, 2, 2, 2]])
  // a NaN is the largest and the smallest value, as in PyTorch, and nothing gives the neutral element
  const nan = m.tensor([[1, NaN, 3, 4, 5], [1, 2, 3, 4, 5]])
  assert.deepEqual([...(await nan.max(1).data()), ...(await nan.min(1).data()), ...(await nan.max(0).data())], [NaN, 5, NaN, 1, 1, NaN, 3, 4, 5])
  assert.deepEqual([...(await nan.argmax(1).data()), ...(await nan.argmin(1).data()), await nan.min().item()], [1, 4, 1, 0, NaN])
  assert.deepEqual([...(await m.zeros([1, 0]).max(1).data()), ...(await m.zeros([1, 0]).min(1).data()), ...(await m.zeros([1, 0], 'int32').max(1).data())], [-Infinity, Infinity, -2147483648])
  const none = m.zeros([2, 0], 'bool')
  assert.deepEqual([...(await none.any(1).data()), ...(await none.all(1).data()), await none.any().item(), await none.all().item()], [0, 0, 1, 1, 0, 1])
  await assertClose(m.tensor([3, 4]).norm(), 5)
  const big = m.ones([3000, 1000])
  await assertClose(big.sum(), 3e6)
  await assertClose(big.sum(1).index([0, 2]), [1000, 1000])
  // long sums of few columns stay accurate
  await assertClose(m.full([2e6, 2], 0.1).sum(0), [2e5, 2e5], 1e-4)
  await assertClose(m.zeros([2, 3, 0]).matmul(m.zeros([2, 0, 2])).add(1), m.ones([2, 3, 2]))
  assert.deepEqual([...(await m.tensor([c(0, 1), c(0)]).any(0).data()), ...(await m.arange(2 ** 24, 2 ** 24 + 2, 1, 'int32').data())], [1, 2 ** 24, 2 ** 24 + 1])
  const a = m.tensor([[1, 2], [3, 4]])
  const b = m.tensor([[0, 1], [1, 0]])
  await assertClose(a.matmul(b), [[2, 1], [4, 3]])
  await assertClose(m.einsum('ij,jk->ik', a, b), [[2, 1], [4, 3]])
  await assertClose(m.einsum('ii->', a), 5)
  await assertClose(m.einsum('row col, col -> row', a, m.tensor([1, 1])), [3, 7])
  await assertClose(m.einsum('...i,...i->...', x, x).index(0), [14, 126, 366])
  const z = m.tensor([c(0, 1), c(1, 1)])
  await assertClose(z.vdot(z), c(3))
  // matrix products in tiles of the GPU, with leading dimensions, strides and edges that are not multiples of a tile
  const rng = new m.Generator(0)
  const [p, q] = [rng.randn([2, 70, 45], 'complex64').flip([2]), rng.randn([37, 2, 90]).permute([1, 2, 0]).index(null, [0, null, 2])]
  await assertClose(p.matmul(q), p.unsqueeze(-1).mul(q.unsqueeze(-3)).sum(-2), 1e-3, 1e-4)
  await assertClose(m.einsum('b i x y, k x y -> b k i', p.reshape([2, 70, 9, 5]), q.index(0).reshape([9, 5, 37]).permute([2, 0, 1])), p.matmul(q.index(0)).transpose(1, 2), 1e-3, 1e-4)
})

test('fft matches the discrete Fourier transform for all kinds of lengths', async () => {
  const rng = new m.Generator(1)
  for (const n of [1, 2, 8, 12, 15, 30, 64, 17, 34, 97, 100, 128, 257, 320, 1001, 2048]) {
    const x = rng.randn([3, n], 'complex64')
    const k = m.arange(n)
    const kernel = m.polar(1, k.unsqueeze(1).mul(k).remainder(n).mul((-2 * Math.PI) / n))
    await assertClose(x.fft(), m.einsum("bn,kn->bk", x, kernel), 1e-3, 1e-3)
    await assertClose(x.fft().ifft(), x, 1e-3, 1e-4)
    await assertClose(x.fft(-1, 'ortho', true), x.ifftshift([1]).fft(-1, 'ortho').fftshift([1]), 1e-3, 1e-4)
    await assertClose(x.ifft(-1, 'ortho', true), x.ifftshift([1]).ifft(-1, 'ortho').fftshift([1]), 1e-3, 1e-4)
  }
  const y = rng.randn([4, 6, 10], 'complex64')
  await assertClose(y.fft([0, 2], 'ortho').ifft([2, 0], 'ortho'), y, 1e-3, 1e-4)
  await assertClose(y.fft([0, 1, 2], 'ortho').norm(), y.norm())
  assert.throws(() => m.zeros([3, 0]).fft(), /empty/)
  // real input, leading dimensions and a view that is not contiguous
  await assertClose(y.real().fft([0, 1], 'forward', true), y.real().permute([2, 0, 1]).fft([1, 2], 'forward', true).permute([1, 2, 0]), 1e-3, 1e-4)
})

test('gradients', async () => {
  const x = m.tensor([0.5, -1.5, 2])
  await assertClose(m.grad((t) => t.square().sum(), [x])[0], [1, -3, 4])
  await assertClose(m.grad((t) => t.sin().mul(t).sum(), [x])[0], x.cos().mul(x).add(x.sin()))
  await assertClose(m.grad((t) => t.index([1, null]).exp().mean(), [x])[0], [0, Math.exp(-1.5) / 2, Math.exp(2) / 2])
  const z = m.tensor([c(1, 2), c(-1, 0.5)])
  await assertClose(m.grad((t) => t.abs().square().sum(), [z])[0], z.mul(2))
  await assertClose(m.grad((t) => t.mul(c(1, 1)).div(z.add(1)).exp().log().abs().square().sum(), [z])[0], z.mul(4).div(z.add(1).abs().square()))
  await assertClose(m.grad((t) => m.grad((u) => u.mul(u).abs().square().sum(), [t], true)[0].abs().square().sum(), [z])[0], z.mul(z.abs().pow(4)).mul(96), 1e-3)
  await assertClose(m.grad((t) => t.fft(-1, 'ortho').abs().square().sum(), [z])[0], z.mul(2))
  const a = m.tensor([[1, 2], [3, 4]])
  await assertClose(m.grad((t) => t.matmul(t).sum(), [a])[0], [[7, 11], [9, 13]])
  await assertClose(m.grad((t) => m.cat([t, t.mul(2)]).roll(1, 0).mul(m.arange(6)).sum(), [x])[0], [9, 12, 3])
  // second derivative through createGraph
  const second = m.grad((t) => m.grad((u) => u.pow(3).sum(), [t], true)[0].sum(), [x])[0]
  await assertClose(second, x.mul(6))
  // operands of an einsum that broadcast
  const [column] = m.grad((t) => m.einsum('ij,j->i', t, x).sum(), [m.ones([2, 1])])
  await assertClose(column, [[1], [1]])
  const indices = m.tensor(Int32Array.from([2, 0, -2, 1]), { shape: [2, 2] })
  const taken = (t: m.Tensor): m.Tensor => t.takeAlongDim(indices, 1).mul(m.tensor([[1, 2], [3, 4]])).sum()
  await assertClose(m.grad(taken, [m.tensor([[1, 2, 3], [4, 5, 6]])])[0], [[2, 0, 1], [0, 7, 0]])
  // indices computed on the device have no host copy for the sum by target
  const computed = m.tensor(Int32Array.from([3, 1, 1])).sub(1)
  await assertClose(m.grad((t) => t.indexSelect(0, computed).mul(m.tensor([1, 2, 3])).sum(), [x])[0], [5, 0, 1])
  await assertClose(m.grad((t) => t.indexSelect(1, computed.index([0, 1])).sum(), [m.ones([2, 3])])[0], [[0, 0, 1], [0, 0, 1]])
  // as PyTorch: the product of the other elements also at zeros, and ties share the gradient of an extremum
  await assertClose(m.grad((t) => t.prod(), [m.tensor([0, 2, 3])])[0], [6, 0, 0])
  await assertClose(m.grad((t) => t.prod(1).sum(), [m.tensor([[0, 0, 3], [1, 2, 3]])])[0], [[0, 0, 0], [6, 3, 2]])
  await assertClose(m.grad((t) => t.max().add(t.min(0)), [m.tensor([2, 2, 1])])[0], [0.5, 0.5, 1])
  const [, tangent] = m.jvp((t) => t.square().mul(c(0, 1)), [x], [m.tensor([1, 0, 2])])
  await assertClose(tangent[0], [c(0, 1), c(0), c(0, 8)])
})

test('tidy disposes intermediates but keeps results', async () => {
  const kept = m.tidy(() => {
    const t = m.arange(4).add(1)
    return t.mul(t)
  })
  await assertClose(kept, [1, 4, 9, 16])
  let inner: m.Tensor | undefined
  m.tidy(() => void (inner = m.arange(3).add(1)))
  assert.equal(inner!.disposed, true)
  // of a recorded graph only the tensors are kept that the reverse pass reads
  const x = m.tensor([0.5, -1.5])
  x.requiresGrad = true
  const [product, exponential] = [x.mul(x), x.exp()]
  const y = m.tidy(() => {
    inner = product.add(1)
    return inner.exp().mul(exponential.index(0)).sum()
  })
  assert.deepEqual([inner!.disposed, product.disposed, exponential.disposed], [true, false, false])
  const expected = x.detach().mul(2).mul(x.detach().square().add(1).exp()).mul(Math.exp(0.5))
  await assertClose(m.backward([y], [x], [m.ones([])])[0]!.sub(m.tensor([1, 0]).mul(y.detach())), expected)
  // outside of `tidy` the reverse pass leaves nothing but its result
  const seed = m.tensor([1, 1])
  m.backward([product], [x], [seed])[0]!.dispose()
  seed.dispose()
  assert.equal(seed.storage.refs, 0)
  // results are found however deep they are nested, and kept tensors are left alone
  let cached: m.Tensor | undefined
  const deep = m.tidy(() => {
    cached = m.keep(m.ones([2]))
    return { a: [{ b: new Map([['c', { d: { e: { f: [[m.ones([2])]] } } }]]) }] }
  })
  assert.deepEqual([deep.a[0].b.get('c')!.d.e.f[0][0].disposed, cached!.disposed], [false, false])
  assert.throws(() => m.tidy(async () => m.ones([2])), /tidyAsync/)
})

test('tidyAsync owns only its own tensors while other code runs', async () => {
  const turn = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 1))
  const created: m.Tensor[] = []
  const work = (value: number): Promise<m.Tensor> =>
    m.tidyAsync(async (own) => {
      const start = own(() => m.full([4], value).add(1))
      await turn()
      const scale = own(await m.tidyAsync(async () => m.tensor(2)))
      await turn()
      created.push(start, scale)
      return own(() => start.mul(scale).sum())
    })
  // a tensor made by other code between the turns of the two calls
  const foreign = turn().then(() => m.ones([3]).mul(5))
  const [first, second, other] = await Promise.all([work(1), work(2), foreign])
  assert.deepEqual([await first.item(), await second.item(), other.disposed], [16, 24, false])
  assert.deepEqual(created.map((tensor) => tensor.disposed), [true, true, true, true])
  await assertClose(other, [5, 5, 5])
  assert.equal(await m.item(() => m.arange(4).sum()), 6)
  const failing = m.tidyAsync(async (own) => {
    created.push(own(() => m.ones([1])))
    throw new Error('stop')
  })
  await assert.rejects(failing, /stop/)
  assert.equal(created.at(-1)!.disposed, true)
})

test('caches of tensors do not outlive the backend', async () => {
  const families = async (): Promise<number[]> => {
    const x = m.arange(34).reshape([2, 17])
    const results = [
      x.fft().abs(),
      x.index(null, [0, 16]).fft().abs(),
      x.indexSelect(1, [3, 0, 3]).indexAdd(1, [1, 1, 0], 2),
      m.interpolate(x, [5], [-1], 'linear'),
      m.full([2], 3).add(m.zeros([2])),
      new m.operators.FiniteDifferenceOp([-1], 'forward').forward(x),
    ]
    return (await Promise.all(results.map((result) => result.data()))).flatMap((values) => Array.from(values))
  }
  const expected = await families()
  const sessions: number[][] = []
  let stale: m.Tensor | undefined
  // the other backend, and both ways of the CPU backend to run its kernels
  const first = m.backend.backend()
  for (const options of [{ backend: first === 'gpu' ? 'cpu' : 'gpu' }, { backend: 'cpu', threads: 0 }, { backend: 'cpu', threads: 2 }, backendOptions()] as const) {
    m.destroy()
    await m.init(options)
    // a tensor of an earlier session is released without its memory entering the pool of this one
    const pooled = m.backend.statistics().pooledBytes
    stale?.dispose()
    assert.equal(m.backend.statistics().pooledBytes, pooled)
    stale = m.ones([64]).add(1)
    sessions.push(await families())
  }
  // memory that a queued kernel of the threads still reads is not handed out for host data, also if the pool keeps nothing
  m.destroy()
  await m.init({ backend: 'cpu', threads: 2, poolLimit: 0 })
  const [hole, large, values] = [m.ones([16]).copy(), m.ones([1e7]).copy(), new Float32Array(1e7).fill(-7)]
  await m.backend.sync()
  hole.dispose()
  const total = large.sum()
  large.dispose()
  const data = m.tensor(values)
  assert.notEqual((data.storage.buffer as m.backend.Block).pointer, (large.storage.buffer as m.backend.Block).pointer)
  assert.equal(await total.item(), 1e7)
  m.destroy()
  // the limit of the pool does not outlive the backend either
  await m.init(backendOptions())
  m.ones([64]).add(1).dispose()
  assert.ok(m.backend.statistics().pooledBytes > 0)
  for (const values of sessions) values.forEach((value, i) => assert.ok(Math.abs(value - expected[i]) <= 1e-3 * (1 + Math.abs(expected[i])), `element ${i}`))
})
