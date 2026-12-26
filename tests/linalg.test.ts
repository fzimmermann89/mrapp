import assert from 'node:assert/strict'
import { test } from 'node:test'
import * as m from '../src/index.ts'
import type { DType, Tensor } from '../src/index.ts'
import { assertClose, loadFixture, useGPU } from './helpers.ts'

useGPU()

const dtypes: DType[] = ['float32', 'complex64']
const identity = (n: number, like: Tensor): Tensor => m.eye(n, like.dtype).expand([...like.shape.slice(0, -2), n, n])
const assertOrthonormal = (q: Tensor, atol = 5e-6): Promise<void> => assertClose(q.adjoint().matmul(q), identity(q.shape.at(-1)!, q), 0, atol)
const sumSquares = (x: Tensor): Tensor => x.abs().square().sum()
const lowerMask = (n: number): Tensor => m.tensor(Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => j <= i)))

test('eigh matches torch, diagonalises and has orthonormal eigenvectors', async () => {
  const ref = loadFixture('linalg')
  for (const name of ['real', 'complex', 'repeated', 'large']) {
    const h = ref[`eigh_${name}`]
    const [values, vectors] = m.eigh(h)
    await assertClose(values, ref[`eigh_${name}_values`], 1e-5, 1e-5)
    await assertClose(h.matmul(vectors), vectors.mul(values.unsqueeze(-2)), 0, 2e-5)
    await assertOrthonormal(vectors)
  }
  const rng = new m.Generator(0)
  for (const dtype of dtypes) {
    for (const n of [1, 2, 3, 7, 24]) {
      const a = rng.randn([3, n, n], dtype)
      const h = a.add(a.adjoint())
      const [values, vectors] = m.eigh(h)
      assert.deepEqual([values.dtype, ...values.shape], ['float32', 3, n])
      await assertClose(h.matmul(vectors), vectors.mul(values.unsqueeze(-2)), 0, 2e-5)
      await assertOrthonormal(vectors)
      assert.ok(n === 1 || (await values.index('...', [1, null]).ge(values.index('...', [null, -1])).all().item()))
    }
  }
  // only the lower triangle is read, and the scale of the matrix does not matter
  const h = ref.eigh_complex
  const [values] = m.eigh(m.where(lowerMask(6), h, 7).mul(1e-18))
  await assertClose(values.mul(1e18), ref.eigh_complex_values, 1e-5, 1e-5)
  // elements whose squares or inverses leave the range of float32
  const [, vectors] = m.eigh(m.tensor([[1, 1e-39, 1e-30], [1e-39, 1e-39, 1e-39], [1e-30, 1e-39, 1e-39]]))
  await assertOrthonormal(vectors)
})

test('eigh of large matrices rotates pairs in parallel', async () => {
  const ref = loadFixture('linalg')
  let state = 1
  const congruential = (shape: number[]): Tensor => {
    const values = Float32Array.from({ length: 2 * m.sizeOf(shape) }, () => {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0
      return state / 2 ** 32 - 0.5
    })
    return m.tensor(values, { shape, dtype: 'complex64' })
  }
  // Gram matrix of low rank plus noise, as in ESPIRiT
  const calibration = congruential([300, 16]).matmul(congruential([16, 300])).add(congruential([300, 300]).mul(0.01))
  const gram = calibration.adjoint().matmul(calibration)
  const [values, vectors] = m.eigh(gram)
  const largest = await ref.eigh_gram_values.max().item()
  await assertClose(values, ref.eigh_gram_values, 1e-5, 2e-6 * largest)
  await assertClose(gram.matmul(vectors), vectors.mul(values.unsqueeze(-2)), 0, 5e-6 * largest)
  await assertOrthonormal(vectors)
  // odd size, batch and real matrices
  const rng = new m.Generator(3)
  for (const dtype of dtypes) {
    const a = rng.randn([2, 65, 65], dtype)
    const h = a.add(a.adjoint())
    const [w, v] = m.eigh(h)
    await assertClose(h.matmul(v), v.mul(w.unsqueeze(-2)), 0, 1e-4)
    await assertOrthonormal(v)
    assert.ok(await w.index('...', [1, null]).ge(w.index('...', [null, -1])).all().item())
  }
  await assertClose(m.grad((x) => m.eigh(x)[0].sum(), [gram])[0], m.eye(300, 'complex64'), 0, 1e-5)
})

test('svd, pinv, rank and matrix norms match torch', async () => {
  const ref = loadFixture('linalg')
  for (const name of ['tall', 'wide', 'gram', 'deficient', 'duplicated', 'gram_deficient', 'large']) {
    const a = ref[`svd_${name}`]
    const [u, s, vh] = m.svd(a)
    const k = Math.min(...a.shape.slice(-2))
    assert.deepEqual([...u.shape.slice(-2), ...s.shape.slice(-1), ...vh.shape.slice(-2)], [a.shape.at(-2), k, k, k, a.shape.at(-1)])
    await assertClose(s, ref[`svd_${name}_values`], 1e-5, 2e-5)
    await assertClose(u.mul(s.unsqueeze(-2)).matmul(vh), a, 0, 1e-5)
    await assertOrthonormal(vh.adjoint())
    await assertOrthonormal(u)
    await assertClose(m.svdvals(a), s)
    await assertClose(m.matrixRank(a), ref[`svd_${name}_rank`])
    const norms = [m.matrixNorm(a), m.matrixNorm(a, 2), m.matrixNorm(a, 'nuc')]
    await assertClose(m.stack(norms), ref[`svd_${name}_norms`], 1e-5, 1e-5)
    if (ref[`svd_${name}_pinv`]) await assertClose(m.pinv(a), ref[`svd_${name}_pinv`], 1e-4, 2e-5)
  }
  const rng = new m.Generator(1)
  const shapes = [[1, 1], [2, 1], [1, 3], [3, 3], [7, 5], [5, 9], [24, 24], [40, 24], [24, 33], [150, 20], [3, 14], [64, 64], [56, 80]]
  for (const dtype of dtypes) {
    for (const [rows, columns] of shapes) {
      const a = rng.randn([3, rows, columns], dtype)
      const [u, s, vh] = m.svd(a)
      await assertClose(u.mul(s.unsqueeze(-2)).matmul(vh), a, 0, 1e-5)
      await assertOrthonormal(u)
      await assertOrthonormal(vh.adjoint())
      assert.ok(s.shape[1] === 1 || (await s.index('...', [1, null]).le(s.index('...', [null, -1])).all().item()))
    }
    // rank 5 at a size that the GPU decomposes through eigenvectors: the other columns of U are orthonormal too
    const low = rng.randn([2, 64, 5], dtype).matmul(rng.randn([2, 5, 64], dtype)).mul(0.1)
    const [ul, sl, vl] = m.svd(low)
    await assertClose(ul.mul(sl.unsqueeze(-2)).matmul(vl), low, 0, 2e-5)
    await assertOrthonormal(ul, 2e-5)
    // many small matrices, matrices of zeros and tiny values
    const many = rng.randn([20, 30, 3, 2], dtype).mul(1e-15)
    const [u, s, vh] = m.svd(many)
    await assertClose(u.mul(s.unsqueeze(-2)).matmul(vh).mul(1e15), many.mul(1e15), 0, 1e-5)
    const [u0, s0, v0] = m.svd(m.zeros([2, 5, 3], dtype))
    await assertClose(s0, m.zeros([2, 3]))
    await assertOrthonormal(u0)
    await assertOrthonormal(v0.adjoint())
  }
})

test('solve, inv, det, cholesky, triangular solve, lstsq and qr match torch', async () => {
  const ref = loadFixture('linalg')
  const { a, b } = ref
  await assertClose(m.solve(a, b), ref.solve, 1e-4, 1e-5)
  await assertClose(m.solve(a.index(0), b), m.inv(a.index(0)).matmul(b), 1e-4, 1e-5)
  await assertClose(m.inv(a), ref.inv, 1e-4, 1e-5)
  await assertClose(m.det(a), ref.det, 1e-4, 1e-5)
  await assertClose(m.det(ref.a_real), ref.det_real, 1e-4, 1e-5)
  // singular matrices, with a column of zeros before the last one
  await assertClose(m.det(m.tensor([[[0, 0], [0, 0]], [[0, 1], [1, 0]], [[0, 0], [1, 2]]])), [0, -1, 0])
  const lower = m.cholesky(ref.positive)
  await assertClose(lower, ref.cholesky, 1e-4, 1e-5)
  await assertClose(m.solveTriangular(m.where(lowerMask(5), lower, 9), b, false), ref.triangular_lower, 1e-4, 1e-5)
  await assertClose(m.solveTriangular(lower.adjoint(), b, true), ref.triangular_upper, 1e-4, 1e-5)
  await assertClose(m.lstsq(ref.svd_tall, ref.tall_rhs), ref.lstsq_tall, 1e-4, 1e-5)
  await assertClose(m.lstsq(ref.svd_wide, ref.wide_rhs), ref.lstsq_wide, 1e-4, 1e-5)
  for (const name of ['tall', 'wide', 'duplicated']) {
    const x = ref[`svd_${name}`]
    const [q, r] = m.qr(x)
    await assertClose(q.matmul(r), x, 0, 1e-5)
    await assertOrthonormal(q)
    if (name === 'duplicated') continue
    await assertClose(q, ref[`qr_${name}_q`], 1e-4, 1e-5)
    await assertClose(r, ref[`qr_${name}_r`], 1e-4, 1e-5)
  }
  const rng = new m.Generator(2)
  for (const dtype of dtypes) {
    for (const n of [1, 2, 9, 24]) {
      const x = rng.randn([3, n, n], dtype)
      const rhs = rng.randn([3, n, 2], dtype)
      await assertClose(x.matmul(m.solve(x, rhs)), rhs, 0, 2e-4)
      const positive = x.matmul(x.adjoint()).add(m.eye(n))
      const factor = m.cholesky(positive)
      await assertClose(factor.matmul(factor.adjoint()), positive, 1e-5, 1e-5)
      const [q, r] = m.qr(rng.randn([3, n + 3, n], dtype))
      await assertOrthonormal(q)
      await assertClose(r, m.where(lowerMask(n).transpose(), r, 0))
    }
  }
})

test('matrixExp, cross, kron and diagonals', async () => {
  const ref = loadFixture('linalg')
  await assertClose(m.matrixExp(ref.e), ref.exp, 1e-4, 1e-5)
  await assertClose(m.matrixExp(ref.e_large), ref.exp_large, 1e-4, 1e-5)
  await assertClose(m.matrixExp(m.zeros([2, 3, 3])), m.eye(3).expand([2, 3, 3]))
  await assertClose(m.cross(ref.u, ref.v), ref.cross)
  await assertClose(m.cross(ref.u.transpose(), ref.v.transpose(), -2), ref.cross.transpose())
  await assertClose(m.kron(ref.k1, ref.k2), ref.kron)
  const x = m.arange(12).reshape([2, 2, 3])
  await assertClose(m.diagonal(x), [[0, 4], [6, 10]])
  await assertClose(m.diagEmbed(m.diagonal(x)), [[[0, 0], [0, 4]], [[6, 0], [0, 10]]])
  await assertClose(m.grad((t) => m.diagonal(t).mul(m.tensor([1, 2])).sum(), [x])[0], [[[1, 0, 0], [0, 2, 0]], [[1, 0, 0], [0, 2, 0]]])
})

test('gradients of solve, inv, det, matrixExp, eigh and solveTriangular match torch', async () => {
  const ref = loadFixture('linalg')
  const { a, b } = ref
  const [solveA, solveB] = m.grad((x, y) => sumSquares(m.solve(x, y)), [a, b])
  await assertClose(solveA, ref.grad_solve_a, 1e-3, 1e-4)
  await assertClose(solveB, ref.grad_solve_b, 1e-3, 1e-4)
  await assertClose(m.grad((x) => sumSquares(m.inv(x)), [a])[0], ref.grad_inv, 1e-3, 1e-4)
  await assertClose(m.grad((x) => sumSquares(m.det(x)), [a])[0], ref.grad_det, 1e-3, 1e-4)
  await assertClose(m.grad((x) => sumSquares(m.matrixExp(x)), [ref.e])[0], ref.grad_exp, 1e-3, 1e-4)
  const eighLoss = (x: Tensor): Tensor => {
    const [values, vectors] = m.eigh(x)
    return values.mul(ref.weights).sum().add(vectors.abs().square().mul(ref.mask).sum())
  }
  await assertClose(m.grad(eighLoss, [ref.eigh_complex.index(0)])[0], ref.grad_eigh, 1e-3, 1e-4)
  const [triangularA, triangularB] = m.grad((x, y) => sumSquares(m.solveTriangular(x, y, false)), [ref.cholesky, b])
  await assertClose(triangularA, ref.grad_triangular_a, 1e-3, 1e-4)
  await assertClose(triangularB, ref.grad_triangular_b, 1e-3, 1e-4)
})

test('size limits and the operator norm of an operator matrix', async () => {
  assert.throws(() => m.eigh(m.zeros([5000, 5000])), /too large/)
  assert.throws(() => m.svd(m.zeros([4100, 4200])), /too large/)
  assert.throws(() => m.qr(m.zeros([400, 400])), /too much work/)
  assert.throws(() => m.solve(m.zeros([3, 2]), m.zeros([3, 1])), /square/)
  const { IdentityOp, LinearOperatorMatrix } = m.operators
  const scaled = (factor: number): m.operators.LinearOperator => new IdentityOp().rmul(factor)
  const matrix = new LinearOperatorMatrix([[scaled(3), scaled(1)], [scaled(4), scaled(5)]])
  const x = new m.Generator(0).randn([3, 4], 'complex64')
  await assertClose(await matrix.operatorNorm([x, x]), [[6.96458]], 1e-4)
  await assert.rejects(matrix.operatorNorm([x]), /columns/)
})
