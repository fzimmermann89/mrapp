import assert from 'node:assert/strict'
import { test } from 'node:test'
import * as m from '../src/index.ts'
import { assertAdjoint, assertClose, loadFixture, useGPU } from './helpers.ts'

const { FastFourierOp, SensitivityOp, IdentityOp, ZeroOp, LinearOperatorMatrix, GaussianSplatOp, GaussianSplatKSpaceOp } = m.operators

useGPU()

test('acquisition operator and cg match the Python package', async () => {
  const ref = loadFixture('operators')
  const fft = new FastFourierOp({ dims: [-2, -1], reconMatrix: [6, 8], encodingMatrix: [8, 9] })
  const acquisition = fft.compose(new SensitivityOp(ref.csm))
  const kspace = acquisition.forward(ref.img)
  await assertClose(kspace, ref.kspace, 1e-3, 1e-4)
  await assertClose(acquisition.H.forward(kspace), ref.adjoint, 1e-3, 1e-4)
  await assertAdjoint(acquisition, [2, 1, 2, 6, 8], [2, 3, 2, 8, 9])
  const solution = await m.algorithms.cg(acquisition.gram.add(0.1), ref.adjoint, { maxIterations: 5, tolerance: 0 })
  await assertClose(solution, ref.solution, 1e-2, 1e-3)
})

test('operator algebra', async () => {
  const x = new m.Generator(0).randn([3, 4], 'complex64')
  const a = new IdentityOp().rmul(m.complex(0, 2))
  await assertClose(a.forward(x), x.mul(m.complex(0, 2)))
  await assertClose(a.H.forward(x), x.mul(m.complex(0, -2)))
  await assertClose(a.gram.forward(x), x.mul(4))
  await assertClose(a.add(a).sub(1).forward(x), x.mul(m.complex(-1, 4)))
  assert.ok(a.compose(new ZeroOp()) instanceof ZeroOp)
  assert.equal(a.compose(new IdentityOp()), a)
  // one output after an operator with a list of outputs, and sums only of operators with as many outputs
  const magnitude = new m.operators.MagnitudeOp()
  await assertClose(new IdentityOp().compose(magnitude).forward(x), x.abs())
  await assertClose(magnitude.sub(1).forward(x, x)[1], x.abs().sub(x))
  assert.throws(() => new m.operators.functionals.L2NormSquared().hstack(new m.operators.functionals.L2NormSquared()).add(2).forward(x, x), /same number of outputs/)
  const column = a.vstack(new IdentityOp())
  await assertClose(a.sub(LinearOperatorMatrix.fromDiagonal(a)).forward(x)[0], x.mul(0))
  // products with zero operators are left out of a matrix product
  assert.ok(column.H.compose(new ZeroOp().vstack(new ZeroOp())).operators[0][0] instanceof ZeroOp)
  const matrix = a.hstack(new IdentityOp()).vstack(LinearOperatorMatrix.fromDiagonal(a, a).select([0]))
  assert.deepEqual(matrix.shape, [2, 2])
  const [y0, y1] = matrix.forward(x, x)
  await assertClose(y0, x.mul(m.complex(1, 2)))
  await assertClose(y1, x.mul(m.complex(0, 2)))
  await assertClose(matrix.gram.forward(x, x)[1], matrix.H.forward(...matrix.forward(x, x))[1])
  await assertClose(await a.operatorNorm(x), [[2]], 1e-3)
  // gradients go through the adjoint
  await assertClose(m.grad((t) => a.forward(t).abs().square().sum(), [x])[0], x.mul(8))
  // also if the operator returns its input
  const same = new m.operators.DownSamplingOp(-1, [4], [4])
  await assertClose(m.grad((t) => same.forward(t.mul(3)).real().sum(), [x])[0], m.full([3, 4], 3).cast('complex64'))
})

test('Gaussian blobs in image space and k-space match the Python package', async () => {
  const ref = loadFixture('operators')
  const matrix = new m.data.SpatialDimension(1, 6, 8)
  const traj = { kz: m.zeros([1, 1, 1, 1, 1]), ky: ref.ky, kx: ref.kx }
  await assertClose(new GaussianSplatOp(matrix).forward(ref.coefficients, ref.centers, ref.sigma), ref.splat, 1e-3, 1e-5)
  await assertClose(new GaussianSplatKSpaceOp(matrix, traj).forward(ref.coefficients, ref.centers, ref.sigma), ref.splat_k, 1e-3, 1e-5)
  const matrix3 = new m.data.SpatialDimension(4, 6, 8)
  const coefficients = ref.coefficients.select(0, 0).narrow(0, 0, 2)
  await assertClose(new GaussianSplatOp(matrix3).forward(coefficients, ref.centers3, ref.sigma3), ref.splat3, 1e-3, 1e-5)
  const kspace = new GaussianSplatKSpaceOp(matrix3, { ...traj, kz: ref.kz3 })
  await assertClose(kspace.forward(coefficients, ref.centers3, ref.sigma3), ref.splat3_k, 1e-3, 1e-5)
  assert.throws(() => new GaussianSplatKSpaceOp(matrix, { ...traj, kz: ref.kz3 }), /separable/)
})
