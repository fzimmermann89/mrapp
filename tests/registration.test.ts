import assert from 'node:assert/strict'
import { test } from 'node:test'
import * as m from '../src/index.ts'
import { assertClose, c, loadFixture, useGPU } from './helpers.ts'

const { affineRegistration, correlationRegistration, registerImages, splineRegistration } = m.algorithms
const { SpatialDimension } = m.data

useGPU()

/** Sum of Gaussians `amplitude * exp(-sum_d scale_d (r_d - center_d)^2 / width)` on a grid from -1 to 1, shifted by voxels. */
function gaussians(shape: number[], shift: number[], blobs: [amplitude: number, width: number, centers: number[], scales: number[]][]): m.Tensor {
  const axes = shape.map((n, d) => m.linspace(-1, 1, n).add((shift[d] * 2) / (n - 1)))
  const grid = m.meshgrid(...axes)
  const terms = blobs.map(([amplitude, width, centers, scales]) => {
    const exponent = grid.map((r, d) => r.sub(centers[d]).square().mul(-scales[d] / width)).reduce((a, b) => a.add(b))
    return exponent.exp().mul(amplitude)
  })
  return terms.reduce((a, b) => a.add(b)).reshape([1, 1, ...(shape.length === 2 ? [1] : []), ...shape])
}

/** Three smooth blobs of shape `(1, 1, 1, y, x)`, evaluated at positions shifted by the given number of voxels. */
const blobs = (nY: number, nX: number, shiftY = 0, shiftX = 0): m.Tensor =>
  gaussians([nY, nX], [shiftY, shiftX], [
    [1, 1, [-0.3, -0.2], [1 / 0.07, 1 / 0.11]],
    [0.8, 1, [0.25, 0.3], [1 / 0.05, 1 / 0.06]],
    [0.5, 1, [-0.1, 0.4], [1 / 0.03, 1 / 0.04]],
  ])

const blob3d = (shift = [0, 0, 0]): m.Tensor =>
  gaussians([12, 14, 16], shift, [
    [1, 0.08, [-0.25, 0.1, -0.15], [1, 2, 3]],
    [0.8, 0.05, [0.3, -0.25, 0.2], [2, 1, 2]],
  ])

const zyx = (shift: m.data.SpatialDimension<m.Tensor>): m.Tensor => m.stack(shift.zyx, -1)

/** Mean displacement (y, x) in the central half of the image. */
function centerDisplacement(operator: m.operators.GridSamplingOp): m.Tensor {
  const displacement = operator.toDisplacement()
  const [nY, nX] = displacement.shape.slice(-2)
  return displacement.index(0, null, [nY >> 2, -(nY >> 2)], [nX >> 2, -(nX >> 2)]).mean([-2, -1])
}

const meanError = (a: m.Tensor, b: m.Tensor): Promise<number> => a.sub(b).abs().mean().item()

test('correlationRegistration finds shifts in 2D, with masks and in 3D', async () => {
  const ref = loadFixture('registration')
  const [fixed, moving] = [blobs(33, 35), blobs(33, 35, 2.5, -4)]
  const shift = zyx(await correlationRegistration(fixed, moving))
  await assertClose(shift, ref.correlation_2d, 0, 0.02)
  await assertClose(shift, [[0, 2.5, -4]], 0, 0.05)

  const allowed = Float32Array.from({ length: 33 * 35 }, (_, i) => Number(i >= 16 * 35 && i % 35 >= 11 && i % 35 < 24))
  const searchMask = m.tensor(allowed, { shape: [1, 1, 1, 33, 35] }).cast('bool')
  const mask = m.ones([1, 1, 1, 25, 27]).pad([[0, 0], [0, 0], [0, 0], [4, 4], [4, 4]])
  const factor = m.tensor([c(1, 0.5), c(0.3, -1)]).reshape([2, 1, 1, 1])
  const masked = zyx(await correlationRegistration(fixed.mul(factor), moving.mul(factor), { mask, searchMask }))
  await assertClose(masked, ref.correlation_masked, 0, 0.02)

  await assertClose(zyx(await correlationRegistration(blob3d(), blob3d([-1, 2, -1.5]))), ref.correlation_3d, 0, 0.02)
  // a search mask that excludes the true shift
  const positive = m.ones([1, 1, 1, 33, 18]).pad([[0, 0], [0, 0], [0, 0], [0, 0], [17, 0]]).cast('bool')
  const forbidden = zyx(await correlationRegistration(fixed, moving, { searchMask: positive }))
  assert.ok((await forbidden.select(-1, 2).item()) >= 0)
  await assert.rejects(correlationRegistration(fixed, moving, { searchMask: m.zeros([1, 1, 1, 3, 3]).cast('bool') }), /No finite/)
})

test('affineRegistration and splineRegistration recover a translation', async () => {
  const ref = loadFixture('registration')
  let [fixed, moving] = [blobs(32, 32, 1.5, -1), blobs(32, 32)]
  const affine = await affineRegistration(fixed, moving, { windowSize: 9, maxIterations: 30 })
  await assertClose(centerDisplacement(affine), ref.affine, 0, 0.05)
  await assertClose(centerDisplacement(affine), [1.5, -1], 0, 0.15)
  assert.ok((await meanError(affine.forward(moving), fixed)) < 0.1 * (await meanError(moving, fixed)))

  ;[fixed, moving] = [blobs(48, 48, 2.1, -1.3), blobs(48, 48)]
  const spline = await splineRegistration(fixed, moving, {
    downsamplingFactor: 2,
    windowSize: 11,
    controlPointSpacing: new SpatialDimension(12, 12, 12),
    regularizationWeight: 0.001,
    maxIterations: 40,
  })
  await assertClose(centerDisplacement(spline), ref.spline, 0, 0.1)
  await assertClose(centerDisplacement(spline), [2.1, -1.3], 0, 0.2)
  assert.ok((await meanError(spline.forward(moving), fixed)) < 0.2 * (await meanError(moving, fixed)))
  // a thin volume keeps enough slices for a 3D affine transformation
  const thin = blobs(16, 16).expand([1, 1, 3, 16, 16])
  assert.deepEqual((await affineRegistration(thin, thin, { downsamplingFactor: 4, maxIterations: 2 })).grid.shape, [1, 3, 16, 16, 3])
})

test('registerImages combines the affine and the spline levels', async () => {
  const ref = loadFixture('registration')
  const [fixed, moving] = [blobs(48, 48, 2.1, -1.3), blobs(48, 48)]
  const operator = await registerImages(fixed, moving, {
    splineDownsamplingFactors: [2, 1],
    splineWindowSizes: [11, 9],
    splineControlPointSpacings: [new SpatialDimension(16, 16, 16), new SpatialDimension(12, 12, 12)],
    splineRegularizationWeights: [0.01, 0.001],
    affineDownsamplingFactor: 2,
    affineWindowSize: 9,
    splineMaxIterations: 20,
  })
  await assertClose(centerDisplacement(operator), ref.multi_level, 0, 0.3)
  const moved = operator.forward(moving)
  assert.deepEqual(moved.shape, fixed.shape)
  assert.ok((await meanError(moved, fixed)) < 0.3 * (await meanError(moving, fixed)))
  await assert.rejects(registerImages(fixed, moving, { splineWindowSizes: [3] }), /same length/)

  // 3D volumes with a weight
  const [volume, shifted] = [blob3d(), blob3d([0.5, -0.8, 0.6])]
  const weight = m.ones([1, 1, 12, 14, 16])
  const affine = await affineRegistration(shifted, volume, { weight, windowSize: 5, maxIterations: 15 })
  assert.ok((await meanError(affine.forward(volume), shifted)) < 0.5 * (await meanError(volume, shifted)))
  const spline = await splineRegistration(shifted, volume, {
    downsamplingFactor: 1,
    windowSize: 5,
    controlPointSpacing: new SpatialDimension(6, 6, 6),
    regularizationWeight: 0.001,
    weight,
    maxIterations: 15,
  })
  assert.ok((await meanError(spline.forward(volume), shifted)) < 0.5 * (await meanError(volume, shifted)))
})
