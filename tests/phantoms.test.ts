import assert from 'node:assert/strict'
import { test } from 'node:test'
import { KData, KHeader, KTrajectory, SpatialDimension } from '../src/data/index.ts'
import { zerosLike } from '../src/index.ts'
import { EllipsePhantom, besselJ1, birdcage2d } from '../src/phantoms/index.ts'
import { assertClose, loadFixture, useGPU } from './helpers.ts'

useGPU()

test('EllipsePhantom', async () => {
  const f = loadFixture('phantoms')
  const ellipses = [
    { centerX: -0.1, centerY: 0.15, radiusX: 0.33, radiusY: 0.21, intensity: 1.5 },
    { centerX: 0.2, centerY: -0.2, radiusX: 0.07, radiusY: 0.12, intensity: -0.5 },
  ]
  await assertClose(besselJ1(f.x), f.bessel_j1, 0, 5e-6)
  await assertClose(new EllipsePhantom().kspace(f.ky, f.kx), f.kspace_cartesian, 1e-4, 1e-4)
  await assertClose(new EllipsePhantom(ellipses).kspace(f.ky_radial, f.kx_radial), f.kspace_radial, 1e-4, 1e-4)
  await assertClose(new EllipsePhantom().imageSpace(new SpatialDimension(1, 14, 11)), f.image)
  await assertClose(new EllipsePhantom(ellipses).imageSpace(new SpatialDimension(1, 9, 16)), f.image_ellipses)

  const trajectory = new KTrajectory(zerosLike(f.ky), f.ky, f.kx)
  const matrix = new SpatialDimension(1, 10, 16)
  const kdata = await new EllipsePhantom().kdata(trajectory, matrix)
  await assertClose(kdata.data, f.kspace_cartesian.mul(Math.sqrt(160)), 1e-4, 1e-4)
  assert.ok(kdata instanceof KData && kdata.header instanceof KHeader && kdata.traj === trajectory)
  assert.deepEqual([kdata.header.encodingMatrix, kdata.header.reconMatrix, kdata.header.reconFov.zyx], [matrix, matrix, [0.01, 1, 1]])
  await assert.rejects(new EllipsePhantom().kdata(new KTrajectory(f.ky, f.ky, f.kx), matrix), /Only 2D/)
  assert.throws(() => new EllipsePhantom().kspace(f.ky.reshape([5, 2]), f.kx), /broadcast/)
})

test('birdcage2d', async () => {
  const f = loadFixture('phantoms')
  await assertClose(birdcage2d(4, new SpatialDimension(1, 8, 5)), f.birdcage, 1e-4, 1e-5)
  const options = { relativeRadius: 0.8, normalizeWithRss: false }
  await assertClose(birdcage2d(3, new SpatialDimension(1, 7, 10), options), f.birdcage_options, 1e-4, 1e-5)
})
