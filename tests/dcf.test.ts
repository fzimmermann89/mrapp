import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { fileURLToPath } from 'node:url'
import * as m from '../src/index.ts'
import { assertClose, loadFixture, useGPU } from './helpers.ts'

const { dcf1d, dcf2d3dVoronoi, dcfPipe, trajectoryGroups } = m.algorithms.dcf
const { homodyne, pocs } = m.algorithms.partialFourier
const { DcfData, KData, KNoise, KTrajectory, KTrajectoryCartesian, SpatialDimension, readIsmrmrd } = m.data

useGPU()

let ref: Record<string, m.Tensor>

test('Voronoi density compensation matches Python in 1D, 2D and 3D', async () => {
  ref ??= loadFixture('dcf')
  await assertClose(await dcf1d(ref.line), ref.voronoi_line)
  await assertClose(await dcf1d(ref.line.index([1, 3])), ref.voronoi_pair)
  await assertClose(await dcf1d(ref.line.index([0, 1])), [1])
  await assertClose(await dcf2d3dVoronoi(ref.radial), ref.voronoi_radial)
  await assertClose(await dcf2d3dVoronoi(ref.spiral), ref.voronoi_spiral)
  await assertClose(await dcf2d3dVoronoi(ref.radial3d), ref.voronoi_radial3d)
})

test('Pipe density compensation matches Python', async () => {
  ref ??= loadFixture('dcf')
  await assertClose(await dcfPipe(ref.radial, [16, 16]), ref.pipe_radial, 1e-4)
  await assertClose(await dcfPipe(ref.spiral, [24, 24], { nIterations: 4, oversampling: 1.45 }), ref.pipe_spiral, 1e-4)
  await assertClose(await dcfPipe(ref.radial3d, [12, 12, 12], { nIterations: 3 }), ref.pipe_radial3d, 1e-4)
  await assertClose(await dcfPipe(ref.line.unsqueeze(0), [9], { nIterations: 5 }), ref.pipe_line, 1e-4)
})

test('DcfData factories combine independent directions as Python', async () => {
  ref ??= loadFixture('dcf')
  assert.deepEqual(trajectoryGroups([[1, 4, 1, 1], [2, 1, 1, 10, 13], [2, 1, 1, 10, 13], [1, 1, 1]].map((shape) => ({ shape }))), [[0], [1, 2]])
  const kz = m.tensor([-2, -1, 0.5, 1]).reshape([1, 1, 4, 1, 1])
  const rotated = m.stack([ref.radial, ref.radial.flip(0)]).unsqueeze(-3)
  const traj = new KTrajectory(kz, rotated.select(1, 0), rotated.select(1, 1))
  const subset = (x: m.Tensor): m.Tensor => x.expand([2, 1, 4, 10, 13]).index('...', [null, null, 2], [null, null, 2], [null, null, 2])
  const voronoi = await DcfData.fromTrajVoronoi(traj)
  await assertClose(subset(voronoi.data), ref.data_voronoi)
  const pipe = await DcfData.fromTrajPipe(traj, new SpatialDimension(4, 16, 16), { nIterations: 5 })
  assert.deepEqual(pipe.data.shape, [1, 1, 4, 10, 13])
  await assertClose(pipe.data.index('...', [null, null, 2], [null, null, 2], [null, null, 2]), ref.data_pipe, 1e-4)
  // Cartesian samples are only weighted by their number of repeats, also if undersampled
  const line = (values: number[]): m.Tensor => m.tensor(values).reshape([1, 1, 1, 7, 1])
  const cartesian = new KTrajectory(line([0, 2, 0, 1, 1, 0, 2]), line([-8, -4, -1, 0, 0, 1, 4]), m.arange(-4, 4).reshape([1, 1, 1, 1, 8]))
  for (const dcf of [await DcfData.fromTrajVoronoi(cartesian), await DcfData.fromTrajPipe(cartesian, new SpatialDimension(4, 16, 8))]) {
    await assertClose(dcf.data.flatten(), [1, 1, 1, 0.5, 0.5, 1, 1])
  }
  // a twofold oversampled line has half the weight of a fully sampled Cartesian grid
  await assertClose(await dcfPipe(m.arange(-16, 16, 0.5).unsqueeze(0), [32]), m.full([64], 0.5), 5e-3)
})

test('POCS and homodyne partial Fourier reconstructions match Python', async () => {
  ref ??= loadFixture('dcf')
  const kspace = ref.pf_kspace
  const high = m.arange(7).ge(2).reshape([1, 1, 1, 7])
  const low = m.arange(6).le(4).reshape([1, 1, 6, 1])
  const completed = await pocs(kspace, high, [-2, -1], -1, { nIterations: 4 })
  await assertClose(completed, ref.pf_pocs_high, 1e-3, 1e-4)
  await assertClose(completed.index('...', [2, null]), kspace.index('...', [2, null]), 0, 0)
  await assertClose(await homodyne(kspace, high, [-2, -1], -1), ref.pf_homodyne_high, 1e-3, 1e-4)
  await assertClose(await pocs(kspace, low, [-2], 2), ref.pf_pocs_low, 1e-3, 1e-4)
  await assertClose(await homodyne(kspace, low, [-2], 2), ref.pf_homodyne_low, 1e-3, 1e-4)
  await assertClose(await pocs(kspace, low, [-2], 2, { nIterations: 0 }), kspace.mul(low))
  assert.equal(await homodyne(kspace, m.ones([1, 1, 6, 1], 'bool'), [-2], 2), kspace)
  await assert.rejects(pocs(kspace, m.arange(7).ge(4).reshape([1, 1, 1, 7]), [-2, -1], -1), /conjugate pair/)
  await assert.rejects(pocs(kspace, m.arange(7).remainder(2).eq(0).reshape([1, 1, 1, 7]), [-2, -1], -1), /contiguous/)
  await assert.rejects(homodyne(kspace, high, [-2], -1), /include partialFourierDim/)
})

test('KData and KNoise are read from files and partial Fourier data are completed as in Python', async () => {
  ref ??= loadFixture('dcf')
  const path = fileURLToPath(new URL('./fixtures/ismrmrd_cartesian.h5', import.meta.url))
  const warn = console.warn
  console.warn = () => undefined
  const kdata = await KData.fromFile(path, new KTrajectoryCartesian())
  const file = await readIsmrmrd(path)
  const composed = await KData.fromIsmrmrd(file.header, file.acquisitions, new KTrajectoryCartesian())
  const fromBytes = await KData.fromFile(new Uint8Array(readFileSync(path)), new KTrajectoryCartesian(), { datasetIdx: 0 })
  console.warn = warn
  assert.deepEqual(kdata.data.shape, [2, 3, 1, 8, 16])
  await assertClose(kdata.data, composed.data, 0, 0)
  await assertClose(fromBytes.data, composed.data, 0, 0)
  await assertClose(fromBytes.traj.ky, composed.traj.ky, 0, 0)
  const knoise = await KNoise.fromFile(path)
  assert.deepEqual(knoise.data.shape, [4, 3, 1, 1, 16])
  await assertClose(knoise.data.index(null, null, 0, 0, [null, null, 4]), ref.knoise, 1e-4, 1e-9)
  await assert.rejects(KNoise.fromFile(path, { acquisitionFilterCriterion: () => false }), /No noise measurements/)

  const partial = kdata.index('...', [2, null], null)
  for (const method of ['pocs', 'homodyne'] as const) {
    const completed = await partial.partialFourier(-2, method, { nIterations: 3 })
    assert.deepEqual(completed.data.shape, [2, 3, 1, 8, 16])
    await assertClose(completed.data.index(0, [null, null, 2], 0, null, [null, null, 4]), ref[`kdata_${method}`], 1e-3, 1e-5)
    await assertClose(completed.header.acqInfo.idx.k1.flatten(), ref.kdata_k1)
    await assertClose(completed.traj.ky.flatten(), ref.kdata_ky)
    await assertClose(completed.header.acqInfo.acquisitionTimeStamp.index(0).flatten(), ref.kdata_time)
    assert.equal(completed.header.trajectoryType, 'cartesian')
  }
  assert.deepEqual(partial.data.shape, [2, 3, 1, 6, 16])
  await assert.rejects(partial.partialFourier(-4), /last three/)
})
