import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { test } from 'node:test'
import * as m from '../src/index.ts'
import { hostMask } from '../src/utils/indexing.ts'
import { assertClose, loadFixture, useGPU } from './helpers.ts'

const { tensor, stack, arange } = m
const { AcqIdx, AcqInfo, CsmData, DcfData, EncodingLimits, IData, KData, KNoise, KHeader, KTrajectory, Rotation, SpatialDimension, makeHeader, readIsmrmrd } = m.data
const { KTrajectoryCartesian, KTrajectoryIsmrmrd, KTrajectoryRadial2D, KTrajectoryRpe, KTrajectorySpiral2D, KTrajectorySunflowerGoldenRpe } = m.data

useGPU()

let ref: Record<string, m.Tensor>
const int = (values: number[], shape: number[]): m.Tensor => tensor(Int32Array.from(values), { shape, dtype: 'int32' })
const bool = (values: boolean[], shape = [values.length]): m.Tensor => tensor(Int32Array.from(values.map(Number)), { shape, dtype: 'int32' }).ne(0)

test('rotations convert, compose and apply as in Python', async () => {
  ref ??= loadFixture('data')
  const [r, r2] = [Rotation.fromQuat(ref.quat), Rotation.fromQuat(ref.quat2)]
  const reflection = bool([true, false, true])
  const improper = Rotation.fromQuat(ref.quat, { reflection })
  const inverted = Rotation.fromQuat(ref.quat, { inversion: reflection })
  const { vectors, weights } = ref
  const close = (actual: m.Tensor, name: string): Promise<void> => assertClose(actual, ref[name], 1e-3, 1e-4)

  await close(r.asMatrix(), 'rot_matrix')
  await close(r.asRotvec(), 'rot_rotvec')
  await close(r.asRotvec({ degrees: true }), 'rot_rotvec_deg')
  await close(r.asQuat({ canonical: true }), 'rot_quat')
  await close(Rotation.fromRotvec(ref.rotvec).asQuat({ canonical: true }), 'rot_from_rotvec')
  await close(Rotation.fromMatrix(ref.rot_matrix).asQuat({ canonical: true }), 'rot_from_matrix')
  for (const seq of ['xyz', 'zyx', 'ZXZ', 'yxy']) {
    await close(r.asEuler(seq), `rot_as_euler_${seq}`)
    await close(Rotation.fromEuler(seq, ref.angles).asQuat({ canonical: true }), `rot_from_euler_${seq}`)
  }
  await close(Rotation.fromEuler('z', ref.angles.index(null, [0, 1]).mul(50), { degrees: true }).asMatrix(), 'rot_from_euler_deg')

  await close(r.matmul(r2).asMatrix(), 'rot_compose')
  await close(r.forward(vectors), 'rot_apply')
  await close(r.forward(vectors, true), 'rot_apply_inverse')
  await close(r.unsqueeze(1).forward(vectors.index('new', [0, 2])), 'rot_apply_broadcast')
  const rotated = r.forward(new SpatialDimension(vectors.select(-1, 0), vectors.select(-1, 1), vectors.select(-1, 2)))
  await close(stack(rotated.zyx, -1), 'rot_apply')
  await close(r.inv().asMatrix(), 'rot_inv')
  await close(r.pow(2.5).asMatrix(), 'rot_pow')
  await close(r.pow(-2).asQuat({ canonical: true }), 'rot_pow_negative')
  await close(r.magnitude(), 'rot_magnitude')
  await close(r.mean().asMatrix(), 'rot_mean')
  await close(Rotation.fromQuat(stack([ref.quat, ref.quat2])).mean({ weights, dims: 0 }).asMatrix(), 'rot_mean_weighted')
  await close(r.concatenate([r2.index([0, 1])]).asMatrix(), 'rot_concatenate')
  assert.deepEqual(Array.from(await r.approxEqual(Rotation.fromRotvec(r.asRotvec().mul(1.0001)), 1e-2).cast('int32').data()), [1, 1, 1])
  assert.ok(await r.equals(Rotation.fromQuat(ref.quat)))
  assert.ok(!(await r.equals(r2)))
  assert.deepEqual(r.shape, [3])
  assert.deepEqual(r.index(0).shape, [])
  assert.deepEqual(Rotation.identity([2, 1]).expand([2, 4]).reshape([8]).shape, [8])

  await close(improper.asMatrix(), 'rot_improper_matrix')
  await close(improper.forward(vectors), 'rot_improper_apply')
  await close(improper.matmul(r2).forward(vectors), 'rot_improper_compose')
  await close(Rotation.fromMatrix(ref.rot_improper_matrix).asMatrix(), 'rot_improper_from_matrix')
  const [reflectedQuat, isReflection] = improper.asQuat({ canonical: true, improper: 'reflection' })
  await close(reflectedQuat, 'rot_improper_quat')
  assert.deepEqual(Array.from(await isReflection.cast('int32').data()), [1, 0, 1])
  await close(improper.asRotvec({ improper: 'inversion' })[0], 'rot_improper_rotvec')
  await close(inverted.forward(vectors), 'rot_inverted_apply')
  await close(r.reflect().forward(vectors), 'rot_reflect')
  await close(r.invertAxes().forward(vectors), 'rot_invert_axes')
  assert.deepEqual(Array.from(await improper.det.data()), [-1, 1, -1])

  const directions = r.asDirections()
  await close(stack(directions.map((d) => stack(d.zyx, -1))), 'rot_directions')
  await close(Rotation.fromDirections(...directions).asMatrix(), 'rot_from_directions')
  const [aligned, rssd, sensitivity] = await Rotation.alignVectors(ref.align_target, vectors, { weights, returnSensitivity: true })
  await close(aligned.asMatrix(), 'align_matrix')
  await assertClose(rssd, ref.align_rssd, 1e-2, 1e-3)
  await assertClose(sensitivity!, ref.align_sensitivity, 1e-2, 1e-3)
  // powers of improper rotations are repeated products, and aligned vectors give proper rotations with the true residual
  const rotoinversion = Rotation.fromEuler('xyz', [90, 30, 10], { degrees: true, inversion: true })
  await assertClose(rotoinversion.pow(3).asMatrix(), rotoinversion.matmul(rotoinversion).matmul(rotoinversion).asMatrix(), 1e-4, 1e-5)
  const mirrored = m.eye(3).mul(tensor([1, 1, -1]))
  for (const [a, b] of [[[1, 2, 3], [-1, -2, -3]], [m.eye(3), mirrored], [[1, 0, 0], [2, 0, 0]]] as m.TensorLike[][]) {
    const [rotation, residual] = await Rotation.alignVectors(a, b)
    await assertClose(m.det(rotation.asMatrix()), 1, 1e-4)
    await assertClose(residual, rotation.forward(b).sub(tensor(a)).norm(), 1e-4, 1e-4)
  }
  const flagged = new Rotation([0, 0, 0, 1], { inversion: [true, false] })
  assert.deepEqual([flagged.single, flagged.shape, flagged.asMatrix().shape], [false, [2], [2, 3, 3]])
  assert.throws(() => Rotation.fromQuat([0, 0, 0, 0]), /zero norm/)
  assert.throws(() => Rotation.fromMatrix([[1, 0, 0], [0, 1, 0], [0, 0, -1]], false), /negative determinant/)
  const random = Rotation.random([4, 2], { seed: 1, improper: 'random' })
  await assertClose(random.matmul(random.inv()).asMatrix(), m.eye(3).expand([4, 2, 3, 3]), 1e-4, 1e-4)
})

test('spatial dimensions do arithmetic on numbers and tensors', async () => {
  ref ??= loadFixture('data')
  const a = new SpatialDimension(1, 2, 3)
  const b = SpatialDimension.fromXYZ([6, 5, 4])
  assert.deepEqual(b.zyx, [4, 5, 6])
  assert.deepEqual(a.add(b).zyx, [5, 7, 9])
  assert.deepEqual(a.sub(1).zyx, [0, 1, 2])
  assert.deepEqual(a.rsub(1).zyx, [0, -1, -2])
  assert.deepEqual(a.mul(b).xyz, [18, 10, 4])
  assert.deepEqual(b.div(a).zyx, [4, 2.5, 2])
  assert.deepEqual(a.rdiv(6).zyx, [6, 3, 2])
  assert.deepEqual(b.floordiv(a).zyx, [4, 2, 2])
  assert.deepEqual(a.neg().zyx, [-1, -2, -3])
  assert.deepEqual(a.map((v) => v * 2).zyx, [2, 4, 6])
  assert.deepEqual([a.lt(b), a.le(a), a.gt(b), a.ge(a), a.eq(a), a.ne(a)], [true, true, false, true, true, false])
  assert.deepEqual(SpatialDimension.fromXYZ({ x: 1, y: 2, z: 3 }).zyx, [3, 2, 1])

  const t = new SpatialDimension(tensor([1, 2]), tensor([3, 4]), tensor([5, 6]))
  assert.deepEqual(t.shape, [2])
  const sum = t.add(a).mul(2)
  await assertClose(stack(sum.zyx), [[4, 6], [10, 12], [16, 18]])
  await assertClose(stack(t.index(1).zyx), [[2], [4], [6]])
  await assertClose(stack(SpatialDimension.fromArrayXYZ(tensor([[1, 2, 3]])).zyx), [[3], [2], [1]])
  await assertClose(stack(SpatialDimension.fromArrayZYX(tensor([[1, 2, 3]])).zyx), [[1], [2], [3]])
})

/** The k-space data of the fixture: integer valued data and trajectory with shape (2, 2, 2, 4, 4). */
function smallKData(): InstanceType<typeof KData> {
  const [nOther, nK2, nK1, nK0] = [2, 2, 4, 4]
  const idx = new AcqIdx({
    k1: int([0, 1, 2, 3, 3, 2, 1, 0], [nOther, 1, 1, nK1, 1]),
    k2: int([0, 1], [1, 1, nK2, 1, 1]),
    repetition: int([0, 1], [nOther, 1, 1, 1, 1]),
  })
  const header = new KHeader({
    reconMatrix: new SpatialDimension(nK2, nK1, nK0 / 2),
    encodingMatrix: new SpatialDimension(nK2, nK1, nK0),
    reconFov: new SpatialDimension(0.1, 0.2, 0.3),
    encodingFov: new SpatialDimension(0.1, 0.2, 0.6),
    acqInfo: new AcqInfo({ idx }),
  })
  const kz = arange(nK2).sub(nK2 / 2).reshape([1, 1, nK2, 1, 1])
  const kx = arange(nK0).sub(nK0 / 2).reshape([1, 1, 1, 1, nK0])
  return new KData(header, ref.kdata_data, new KTrajectory(kz, ref.kdata_ky, kx))
}

/** Compare data, trajectory and phase encoding indices, including the shapes of collapsed dimensions. */
async function assertKData(actual: InstanceType<typeof KData>, name: string, rtol = 1e-4, atol = 1e-4): Promise<void> {
  const idx = actual.header.acqInfo.idx
  const fields = { data: actual.data, kz: actual.traj.kz, ky: actual.traj.ky, kx: actual.traj.kx, k1: idx.k1, k2: idx.k2 }
  for (const [field, value] of Object.entries(fields)) {
    try {
      await assertClose(value, ref[`${name}_${field}`], rtol, atol)
    } catch (error) {
      throw new Error(`${name} ${field}: ${(error as Error).message}`)
    }
  }
}

test('k-space data are indexed, joined, rearranged and split consistently', async () => {
  ref ??= loadFixture('data')
  const kdata = smallKData()
  assert.deepEqual(kdata.shape, [2, 2, 2, 4, 4])
  assert.equal(kdata.length, 2)
  await assertKData(kdata.index(1), 'index_int')
  await assertKData(kdata.index(null, [1], null, [null, null, 2], [1, 4, 2]), 'index_slice')
  await assertKData(kdata.index('...', -1, [0, 3]), 'index_ellipsis')
  await assertKData(kdata.index('new', 0), 'index_new')
  await assertKData(kdata.index(null, null, null, Int32Array.of(0, 2, 3)), 'index_vectorized')
  await assertKData(kdata.index(null, int([0, 1, 1, 1], [2, 2])), 'index_vectorized_2d')
  await assertKData(kdata.index(Int32Array.of(0, 1, 1), null, null, Int32Array.of(1, 3, 0)), 'index_vectorized_multi')
  await assertKData(kdata.index(null, null, null, await hostMask(bool([true, false, true, true]))), 'index_mask')
  const mask = await hostMask(bool([true, false, true, true, false, false, true, false], [2, 4]))
  await assertKData(kdata.index(null, null, mask), 'index_mask_2d')

  await assertKData(await kdata.concatenate([kdata.index(1)], 0), 'concatenate_other')
  await assertKData(await kdata.concatenate([kdata.index('...', [0, 2], null)], -2), 'concatenate_k1')
  await assertKData(await kdata.stack([kdata]), 'stack')
  await assertKData(kdata.rearrange('other coils k2 k1 k0 -> k1 coils k2 other k0'), 'rearrange')
  await assertKData(kdata.rearrange('other coils k2 (k1a k1b) k0 -> other k1a coils k2 k1b k0', { k1b: 2 }), 'rearrange_split')
  await assertKData(kdata.swapdims(0, 3), 'swapdims')
  await assertKData(kdata.index(1).squeeze(0), 'squeeze')
  assert.deepEqual(kdata.unsqueeze(1, 2).data.shape, [2, 1, 1, 2, 2, 4, 4])
  const parts = kdata.split(-2, 2, 1)
  assert.equal(parts.length, 3)
  for (const [i, part] of parts.entries()) await assertKData(part, `split_${i}`)
  await assertKData(kdata.split(-1, 2, 1, 2).at(-1)!, 'split_dilation')
  assert.deepEqual([...kdata].length, 2)
  assert.ok(await kdata.equals(kdata.clone()))
  assert.ok(!(await kdata.equals(kdata.index(1))))

  const withoutOs = kdata.removeReadoutOs()
  await assertKData(withoutOs, 'remove_os', 1e-3, 1e-3)
  assert.deepEqual([withoutOs.header.encodingMatrix.x, withoutOs.header.encodingFov.x], [2, 0.3])
  await assertKData(await kdata.selectOtherSubset([1], 'repetition'), 'select_subset')
  await assertClose(kdata.compressCoils(1).data.abs().square().sum(1), ref.compress_coils, 1e-3, 1e-2)
  await assertClose(kdata.apodize({ width: 3 }).data.sum([0, 1]), ref.apodize_hann, 1e-3, 1e-3)
  const widths = new SpatialDimension(2, 3, 4)
  await assertClose(kdata.apodize({ width: widths, window: 'gaussian' }).data.sum([0, 1]), ref.apodize_gaussian, 1e-3, 1e-3)
  await assertClose(kdata.apodize({ radial: true }).data.sum([0, 1]), ref.apodize_radial, 1e-3, 1e-3)
})

test('trajectory calculators and the detection of trajectory types match Python', async () => {
  ref ??= loadFixture('data')
  const k1Idx = arange(6, undefined, 1, 'int32').reshape([1, 1, 1, 6, 1])
  const k2Idx = arange(4, undefined, 1, 'int32').reshape([1, 1, 4, 1, 1])
  const reversedReadoutMask = bool([false, true, false, true, false, true], [1, 1, 1, 6])
  const encodingMatrix = new SpatialDimension(4, 6, 8)
  const square = new SpatialDimension(1, 8, 8)
  const common = { nK0: 8, k0Center: 4, k1Idx, k1Center: 3, k2Idx, k2Center: 2 }
  const spiralIdx = k1Idx.index('...', [0, 3], null)
  const spiral = new KTrajectorySpiral2D({ fov: 0.3, angle: 2, accelerationPerInterleave: 4, densityFactor: 1.5, maxGradient: 0.03, maxSlewrate: 80 })
  const trajectories = {
    cartesian: await new KTrajectoryCartesian().calculate({ ...common, reversedReadoutMask }),
    cartesian_full: await KTrajectoryCartesian.fullysampled(encodingMatrix),
    uniform: await KTrajectoryCartesian.uniformUndersampling(new SpatialDimension(1, 12, 8), { acceleration: 3, nCenter: 4 }),
    radial: await new KTrajectoryRadial2D().calculate({ nK0: 8, k0Center: 4, k1Idx }),
    radial_reversed: await new KTrajectoryRadial2D(0.3).calculate({ nK0: 8, k0Center: 3, k1Idx, reversedReadoutMask }),
    rpe: await new KTrajectoryRpe(0.4).calculate(common),
    rpe_shift: await new KTrajectoryRpe(0.4, [0, 0.5, 0.25]).calculate({ ...common, reversedReadoutMask }),
    sunflower: await new KTrajectorySunflowerGoldenRpe().calculate(common),
    spiral: await new KTrajectorySpiral2D().calculate({ nK0: 12, k1Idx: spiralIdx, encodingMatrix: square }),
    spiral_density: await spiral.calculate({ nK0: 12, k1Idx: spiralIdx, encodingMatrix: square }),
  }
  for (const [name, traj] of Object.entries(trajectories)) {
    for (const axis of ['kz', 'ky', 'kx'] as const) {
      try {
        await assertClose(traj[axis], ref[`traj_${name}_${axis}`], 1e-3, 2e-3)
      } catch (error) {
        throw new Error(`${name} ${axis}: ${(error as Error).message}`)
      }
    }
    const types = Array.from(await ref[`traj_${name}_types`].data())
    assert.deepEqual([...(await traj.typeAlongKzyx()), ...(await traj.typeAlongK210())], types, `types of ${name}`)
  }
  // a single value between the points of the grid
  const between = new KTrajectory(m.zeros([1, 1, 1, 1, 1]), m.full([1, 1, 1, 1, 1], 0.5), arange(-4, 4).reshape([1, 1, 1, 1, 8]))
  assert.deepEqual([...(await between.typeAlongKzyx()), ...(await between.typeAlongK210())], [3, 1, 2, 3, 3, 2])
  const radial = trajectories.radial
  assert.deepEqual(radial.asTensor().shape, [3, 1, 1, 1, 6, 8])
  const stacked = stack([radial.ky, radial.kx, m.zeros([1, 1, 1, 6, 8])])
  const fromTensor = await KTrajectory.fromTensor(stacked, { axesOrder: 'yxz', scalingMatrix: new SpatialDimension(1, 32, 16) })
  for (const axis of ['kz', 'ky', 'kx'] as const) await assertClose(fromTensor[axis], ref[`traj_from_tensor_${axis}`], 1e-3, 1e-3)

  const random = await KTrajectoryCartesian.gaussianVariableDensity(new SpatialDimension(1, 32, 8), { acceleration: 4, nCenter: 6, seed: 0 })
  const ky = Array.from(await random.ky.data())
  assert.deepEqual([random.ky.shape, random.kx.shape], [[1, 1, 1, 8, 1], [1, 1, 1, 1, 8]])
  assert.equal(new Set(ky).size, 8)
  assert.ok([-3, -2, -1, 0, 1, 2].every((k) => ky.includes(k)))
  assert.ok(ky.every((k) => Number.isInteger(k) && k >= -16 && k < 16))
})

test('headers and k-space data are created from ISMRMRD headers and acquisitions', async () => {
  ref ??= loadFixture('data')
  const header = makeHeader({
    system: { systemVendor: 'vendor', systemModel: 'model', coilLabel: [] },
    frequencyHz: 123456789,
    matrix: [8, 6, 4],
    fovMm: [200, 150, 100],
    encodingMatrix: [16, 6, 4],
    encodingFovMm: [400, 150, 100],
    encodingCounts: [6, 4],
    centers: [3, 2],
  })
  header.sequenceParameters = { TR: [8.5, 2000], TE: [1.2], TI: [], flipAngle_deg: [12, 180], echo_spacing: [], diffusion: [] }
  const kheader = KHeader.fromIsmrmrd(header, new AcqInfo())
  await assertClose(ref.header_recon_matrix, kheader.reconMatrix.zyx)
  await assertClose(ref.header_recon_fov, kheader.reconFov.zyx)
  await assertClose(ref.header_encoding_matrix, kheader.encodingMatrix.zyx)
  await assertClose(ref.header_encoding_fov, kheader.encodingFov.zyx)
  await assertClose(ref.header_tr, kheader.tr as number[])
  await assertClose(ref.header_te, kheader.te as number[])
  await assertClose(ref.header_fa, kheader.fa as number[])
  assert.equal(kheader.lamorFrequencyProton, 123456789)
  assert.deepEqual([kheader.vendor, kheader.model, kheader.trajectoryType], ['vendor', 'model', 'other'])
  assert.deepEqual({ ...EncodingLimits.fromIsmrmrdHeader(header).k1 }, { min: 0, max: 5, center: 3 })
  const limits = (await kheader.toIsmrmrd()).encoding[0].encodingLimits
  assert.deepEqual(limits?.kspace_encoding_step_1, { minimum: 0, maximum: 0, center: 0 })

  const path = (name: string): string => fileURLToPath(new URL(`./fixtures/ismrmrd_${name}.h5`, import.meta.url))
  const warn = console.warn
  console.warn = () => undefined
  const files = { cartesian: new KTrajectoryCartesian(), radial: new KTrajectoryIsmrmrd() }
  for (const [name, trajectory] of Object.entries(files)) {
    const file = await readIsmrmrd(path(name))
    const kdata = await KData.fromIsmrmrd(file.header, file.acquisitions, trajectory)
    const info = kdata.header.acqInfo
    const close = async (actual: m.Tensor, field: string, rtol = 1e-4, atol = 1e-5): Promise<void> => {
      try {
        await assertClose(actual, ref[`file_${name}_${field}`], rtol, atol)
      } catch (error) {
        throw new Error(`${name} ${field}: ${(error as Error).message}`)
      }
    }
    await close(kdata.data.index(null, [null, null, 2], null, [null, null, 2], [null, null, 4]), 'data')
    await close(kdata.traj.kz, 'kz')
    await close(kdata.traj.ky.index('...', [null, null, 2]), 'ky', 1e-3, 1e-3)
    await close(kdata.traj.kx.index('...', [null, null, 2]), 'kx', 1e-3, 1e-3)
    await close(info.idx.k1, 'k1')
    await close(info.idx.repetition, 'repetition')
    await close(info.acquisitionTimeStamp, 'time')
    await close(stack(info.position.zyx), 'position')
    await close(info.orientation.asMatrix(), 'orientation')
    await assertClose(ref[`file_${name}_matrix`], [...kdata.header.encodingMatrix.zyx, ...kdata.header.reconMatrix.zyx])
    await close(tensor([...kdata.header.encodingFov.zyx, ...kdata.header.reconFov.zyx]), 'fov')
    if (name !== 'cartesian') continue
    const idata = await IData.fromTensorAndKHeader(kdata.data.index('...', [0, 8]), kdata.header)
    await assertClose(idata.rss().index('...', [null, null, 2], [null, null, 2]), ref.idata_rss)
    await assertClose(idata.header.acquisitionTimeStamp, ref.idata_time)
    await assertClose(idata.header.idx.repetition, ref.idata_repetition)
    await assertClose(ref.idata_resolution, idata.header.resolution.zyx)
    await assertClose(idata.index(1).header.acquisitionTimeStamp, ref.idata_index_time)
    const csm = new CsmData(idata.data, idata.header)
    assert.deepEqual(csm.asOperator().adjoint(idata.data).shape, [2, 1, 1, 8, 8])
    assert.deepEqual(new DcfData(idata.rss(true)).asOperator().forward(idata.data).shape, [2, 3, 1, 8, 8])
    assert.deepEqual(new KNoise(kdata.data).index(0, [0, 2]).shape, [1, 2, 1, 8, 16])
    await close(kdata.removeReadoutOs().data.index([0, 1], [0, 1], null, [null, null, 2]), 'remove_os', 1e-3, 1e-3)

    // loading keeps nothing but the result allocated and does not free a trajectory of the caller
    const live = async (): Promise<number> => {
      await m.backend.sync()
      return m.backend.statistics().allocatedBytes - m.backend.statistics().pooledBytes
    }
    const given = new KTrajectory(m.zeros([1, 1, 1, 1, 1]), m.zeros([1, 1, 1, 1, 1]), arange(16).reshape([1, 1, 1, 1, 16]))
    const before = await live()
    const tensorsOfGiven = new Set(given.tensors())
    await m.tidyAsync(async (own) => {
      const loaded = await KData.fromIsmrmrd(file.header, file.acquisitions, given)
      assert.deepEqual(loaded.shape, kdata.shape)
      assert.ok(!loaded.tensors().some((loadedTensor) => tensorsOfGiven.has(loadedTensor)))
      own(loaded)
    })
    const after = await live()
    assert.ok(after <= before, `tensors left by fromIsmrmrd: ${after - before} bytes`)
    await assertClose(given.kx.flatten(), arange(16))
  }
  console.warn = warn
})

test('k-space data are loaded from Twix and MR2 files as in Python', async () => {
  const files = loadFixture('files')
  const url = (name: string): URL => new URL(`./fixtures/${name}`, import.meta.url)
  const scalars = (JSON.parse(readFileSync(url('twix.json'), 'utf8')) as { kdata: Record<string, Record<string, unknown>> }).kdata
  const assertKData = async (kdata: m.data.KData, name: string): Promise<void> => {
    const info = kdata.header.acqInfo
    const actual: Record<string, m.Tensor> = {
      data: kdata.data,
      kz: kdata.traj.kz,
      ky: kdata.traj.ky,
      kx: kdata.traj.kx,
      k1: info.idx.k1,
      flags: info.flags,
      time: info.acquisitionTimeStamp,
      physiology: info.physiologyTimeStamps.timestamp0,
      dwell: info.sampleTimeUs,
      orientation: info.orientation.asMatrix(),
      position: stack(m.broadcastTensors(...info.position.zyx)),
      table: stack(m.broadcastTensors(...info.patientTablePosition.zyx)),
      user: stack(m.broadcastTensors(info.user.int0, info.user.int7, info.user.float0, info.user.float7).map((x) => x.cast('float32'))),
    }
    for (const [field, value] of Object.entries(actual)) {
      try {
        await assertClose(value, files[`${name}_${field}`].cast(value.dtype))
      } catch (error) {
        throw new Error(`${name} ${field}: ${(error as Error).message}`)
      }
    }
    for (const [field, expected] of Object.entries(scalars[name])) {
      let value = (kdata.header as unknown as Record<string, unknown>)[field.replace(/_(\w)/g, (_, letter: string) => letter.toUpperCase())]
      if (value instanceof SpatialDimension) value = value.zyx
      if (value instanceof Date) value = value.getTime() / 1000
      if (!Array.isArray(expected)) assert.equal(value, expected, field)
      else (expected as number[]).forEach((x, i) => assert.ok(Math.abs((value as number[])[i] - x) <= 1e-12 * Math.abs(x), field))
    }
  }
  const cartesian = new KTrajectoryCartesian()
  const twix = { ...scalars, vd: { ...scalars.vd, patient_name: 'unknown', datetime: undefined } }
  const [vb, vd, mr2] = ['twix_vb.dat', 'twix_vd.dat', 'kdata.mr2'].map((name) => readFileSync(url(name)))
  Object.assign(scalars, twix)
  await assertKData(await KData.fromFile(fileURLToPath(url('twix_vb.dat')), cartesian), 'vb')
  await assertKData(await KData.fromFile(new Uint8Array(vb).buffer, cartesian, { fileFormat: 'twix' }), 'vb')
  await assertKData(await KData.fromFile(new Blob([vd]), cartesian), 'vd')
  const first = await KData.fromFile(vd, cartesian, { datasetIdx: 0, headerOverwrites: { protocolName: 'first' } })
  assert.deepEqual([first.shape, await first.header.acqInfo.idx.k1.item(), first.header.protocolName], [[1, 2, 1, 1, 2], 0, 'first'])

  // an MR2 file written by Python restores the k-space data with header, trajectory and acquisition information
  scalars.vd = { ...scalars.vd, patient_name: 'Jörg Müller', datetime: 1772609411 }
  for (const source of [fileURLToPath(url('kdata.mr2')), new Uint8Array(mr2), new Blob([mr2])]) {
    const kdata = await KData.fromFile(source)
    await assertKData(kdata, 'vd')
    assert.ok(kdata.traj instanceof KTrajectory && kdata.header.acqInfo.orientation instanceof Rotation)
    // fields that were `None` are not in the file: no trajectory calculator and no repeat detection
    assert.deepEqual([kdata.header.trajectory, kdata.header.misc, kdata.traj.gridDetectionTolerance, kdata.traj.repeatDetectionTolerance], [undefined, {}, 1e-3, null])
  }
  const csm = await CsmData.fromFile(fileURLToPath(url('csm.mr2')))
  await assertClose(csm.data, files.csm)
  await assertClose(csm.header.orientation.asMatrix(), files.csm_orientation)
  assert.equal(csm.header.datetime?.getTime(), 1772609411000)
  await assert.rejects(IData.fromFile(url('csm.mr2').pathname), /Loaded class 'CsmData' does not match requested type IData/)

  const ismrmrd = fileURLToPath(url('ismrmrd_cartesian.h5'))
  const warn = console.warn
  console.warn = () => undefined
  assert.deepEqual((await KData.fromFile(ismrmrd, cartesian)).shape, [2, 3, 1, 8, 16])
  console.warn = warn
  await assert.rejects(KData.fromFile(ismrmrd), /trajectory source is required/)
  await assert.rejects(KData.fromFile(vb), /Twix input requires a trajectory/)
  await assert.rejects(KData.fromFile(vb, new KTrajectoryIsmrmrd()), /Twix input requires a trajectory/)
  await assert.rejects(KData.fromFile(vb, cartesian, { datasetIdx: 1 }), RangeError)
  await assert.rejects(KData.fromFile(new Uint8Array(64), cartesian), /Unknown file format/)
  await assert.rejects(KData.fromFile(fileURLToPath(url('csm.mr2'))), /does not match requested type/)
  await assert.rejects(KData.fromFile(fileURLToPath(url('missing.dat')), cartesian), /ENOENT/)
})
