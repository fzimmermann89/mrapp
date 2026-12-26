import assert from 'node:assert/strict'
import { test } from 'node:test'
import { Rotation } from '../src/data/Rotation.ts'
import * as m from '../src/index.ts'
import { assertAdjoint, assertClose, loadFixture, useGPU } from './helpers.ts'

const { GridSamplingOp, gridSample, gridSampleTable } = m.operators
const { SpatialDimension } = m.data

useGPU()

const MODES = ['bilinear', 'nearest', 'bicubic'] as const
const PADDINGS = ['zeros', 'border', 'reflection'] as const

test('grid sampling matches torch for all modes and has an exact adjoint', async () => {
  const ref = loadFixture('sampling')
  const [gridX2, gridY2] = ref.grid2.unbind(-1)
  const [gridX3, gridY3, gridZ3] = ref.grid3.unbind(-1)
  for (const interpolationMode of MODES) {
    for (const paddingMode of PADDINGS) {
      for (const alignCorners of [true, false]) {
        const name = `${interpolationMode}_${paddingMode}_${Number(alignCorners)}`
        const options = { interpolationMode, paddingMode, alignCorners }
        const op2 = await GridSamplingOp.create(null, gridY2, gridX2, { ...options, inputShape: new SpatialDimension(1, 3, 4) })
        await assertClose(op2.forward(ref.image2), ref[`forward2_${name}`], 1e-3, 1e-4)
        await assertAdjoint(op2, [2, 2, 3, 4], [2, 2, 2, 2])
        if (interpolationMode === 'bicubic') continue
        const op3 = await GridSamplingOp.create(gridZ3, gridY3, gridX3, { ...options, inputShape: new SpatialDimension(2, 3, 4) })
        await assertClose(op3.forward(ref.image3), ref[`forward3_${name}`], 1e-3, 1e-4)
        await assertAdjoint(op3, [1, 1, 2, 3, 4], [1, 1, 2, 2, 2])
        if (interpolationMode !== 'bilinear') continue
        // gradients of the functional form with respect to input and grid
        for (const [dim, image, grid, weight] of [
          [2, ref.image2, ref.grid2, ref.weight2],
          [3, ref.image3, ref.grid3, ref.weight3],
        ] as const) {
          const table = await gridSampleTable(grid, image.shape.slice(2), options)
          const loss = (x: m.Tensor, g: m.Tensor): m.Tensor => gridSample(x, g, { ...options, table }).mul(weight).abs().square().sum()
          const [gradImage, gradGrid] = m.grad(loss, [image, grid])
          await assertClose(gradImage, ref[`gradimage${dim}_${name}`], 1e-3, 1e-3)
          await assertClose(gradGrid, ref[`gradgrid${dim}_${name}`], 1e-3, 1e-3)
        }
      }
    }
  }
})

test('grid sampling with broadcast batches, many samples per cell and gradients through the operator', async () => {
  const rng = new m.Generator(1)
  const grid = rng.rand([3, 1, 9, 7, 2], 'float32', -1.2, 1.2)
  const op = await GridSamplingOp.create(null, grid.select(-1, 1), grid.select(-1, 0), {
    inputShape: new SpatialDimension(1, 4, 5),
    interpolationMode: 'bicubic',
    paddingMode: 'reflection',
    alignCorners: false,
  })
  await assertAdjoint(op, [3, 2, 6, 4, 5], [3, 2, 6, 9, 7])
  await assertAdjoint(op, [3, 2, 6, 4, 5], [3, 2, 6, 9, 7], 'float32')
  const x = rng.randn([1, 2, 4, 5], 'complex64')
  const y = rng.randn([3, 2, 9, 7], 'complex64')
  await assertClose(op.forward(x), op.forward(x.expand([3, 2, 4, 5])))
  // the derivative of the forward is the adjoint and the other way round
  await assertClose(m.grad((t) => op.forward(t).mul(y.conj()).real().sum(), [x])[0], op.adjoint(y).sum(0, true), 1e-3, 1e-4)
  await assertClose(m.grad((t) => op.adjoint(t).mul(x.conj()).real().sum(), [y])[0], op.forward(x), 1e-3, 1e-4)
  // forward and adjoint are the same bilinear form, so they have the same derivative with respect to the grid
  const flat = grid.reshape([3, 9, 7, 2]).mul(0.8)
  const table = await gridSampleTable(flat, [4, 5], { paddingMode: 'border' })
  const viaForward = m.grad((g) => gridSample(x.expand([3, 2, 4, 5]), g, { paddingMode: 'border' }).mul(y.conj()).real().sum(), [flat])[0]
  const viaAdjoint = m.grad((g) => m.operators.gridSampleAdjoint(y, g, table, { paddingMode: 'border' }).mul(x.conj()).real().sum(), [flat])[0]
  await assertClose(viaAdjoint, viaForward, 1e-3, 1e-4)
  // far outside of the image, where all taps of border and reflection padding fold back
  const far = await GridSamplingOp.create(null, grid.select(-1, 1).mul(4), grid.select(-1, 0).mul(4), {
    inputShape: new SpatialDimension(1, 4, 5),
    interpolationMode: 'bicubic',
    paddingMode: 'reflection',
  })
  await assertAdjoint(far, [3, 1, 4, 5], [3, 1, 9, 7])
})

test('grids from affine matrices, displacements, splines and velocities match the Python package', async () => {
  const ref = loadFixture('sampling')
  const affine = await GridSamplingOp.fromAffine(ref.affine, new SpatialDimension(1, 3, 4), { alignCorners: false })
  await assertClose(affine.grid, ref.affine_grid, 1e-4, 1e-5)
  const affine3 = await GridSamplingOp.fromAffine(ref.affine3, new SpatialDimension(2, 3, 4))
  await assertClose(affine3.grid, ref.affine3_grid, 1e-4, 1e-5)
  const [displacementY, displacementX] = ref.displacement.unbind(0)
  const displaced = await GridSamplingOp.fromDisplacement(null, displacementY, displacementX)
  await assertClose(displaced.grid, ref.displacement_grid, 1e-4, 1e-5)
  await assertClose(displaced.toDisplacement(), ref.displacement_back, 1e-4, 1e-5)
  // the batch of a 2D grid is not a z size, and the displacement follows the convention of the corners
  assert.deepEqual(displaced.inputShape.zyx, [1, 3, 4])
  const identity = await GridSamplingOp.fromAffine(m.tensor([[[1, 0, 0], [0, 1, 0]]]), new SpatialDimension(1, 3, 4), { alignCorners: false })
  await assertClose(identity.toDisplacement(), m.zeros([1, 2, 3, 4]), 0, 1e-5)
  const [controlY, controlX] = ref.control.unbind(0)
  const [shape, spacing] = [new SpatialDimension(1, 3, 4), new SpatialDimension(1, 2, 2)]
  await assertClose(GridSamplingOp.bsplineDisplacement(null, controlY, controlX, shape, spacing), ref.bspline_displacement, 1e-4, 1e-5)
  await assertClose((await GridSamplingOp.fromBspline(null, controlY, controlX, shape, spacing)).grid, ref.bspline_grid, 1e-4, 1e-5)
  const [velocityZ, velocityY, velocityX] = ref.velocity.unbind(0)
  const flow = await GridSamplingOp.fromStationaryVelocity(velocityZ, velocityY, velocityX, { squaringSteps: 3 })
  await assertClose(flow.grid, ref.velocity_grid, 1e-3, 1e-4)
  const inPlane = await GridSamplingOp.fromDisplacement(null, displacementY.narrow(0, 0, 1), displacementX.narrow(0, 0, 1), { paddingMode: 'border' })
  await assertClose((await flow.composeGrid(inPlane)).grid, ref.compose_3_2, 1e-3, 1e-4)
  await assertClose((await inPlane.composeGrid(flow)).grid, ref.compose_2_3, 1e-3, 1e-4)
  assert.deepEqual((await inPlane.composeGrid(flow)).inputShape.zyx, [2, 3, 4])
})

test('interpolation matches the Python package', async () => {
  const ref = loadFixture('sampling')
  const { interp, interpolate, applyLowres } = m.utils
  const [knots, knotValues] = [Array.from(await ref.knots.data()), Array.from(await ref.knot_values.data())]
  await assertClose(interp(ref.query, knots, knotValues), ref.interp, 1e-4, 1e-5)
  await assertClose(interp(ref.query, knots, knotValues, { left: -1, right: 3 }), ref.interp_fill, 1e-4, 1e-5)
  await assertClose(interp(m.tensor([1.5]), m.tensor(Int32Array.from([0, 2, 4])), m.tensor([0, 100, 40])), [75])
  await assertClose(interpolate(ref.data, [7, 4], [-2, -1]), ref.linear, 1e-4, 1e-5)
  await assertClose(interpolate(ref.data, [3, 4, 7], [0, 1, 2], 'linear', { alignCorners: true }), ref.linear_align, 1e-4, 1e-5)
  await assertClose(interpolate(ref.data, [3, 8], [-2, -1], 'nearest'), ref.nearest, 1e-4, 1e-5)
  await assertClose(interpolate(ref.data.real(), [2, 7], [1, 2], 'area'), ref.area, 1e-4, 1e-5)
  await assertClose(interpolate(ref.data, [8, 4], [-2, -1], 'cubic'), ref.cubic, 1e-4, 1e-5)
  await assertClose(interpolate(ref.data.real(), [3, 9], [-2, -1], 'cubic', { alignCorners: true }), ref.cubic_align, 1e-4, 1e-5)
  assert.equal(interpolate(ref.data, [5, 6], [-2, -1]), ref.data)
  assert.throws(() => interpolate(ref.data, [3], [-1], 'cubic'))
  await assertClose(applyLowres((x) => x.mul(2), [3, 3], [-2, -1])(ref.data), interpolate(interpolate(ref.data, [3, 3], [-2, -1]), [5, 6], [-2, -1]).mul(2))
  // the derivative of the interpolation is its adjoint
  const weight = new m.Generator(2).randn([2, 8, 4], 'complex64')
  const loss = (x: m.Tensor): m.Tensor => interpolate(x, [8, 4], [-2, -1], 'cubic').mul(weight).real().sum()
  const [gradient] = m.grad(loss, [ref.data])
  await assertClose(gradient.vdot(ref.data).real(), loss(ref.data).reshape([]), 1e-3, 1e-3)
})

test('slice projection matches the Python package', async () => {
  const ref = loadFixture('sampling')
  const { SliceProjectionOp } = m.operators
  const { GaussianRFPulse, SincRFPulse, SliceGaussian, SliceInterpolate, SliceSmoothedRectangular } = m.utils.sliceProfiles
  const inputShape = new SpatialDimension(3, 4, 5)
  const rotations = Rotation.fromMatrix(ref.rotation_matrix)
  const measured = new SliceInterpolate([1.5, -1.5, 0, -0.7, 0.7], [0, 0, 1, 0.8, 0.8])
  const projections = {
    default: await SliceProjectionOp.create(inputShape),
    rotated: await SliceProjectionOp.create(inputShape, {
      outputShape: new SpatialDimension(1, 4, 3),
      sliceRotation: rotations,
      sliceShift: m.tensor([0.4, -1]),
      globalOffset: new SpatialDimension(0.5, -0.3, 1),
      sliceProfile: new SliceGaussian(1.5),
      optimizeFor: 'adjoint',
    }),
    profiles: await SliceProjectionOp.create(inputShape, {
      outputShape: new SpatialDimension(1, 3, 3),
      sliceRotation: rotations.index(0),
      sliceProfile: [[new SliceSmoothedRectangular(2, 1)], [measured]],
      optimizeFor: 'forward',
    }),
  }
  for (const [name, projection] of Object.entries(projections)) {
    const volume = name === 'default' ? ref.volume : ref.volume.real()
    const slices = projection.forward(volume)
    await assertClose(slices, ref[`projection_${name}`], 1e-3, 1e-4)
    await assertClose(projection.adjoint(slices), ref[`projection_${name}_adjoint`], 1e-3, 1e-4)
  }
  await assertAdjoint(projections.rotated, [2, 3, 4, 5], [2, 2, 1, 4, 3])
  await assertAdjoint(projections.profiles, [3, 4, 5], [2, 1, 1, 3, 3])
  await assertClose(new GaussianRFPulse(0.3).forward(0.5, 2e-3, 2.5e-4), ref.rf_gauss, 1e-3, 0)
  await assertClose(new SincRFPulse(3, 0.4).forward(m.tensor([[0.5], [1]]), 2e-3, 2.5e-4), ref.rf_sinc, 1e-3, 1e-12)
  // the derivative of the projection is its adjoint
  const weight = new m.Generator(3).randn([2, 1, 4, 3], 'complex64')
  const [gradient] = m.grad((x) => projections.rotated.forward(x).mul(weight.conj()).real().sum(), [ref.volume])
  await assertClose(gradient, projections.rotated.adjoint(weight), 1e-3, 1e-4)
})
