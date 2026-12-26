import { SpatialDimension } from '../../data/SpatialDimension.ts'
import { FiniteDifferenceOp } from '../../operators/FiniteDifferenceOp.ts'
import { GridSamplingOp } from '../../operators/GridSamplingOp.ts'
import { L2NormSquared } from '../../operators/functionals/L2NormSquared.ts'
import { NCC } from '../../operators/functionals/NCC.ts'
import { tidyAsync, zeros } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { interpolate } from '../../utils/interpolate.ts'
import { lbfgs } from '../optimizers/lbfgs.ts'
import { SAMPLING, checkImages, sampleVolume } from './affineRegistration.ts'

export interface SplineRegistrationOptions {
  downsamplingFactor: number
  /** Window size of the NCC similarity measure. */
  windowSize: number
  /** Spacing of the control points in voxels of the full resolution. */
  controlPointSpacing: SpatialDimension
  /** Weight of the L2 regularization of the second differences of the displacement. */
  regularizationWeight: number
  /** Weight or mask. Without it no weighting is applied. */
  weight?: Tensor
  /** Maximum number of iterations of the LBFGS optimizer. */
  maxIterations?: number
}

/** The components (z, y, x) of control points or displacements of shape `(dim, ...)`, z is `null` in 2D. */
const components = (stacked: Tensor): [Tensor | null, Tensor, Tensor] => {
  const parts = stacked.unbind(0)
  return [parts.at(-3) ?? null, parts.at(-2)!, parts.at(-1)!]
}

/**
 * Run one B-spline registration level.
 *
 * `fixed` and `moving` have the shape `(*batch, channels, z, y, x)`; images with `z = 1` are registered in 2D.
 * Returns the operator that moves `moving` onto `fixed`.
 */
export async function splineRegistration(fixed: Tensor, moving: Tensor, options: SplineRegistrationOptions): Promise<GridSamplingOp> {
  const { downsamplingFactor, windowSize, controlPointSpacing, regularizationWeight, weight, maxIterations = 120 } = options
  checkImages(fixed, moving, downsamplingFactor)
  const dim = fixed.shape.at(-3) === 1 ? 2 : 3
  const batchShape = fixed.shape.slice(0, -4)
  return tidyAsync(async (own) => {
    const [controlPoints] = own(await own(() => {
    const downsampledShape = fixed.shape.slice(-3).map((size) => Math.max(1, Math.floor(size / downsamplingFactor)))
    const windowSizeLevel = Math.min(windowSize, ...downsampledShape.filter((size) => size > 1))
    const spatial = [-3, -2, -1].slice(-dim)
    const level = (image: Tensor): Tensor => interpolate(image.flatten(0, -5), downsampledShape.slice(-dim), spatial, 'area')
    const [fixedLevel, movingLevel] = [level(fixed), level(moving)]
    const levelSpacing = controlPointSpacing.zyx.map((spacing) => spacing / downsamplingFactor)
    const controlGridShape = downsampledShape.slice(-dim).map((size, d) => Math.floor((size - 1) / levelSpacing.slice(-dim)[d]) + 4)
    const initial = zeros([dim, fixedLevel.shape[0], ...controlGridShape])

    const penalty = new L2NormSquared({ divideByN: true, weight: regularizationWeight })
    const differences = new FiniteDifferenceOp(spatial, 'secondDifference', 'zeros')
    const similarity = new NCC(fixedLevel, { weight: weight && level(weight), windowSize: windowSizeLevel, reduction: 'full' })
    const inputShape = new SpatialDimension(...(downsampledShape as [number, number, number]))
    const spacing = new SpatialDimension(...(levelSpacing as [number, number, number]))
    const objective = (points: Tensor): Tensor => {
      const displacement = GridSamplingOp.bsplineDisplacement(...components(points), inputShape, spacing)
      const moved = sampleVolume(movingLevel, GridSamplingOp.displacementGrid(...components(displacement)))
      return penalty.forward(differences.forward(displacement)).sub(similarity.forward(moved))
    }
    return lbfgs(objective, [initial], { maxIterations, maxEvaluations: Math.max(1, 2 * maxIterations), lineSearch: 'strongWolfe' })
    }))
    // convert the displacements from downsampled voxels to voxels of the full resolution
    const scaled = own(() => components(controlPoints.unflatten(1, batchShape).mul(downsamplingFactor)))
    const [z, y, x] = fixed.shape.slice(-3)
    const { interpolationMode, paddingMode } = SAMPLING
    return GridSamplingOp.fromBspline(...scaled, new SpatialDimension(z, y, x), controlPointSpacing, { interpolationMode, paddingMode })
  })
}
