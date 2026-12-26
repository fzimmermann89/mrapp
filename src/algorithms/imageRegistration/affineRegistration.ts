import { SpatialDimension } from '../../data/SpatialDimension.ts'
import { GridSamplingOp } from '../../operators/GridSamplingOp.ts'
import { L2NormSquared } from '../../operators/functionals/L2NormSquared.ts'
import { NCC } from '../../operators/functionals/NCC.ts'
import { gridSample } from '../../operators/gridSample.ts'
import type { GridSampleOptions } from '../../operators/gridSample.ts'
import { eye, tidyAsync } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { interpolate } from '../../utils/interpolate.ts'
import { lbfgs } from '../optimizers/lbfgs.ts'

export interface AffineRegistrationOptions {
  /** Weight or mask. Without it no weighting is applied. */
  weight?: Tensor
  downsamplingFactor?: number
  /** Window size of the NCC similarity measure. */
  windowSize?: number
  /** Maximum number of iterations of the LBFGS optimizer. */
  maxIterations?: number
  /** Weight of the L2 regularization of the affine matrix. */
  regularizationWeight?: number
  /** Initial affine matrix of shape `(*batch, 2, 3)` or `(*batch, 3, 4)`. The identity by default. */
  initialAffine?: Tensor
}

export const SAMPLING: GridSampleOptions = { interpolationMode: 'bilinear', paddingMode: 'border', alignCorners: true }

/** Throw unless `fixed` and `moving` are images of the same shape `(*batch, channels, z, y, x)`. */
export function checkImages(fixed: Tensor, moving: Tensor, downsamplingFactor: number): void {
  if (fixed.shape.join() !== moving.shape.join()) {
    throw new Error(`fixed and moving must have same shape, got [${fixed.shape}] and [${moving.shape}].`)
  }
  if (fixed.rank < 5) throw new Error(`Expected at least 5 dimensions (*batch, channels, z, y, x), got ${fixed.rank}.`)
  if (downsamplingFactor <= 0) throw new Error(`downsamplingFactor must be positive, got ${downsamplingFactor}.`)
}

/**
 * `image` of shape `(batch, channels, z, y, x)` sampled at `grid` of shape `(batch, y, x, 2)` or
 * `(batch, z, y, x, 3)`. Differentiable with respect to the grid.
 */
export function sampleVolume(image: Tensor, grid: Tensor): Tensor {
  if (grid.shape.at(-1) === 3) return gridSample(image, grid, SAMPLING)
  return gridSample(image.squeeze(-3), grid, SAMPLING).unsqueeze(-3)
}

/**
 * Run one affine registration level.
 *
 * `fixed` and `moving` have the shape `(*batch, channels, z, y, x)`; images with `z = 1` are registered in 2D.
 * Returns the operator that moves `moving` onto `fixed`.
 */
export async function affineRegistration(fixed: Tensor, moving: Tensor, options: AffineRegistrationOptions = {}): Promise<GridSamplingOp> {
  const { weight, downsamplingFactor = 1, windowSize = 9, maxIterations = 50, regularizationWeight = 1e-4, initialAffine } = options
  checkImages(fixed, moving, downsamplingFactor)
  const batchShape = fixed.shape.slice(0, -4)
  const dim = fixed.shape.at(-3)! > 1 ? 3 : 2
  return tidyAsync(async (own) => {
    const [affine] = own(await own(() => {
    // thin volumes keep up to three slices, which a 3D affine transformation needs
    const downsampledShape = fixed.shape.slice(-3).map((size) => Math.max(Math.min(size, 3), Math.floor(size / downsamplingFactor)))
    const nonUnitShape = downsampledShape.filter((size) => size > 1)
    const windowSizeLevel = nonUnitShape.length ? Math.min(windowSize, ...nonUnitShape) : 1
    const level = (image: Tensor): Tensor => interpolate(image.flatten(0, -5), downsampledShape, [-3, -2, -1], 'area')
    const [fixedLevel, movingLevel] = [level(fixed), level(moving)]
    const initial = initialAffine?.flatten(0, -3) ?? eye(dim + 1).narrow(0, 0, dim).expand([fixedLevel.shape[0], dim, dim + 1])
    const similarity = new NCC(fixedLevel, { weight: weight && level(weight), windowSize: windowSizeLevel, reduction: 'full' })
    const regularization = new L2NormSquared({ target: initial, divideByN: true, weight: regularizationWeight })
    const inputShape = new SpatialDimension(...(downsampledShape as [number, number, number]))
    const objective = (matrix: Tensor): Tensor => {
      const moved = sampleVolume(movingLevel, GridSamplingOp.affineGrid(matrix, inputShape))
      return regularization.forward(matrix).sub(similarity.forward(moved))
    }
    return lbfgs(objective, [initial], { maxIterations, maxEvaluations: Math.max(1, 2 * maxIterations), lineSearch: 'strongWolfe' })
    }))
    const [z, y, x] = moving.shape.slice(-3)
    return GridSamplingOp.fromAffine(own(() => affine.unflatten(0, batchShape)), new SpatialDimension(z, y, x), SAMPLING)
  })
}
