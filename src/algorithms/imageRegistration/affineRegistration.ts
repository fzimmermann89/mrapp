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

/** Options of {@link affineRegistration}. */
export interface AffineRegistrationOptions {
  /** Weight or mask of the similarity measure, downsampled like the images. Without it no weighting is applied. */
  weight?: Tensor
  /**
   * Positive factor by which the images are downsampled along z, y and x before the registration. Axes keep at
   * least 3 samples, or their size if that is smaller. Default 1.
   */
  downsamplingFactor?: number
  /** Window size in voxels of the NCC similarity measure, clipped to the downsampled image size. Default 9. */
  windowSize?: number
  /** Maximum number of iterations of the LBFGS optimizer. Default 50. */
  maxIterations?: number
  /** Weight of the L2 regularization of the deviation of the affine matrix from its initial value. Default 1e-4. */
  regularizationWeight?: number
  /** Initial affine matrix of shape `(*batch, 2, 3)` in 2D or `(*batch, 3, 4)` in 3D. Default: the identity. */
  initialAffine?: Tensor
}

/** Sampling used by the registrations: linear interpolation, values of the border outside, aligned corners. */
export const SAMPLING: GridSampleOptions = { interpolationMode: 'bilinear', paddingMode: 'border', alignCorners: true }

/**
 * Validate the inputs of a registration.
 *
 * @param fixed - Fixed image.
 * @param moving - Moving image.
 * @param downsamplingFactor - Downsampling factor of the level.
 * @throws Unless `fixed` and `moving` have the same shape `(*batch, channels, z, y, x)` with at least 5 dimensions
 *   and the downsampling factor is positive.
 */
export function checkImages(fixed: Tensor, moving: Tensor, downsamplingFactor: number): void {
  if (fixed.shape.join() !== moving.shape.join()) {
    throw new Error(`fixed and moving must have same shape, got [${fixed.shape}] and [${moving.shape}].`)
  }
  if (fixed.rank < 5) throw new Error(`Expected at least 5 dimensions (*batch, channels, z, y, x), got ${fixed.rank}.`)
  if (downsamplingFactor <= 0) throw new Error(`downsamplingFactor must be positive, got ${downsamplingFactor}.`)
}

/**
 * Sample a volume at the positions of a grid, in 2D or 3D. Differentiable with respect to the grid.
 *
 * @param image - Image of shape `(batch, channels, z, y, x)`; `z` has to be 1 for a 2D grid.
 * @param grid - Sampling positions in normalized coordinates, shape `(batch, y, x, 2)` or `(batch, z, y, x, 3)`.
 * @returns Sampled image of shape `(batch, channels, z, y, x)` with the spatial shape of the grid.
 */
export function sampleVolume(image: Tensor, grid: Tensor): Tensor {
  if (grid.shape.at(-1) === 3) return gridSample(image, grid, SAMPLING)
  return gridSample(image.squeeze(-3), grid, SAMPLING).unsqueeze(-3)
}

/**
 * Run one affine registration level.
 *
 * Both images are downsampled by area averaging. LBFGS with a strong Wolfe line search then finds the affine
 * matrix that maximizes the local normalized cross-correlation (NCC) between the fixed image and the resampled
 * moving image, minus the mean squared deviation of the matrix from its initial value times
 * `regularizationWeight`. Images with `z = 1` are registered in 2D. Each batch element gets its own matrix.
 *
 * @param fixed - Fixed image, shape `(*batch, channels, z, y, x)`.
 * @param moving - Moving image of the same shape.
 * @param options - See {@link AffineRegistrationOptions}.
 * @returns The operator that resamples `moving` at full resolution to align it to `fixed`.
 * @throws If the images differ in shape, have less than 5 dimensions, or the downsampling factor is not positive.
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
