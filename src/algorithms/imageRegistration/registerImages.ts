import { SpatialDimension } from '../../data/SpatialDimension.ts'
import type { GridSamplingOp } from '../../operators/GridSamplingOp.ts'
import { tidyAsync } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { affineRegistration } from './affineRegistration.ts'
import { splineRegistration } from './splineRegistration.ts'

/** Options of {@link registerImages}. The spline options hold one entry per level of the pyramid. */
export interface RegisterImagesOptions {
  /** Downsampling factors of the levels of the spline pyramid. Default `[8, 4, 2]`. */
  splineDownsamplingFactors?: readonly number[]
  /** Window sizes of the NCC similarity measure in the spline pyramid. Default `[21, 15, 11]`. */
  splineWindowSizes?: readonly number[]
  /** Spacings of the control points in the spline pyramid, in voxels of the full resolution. Default 24, 16, 12. */
  splineControlPointSpacings?: readonly SpatialDimension[]
  /** Weights of the L2 regularization of the displacement in the spline pyramid. Default `[0.2, 0.1, 0.05]`. */
  splineRegularizationWeights?: readonly number[]
  /** Weight or mask of the similarity measure. Without it no weighting is applied. */
  weight?: Tensor
  /** Downsampling factor of the affine registration. Default 4. */
  affineDownsamplingFactor?: number
  /** Window size of the NCC similarity measure in the affine registration. Default 11. */
  affineWindowSize?: number
  /** Maximum number of iterations of the LBFGS optimizer of the affine registration. Default 20. */
  affineMaxIterations?: number
  /** Weight of the L2 regularization of the affine matrix. Default 1e-4. */
  affineRegularizationWeight?: number
  /** Maximum number of iterations of the LBFGS optimizer of each level of the spline pyramid. Default 40. */
  splineMaxIterations?: number
}

/**
 * Run an affine registration followed by a pyramid of B-spline registrations.
 *
 * Each level registers the image that the operator of the level before has moved, see
 * {@link affineRegistration} and {@link splineRegistration}. The sampling grids of all levels are composed to a
 * single operator.
 *
 * @param fixed - Fixed image, shape `(*batch, channels, z, y, x)`.
 * @param moving - Moving image of the same shape.
 * @param options - See {@link RegisterImagesOptions}.
 * @returns One operator that resamples `moving` to align it to `fixed`.
 * @throws If the spline options differ in length or the images are invalid.
 */
export async function registerImages(fixed: Tensor, moving: Tensor, options: RegisterImagesOptions = {}): Promise<GridSamplingOp> {
  const {
    splineDownsamplingFactors = [8, 4, 2],
    splineWindowSizes = [21, 15, 11],
    splineControlPointSpacings = [new SpatialDimension(24, 24, 24), new SpatialDimension(16, 16, 16), new SpatialDimension(12, 12, 12)],
    splineRegularizationWeights = [0.2, 0.1, 0.05],
    weight,
    splineMaxIterations = 40,
  } = options
  const numberOfLevels = splineDownsamplingFactors.length
  if ([splineWindowSizes, splineControlPointSpacings, splineRegularizationWeights].some((level) => level.length !== numberOfLevels)) {
    throw new Error('Spline level arguments must all have the same length.')
  }
  // the operators of all levels but the result are freed
  return tidyAsync(async (own) => {
    let operator = own(
      await affineRegistration(fixed, moving, {
        weight,
        downsamplingFactor: options.affineDownsamplingFactor ?? 4,
        windowSize: options.affineWindowSize ?? 11,
        maxIterations: options.affineMaxIterations ?? 20,
        regularizationWeight: options.affineRegularizationWeight ?? 1e-4,
      }),
    )
    // each level registers the image that the operator of the level before has moved
    let previous = operator
    let moved = moving
    for (let level = 0; level < numberOfLevels; level++) {
      moved = own(() => previous.forward(moved))
      previous = own(
        await splineRegistration(fixed, moved, {
          downsamplingFactor: splineDownsamplingFactors[level],
          windowSize: splineWindowSizes[level],
          controlPointSpacing: splineControlPointSpacings[level],
          regularizationWeight: splineRegularizationWeights[level],
          weight,
          maxIterations: splineMaxIterations,
        }),
      )
      operator = own(await previous.composeGrid(operator))
    }
    return operator
  })
}
