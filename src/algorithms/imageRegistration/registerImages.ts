import { SpatialDimension } from '../../data/SpatialDimension.ts'
import type { GridSamplingOp } from '../../operators/GridSamplingOp.ts'
import { tidyAsync } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { affineRegistration } from './affineRegistration.ts'
import { splineRegistration } from './splineRegistration.ts'

export interface RegisterImagesOptions {
  /** Downsampling factors of the levels of the spline pyramid. */
  splineDownsamplingFactors?: readonly number[]
  /** Window sizes of the NCC similarity measure in the spline pyramid. */
  splineWindowSizes?: readonly number[]
  /** Spacings of the control points in the spline pyramid. */
  splineControlPointSpacings?: readonly SpatialDimension[]
  /** Weights of the regularization of the displacement in the spline pyramid. */
  splineRegularizationWeights?: readonly number[]
  /** Weight or mask. Without it no weighting is applied. */
  weight?: Tensor
  affineDownsamplingFactor?: number
  affineWindowSize?: number
  affineMaxIterations?: number
  affineRegularizationWeight?: number
  splineMaxIterations?: number
}

/**
 * Run an affine registration followed by a pyramid of B-spline registrations.
 *
 * `fixed` and `moving` have the shape `(*batch, channels, z, y, x)`. Returns one operator that moves `moving` onto
 * `fixed`.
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
