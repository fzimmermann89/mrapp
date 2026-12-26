import type { SpatialDimension } from '../../data/SpatialDimension.ts'
import { tidy, where } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { uniformFilter } from '../../utils/filters.ts'

/**
 * Extrapolate coil sensitivity maps from high-signal regions by normalized convolution.
 *
 * The confidence is scaled to a maximum of one over each volume. Voxels with a confidence above 1e-3 keep their
 * values. The others are filled by repeated uniform filtering of the maps weighted with the confidence, divided
 * by the filtered confidence. The number of repetitions is the largest spatial size divided by the largest
 * filter width, between 1 and 10. Voxels that are not reached, and non-finite values, are zero.
 *
 * @param csm - Coil sensitivity maps, shape `(..., coils, z, y, x)`.
 * @param confidence - Confidence map, e.g. the root-sum-of-squares image, shape `(..., z, y, x)`.
 * @param smoothingWidth - Width in voxels of the kernel of the normalized convolution along z, y and x.
 * @returns Extrapolated coil sensitivity maps with the shape of `csm`. They are not normalized.
 */
export function extrapolateCsm(csm: Tensor, confidence: Tensor, smoothingWidth: SpatialDimension<number>): Tensor {
  const eps = 1e-12
  const dims = [-3, -2, -1]
  const width = smoothingWidth.zyx
  const nIterations = Math.min(10, Math.max(1, Math.ceil(Math.max(...csm.shape.slice(-3)) / Math.max(...width))))
  return tidy(() => {
    let weight = confidence.div(confidence.max(dims, true).clamp(eps)).clamp(0, 1)
    const valid = weight.gt(1e-3).unsqueeze(-4)
    let filled = where(valid, csm, 0)
    for (let iteration = 0; iteration < nIterations; iteration++) {
      const weightFiltered = uniformFilter(weight, width, dims).clamp(undefined, 1)
      const filledFiltered = uniformFilter(filled.mul(weight.unsqueeze(-4)), width, dims).div(weightFiltered.unsqueeze(-4).clamp(eps))
      filled = where(valid, csm, filledFiltered)
      weight = weightFiltered
    }
    return where(filled.isFinite(), filled, 0)
  })
}
