import type { SpatialDimension } from '../../data/SpatialDimension.ts'
import { tidy, where } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { uniformFilter } from '../../utils/filters.ts'

/**
 * Extrapolate coil sensitivity maps `(..., coils, z, y, x)` from high-signal regions by normalized convolution.
 *
 * `confidence` has shape `(..., z, y, x)`; voxels above 1e-3 of its maximum keep their values, the others are
 * filled by repeated averaging over `smoothingWidth` weighted with the confidence.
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
