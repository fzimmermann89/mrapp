import type { SpatialDimension } from '../../data/SpatialDimension.ts'
import { einsum, polar, tidy } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { uniformFilter } from '../../utils/filters.ts'
import { vectorNorm } from '../../utils/vectorNorm.ts'
import { extrapolateCsm } from './extrapolate.ts'
import { normalizeCsm, smoothingWidths } from './walsh.ts'

/** Options of {@link inati}. */
export interface InatiOptions {
  /** Number of iterations that refine the combined image and the maps, at least 1. Default 10. */
  nIterations?: number
  /** Extrapolate the estimated maps into low-signal regions, see {@link extrapolateCsm}. Default `false`. */
  extrapolate?: boolean
}

/**
 * Calculate coil sensitivity maps using the iterative Inati method [INA2014].
 *
 * An alternating minimization estimates the combined image and the coil sensitivities together. Compared to
 * covariance-based methods such as {@link walsh} it needs less memory and enforces spatial phase coherence.
 *
 * The algorithm follows these steps:
 *
 * 1. Initialize the combined image by combining the coils with the normalized sum of each coil image over space.
 * 2. For `nIterations` iterations:
 *    - Update the maps by multiplying the coil images with the conjugate combined image, smoothing the result
 *      with a uniform filter and normalizing over the coils.
 *    - Update the combined image with the new maps (SENSE combination).
 *    - Align the global phase, which avoids phase singularities and keeps the maps smooth.
 * 3. Normalize the maps to unit 2-norm over the coils.
 *
 * Leading dimensions are processed independently. Use `CsmData` to keep the maps together with their header.
 *
 * References:
 * - [INA2013] Inati S, Hansen M, Kellman P (2013) A solution to the phase problem in adaptive coil combination.
 *   Proceedings of the 21st Annual Meeting of ISMRM, Salt Lake City, USA, 2672.
 * - [INA2014] Inati S, Hansen M, Kellman P (2014) A Fast Optimal Method for Coil Sensitivity Estimation and
 *   Adaptive Coil Combination for Complex Images. Proceedings of Joint Annual Meeting ISMRM-ESMRMB, Milan,
 *   Italy, 7115.
 *
 * @param coilImg - Images of each coil element, shape `(..., coils, z, y, x)`.
 * @param smoothingWidth - Size in voxels of the smoothing kernel along z, y and x, which has to be odd. A number is
 *   used for y and x, and for z if there is more than one slice.
 * @param options - See {@link InatiOptions}.
 * @returns Coil sensitivity maps, shape `(..., coils, z, y, x)`.
 * @throws If `nIterations` is below 1 or a smoothing width is even.
 */
export function inati(coilImg: Tensor, smoothingWidth: SpatialDimension<number> | number, options: InatiOptions = {}): Tensor {
  const { nIterations = 10, extrapolate = false } = options
  const eps = 1e-12
  if (nIterations < 1) throw new Error(`nIterations must be at least 1, got ${nIterations}`)
  const width = smoothingWidths(smoothingWidth, coilImg.shape.at(-3)!)
  if (width.zyx.some((size) => size % 2 !== 1)) throw new Error('smoothingWidth must be odd')
  const unit = (dSum: Tensor): Tensor => dSum.div(vectorNorm(dSum, -1, true).add(eps))

  return tidy(() => {
    let combinedImg = einsum('... c, ... c z y x -> ... z y x', unit(coilImg.sum([-3, -2, -1])).conj(), coilImg)
    let csm = coilImg
    for (let iteration = 0; iteration < nIterations; iteration++) {
      csm = uniformFilter(coilImg.mul(combinedImg.conj().unsqueeze(-4)), width.zyx, [-3, -2, -1])
      csm = csm.div(vectorNorm(csm, -4, true).add(eps))
      combinedImg = einsum('... c z y x, ... c z y x -> ... z y x', coilImg, csm.conj())
      const dSum = unit(csm.mul(combinedImg.unsqueeze(-4)).sum([-3, -2, -1]))
      const phase = einsum('... c, ... c z y x -> ... z y x', dSum.conj(), csm).angle()
      combinedImg = combinedImg.mul(polar(1, phase))
      csm = csm.mul(polar(1, phase.neg()).unsqueeze(-4))
    }
    if (extrapolate) csm = extrapolateCsm(csm, coilImg.abs().square().sum(-4).sqrt(), width)
    return normalizeCsm(csm)
  })
}
