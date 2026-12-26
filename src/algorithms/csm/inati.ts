import type { SpatialDimension } from '../../data/SpatialDimension.ts'
import { einsum, polar, tidy } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { uniformFilter } from '../../utils/filters.ts'
import { vectorNorm } from '../../utils/vectorNorm.ts'
import { extrapolateCsm } from './extrapolate.ts'
import { normalizeCsm, smoothingWidths } from './walsh.ts'

export interface InatiOptions {
  /** Number of iterations that refine the combined image and the maps. Default 10. */
  nIterations?: number
  /** Extrapolate the maps into low-signal regions. */
  extrapolate?: boolean
}

/**
 * Coil sensitivity maps `(..., coils, z, y, x)` from coil images of the same shape using the iterative Inati method.
 *
 * Alternates between maps obtained by smoothing the coil images relative to the combined image with a uniform
 * filter of the odd `smoothingWidth`, and the image combined with these maps. The global phase is aligned in
 * each iteration.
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
