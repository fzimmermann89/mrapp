import { SpatialDimension } from '../../data/SpatialDimension.ts'
import { einsum, polar, tensor, tidy, where } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { uniformFilter } from '../../utils/filters.ts'
import { normalizeIndex } from '../../utils/reshape.ts'
import { vectorNorm } from '../../utils/vectorNorm.ts'
import { extrapolateCsm } from './extrapolate.ts'

export interface WalshOptions {
  /** Resolve the phase ambiguity of the eigenvectors relative to the data. Default true. */
  alignPhase?: boolean
  /** Extrapolate the maps into low-signal regions. */
  extrapolate?: boolean
  /**
   * Leading dimension over which the coil covariances are summed, e.g. echoes. It is kept as a singleton and the
   * phase alignment uses the first image along it.
   */
  poolDim?: number
}

/** The widths of a smoothing filter in z, y, x; a number is used for all directions with more than one voxel. */
export function smoothingWidths(smoothingWidth: SpatialDimension<number> | number, nZ: number): SpatialDimension<number> {
  if (typeof smoothingWidth !== 'number') return smoothingWidth
  return new SpatialDimension(nZ > 1 ? smoothingWidth : 1, smoothingWidth, smoothingWidth)
}

/** Scale maps `(..., coils, z, y, x)` to unit norm over the coils. Voxels without signal get one in the first coil. */
export function normalizeCsm(csm: Tensor): Tensor {
  const eps = 1e-12
  const nCoils = csm.shape.at(-4)!
  const norm = vectorNorm(csm, -4, true)
  const fallback = tensor(Float32Array.from({ length: nCoils }, (_, coil) => Number(coil === 0)), { shape: [nCoils, 1, 1, 1] })
  return where(norm.isFinite().logicalAnd(norm.gt(eps)), csm.div(norm.clamp(eps)), fallback.cast(csm.dtype))
}

/**
 * Coil sensitivity maps `(..., coils, z, y, x)` from coil images of the same shape using Walsh's method.
 *
 * The covariance of the coils in each voxel is smoothed with a uniform filter of `smoothingWidth` and its
 * dominant eigenvector, found by power iterations, is the sensitivity map.
 */
export function walsh(coilImages: Tensor, smoothingWidth: SpatialDimension<number> | number, options: WalshOptions = {}): Tensor {
  const { alignPhase = true, extrapolate = false } = options
  const nPowerIterations = 10
  const eps = 1e-12
  let poolDim: number | undefined
  if (options.poolDim !== undefined) {
    poolDim = normalizeIndex(coilImages.rank, options.poolDim)
    if (poolDim >= coilImages.rank - 4) throw new Error('poolDim must index a leading dimension, not coils or space.')
  }
  const width = smoothingWidths(smoothingWidth, coilImages.shape.at(-3)!)

  return tidy(() => {
    let images = coilImages.unsqueeze(-1)
    if (poolDim !== undefined) images = coilImages.moveaxis(poolDim, -1).unsqueeze(poolDim)
    let coilCovariance = einsum('... coilOut z y x pool, ... coilIn z y x pool -> ... coilOut coilIn z y x', images, images.conj())
    coilCovariance = uniformFilter(coilCovariance, width.zyx, [-3, -2, -1])

    let v = coilCovariance.sum(-4)
    for (let iteration = 0; iteration < nPowerIterations; iteration++) {
      v = v.div(vectorNorm(v, -4, true).add(eps))
      v = einsum('... coilOut coilIn z y x, ... coilIn z y x -> ... coilOut z y x', coilCovariance, v)
    }
    let csm = v.div(vectorNorm(v, -4, true).add(eps))

    if (alignPhase) {
      let dSum = images.select(-1, 0).sum([-3, -2, -1])
      dSum = dSum.div(vectorNorm(dSum, -1, true).add(eps))
      const phaseMap = einsum('... coils, ... coils z y x -> ... z y x', dSum.conj(), csm).angle()
      csm = csm.mul(polar(1, phaseMap.neg()).unsqueeze(-4))
    }
    if (extrapolate) {
      const energy = images.abs().square().sum([-5, -1])
      csm = extrapolateCsm(csm, energy.sqrt(), width)
    }
    return normalizeCsm(csm)
  })
}
