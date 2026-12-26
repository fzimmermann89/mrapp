import { SpatialDimension } from '../../data/SpatialDimension.ts'
import { einsum, polar, step, tensor, tidy, where } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { uniformFilter } from '../../utils/filters.ts'
import { normalizeIndex } from '../../utils/reshape.ts'
import { extrapolateCsm } from './extrapolate.ts'

/**
 * Start of the power iteration for the dominant eigenvector of coil covariance matrices.
 *
 * This is the sum of the columns plus a small part of the column with the largest diagonal element, which breaks
 * symmetries. Where the columns cancel, e.g. for coils of opposite phase, it is that column alone.
 *
 * @param covariance - Covariance matrices, shape `(..., coils, coils, z, y, x)`.
 * @returns Vectors of shape `(..., coils, z, y, x)`, not normalized.
 */
export function powerIterationStart(covariance: Tensor): Tensor {
  const strongest = einsum('... coil coil z y x -> ... coil z y x', covariance).real().argmax(-4, true)
  const column = covariance.takeAlongDim(strongest.unsqueeze(-4), -4).squeeze(-4)
  const combined = covariance.sum(-4).add(column.mul(0.01))
  return where(combined.norm(-4, true).gt(column.norm(-4, true).mul(1e-3)), combined, column)
}

/** Options of {@link walsh}. */
export interface WalshOptions {
  /** Resolve the phase ambiguity of the eigenvectors relative to the data [INA2013]. Default `true`. */
  alignPhase?: boolean
  /** Extrapolate the estimated maps into low-signal regions, see {@link extrapolateCsm}. Default `false`. */
  extrapolate?: boolean
  /**
   * Leading dimension over which the coil covariance matrices are summed, e.g. an echo axis. It is kept as a
   * singleton in the output. The phase alignment uses the first image along it, without complex averaging.
   */
  poolDim?: number
}

/**
 * Widths of a smoothing filter along z, y and x.
 *
 * @param smoothingWidth - Widths per direction, returned as they are, or one number for all directions.
 * @param nZ - Number of slices. A number is not used along z if there is only one slice; the width there is 1.
 * @returns The widths in voxels.
 */
export function smoothingWidths(smoothingWidth: SpatialDimension<number> | number, nZ: number): SpatialDimension<number> {
  if (typeof smoothingWidth !== 'number') return smoothingWidth
  return new SpatialDimension(nZ > 1 ? smoothingWidth : 1, smoothingWidth, smoothingWidth)
}

/**
 * Normalize coil sensitivity maps to unit 2-norm over the coils.
 *
 * @param csm - Coil sensitivity maps, shape `(..., coils, z, y, x)`.
 * @returns Normalized maps of the same shape. Voxels with a vanishing or non-finite norm are one in the first coil
 *   and zero in the others.
 */
export function normalizeCsm(csm: Tensor): Tensor {
  const eps = 1e-12
  const nCoils = csm.shape.at(-4)!
  const norm = csm.norm(-4, true)
  const fallback = tensor(Float32Array.from({ length: nCoils }, (_, coil) => Number(coil === 0)), { shape: [nCoils, 1, 1, 1] })
  return where(norm.isFinite().logicalAnd(norm.gt(eps)), csm.div(norm.clamp(eps)), fallback.cast(csm.dtype))
}

/**
 * Calculate coil sensitivity maps using Walsh's method [WAL2000].
 *
 * The maps are computed from complex coil images, assuming sensitivities that change slowly in space. The
 * algorithm follows these steps:
 *
 * 1. Compute the covariance matrix of the coil images in each voxel, which captures the relation of the signals
 *    of the coils.
 * 2. Smooth the covariance matrices over space with a uniform filter of `smoothingWidth`, to reduce noise and
 *    enforce spatial consistency.
 * 3. Approximate the dominant eigenvector of the covariance matrix in each voxel by 10 power iterations.
 * 4. Normalize the eigenvectors to unit 2-norm over the coils.
 * 5. With `alignPhase`, align the global phase of the eigenvectors to a reference derived from the coil data
 *    [INA2013]. This prevents phase singularities, which cause destructive interference when the maps are
 *    interpolated or downsampled.
 *
 * Leading dimensions are processed independently. Use `CsmData` to keep the maps together with their header.
 *
 * References:
 * - [WAL2000] Walsh DO, Gmitro AF, Marcellin MW (2000) Adaptive reconstruction of phased array MR imagery. MRM 43
 * - [INA2013] Inati S, Hansen M, Kellman P (2013) A solution to the phase problem in adaptive coil combination.
 *   Proceedings of the 21st Annual Meeting of ISMRM, Salt Lake City, USA, 2672.
 *
 * @param coilImages - Images of each coil element, shape `(..., coils, z, y, x)`.
 * @param smoothingWidth - Width in voxels of the smoothing filter along z, y and x. A number is used for y and x,
 *   and for z if there is more than one slice.
 * @param options - See {@link WalshOptions}.
 * @returns Coil sensitivity maps, shape `(..., coils, z, y, x)`, with `poolDim` reduced to size one if given.
 * @throws If `poolDim` is not a leading dimension.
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
    const coilCovariance = tidy(() =>
      uniformFilter(einsum('... coilOut z y x pool, ... coilIn z y x pool -> ... coilOut coilIn z y x', images, images.conj()), width.zyx, [-3, -2, -1]),
    )

    let v = powerIterationStart(coilCovariance)
    for (let iteration = 0; iteration < nPowerIterations; iteration++) {
      v = step(v, (v) => einsum('... coilOut coilIn z y x, ... coilIn z y x -> ... coilOut z y x', coilCovariance, v.div(v.norm(-4, true).add(eps))))
    }
    let csm = v.div(v.norm(-4, true).add(eps))

    if (alignPhase) {
      let dSum = images.select(-1, 0).sum([-3, -2, -1])
      dSum = dSum.div(dSum.norm(-1, true).add(eps))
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
