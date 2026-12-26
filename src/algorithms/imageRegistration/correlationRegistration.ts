import { SpatialDimension } from '../../data/SpatialDimension.ts'
import { ones, tensor, tidy, where } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { gaussianFilter } from '../../utils/filters.ts'
import { padOrCrop } from '../../utils/padOrCrop.ts'

/** Options of {@link correlationRegistration}. */
export interface CorrelationRegistrationOptions {
  /**
   * Mask or weight with the spatial shape of the images. Values outside are suppressed in both the fixed and the
   * moving image. The mask is smoothed and scaled to a maximum of one before it is applied.
   */
  mask?: Tensor
  /** Standard deviation of the Gaussian smoothing of the mask in voxels. Default 1.5. */
  smoothMaskSigma?: number
  /**
   * Boolean mask of the allowed shifts with shape `(*batch, 1, z-shift, y-shift, x-shift)` and zero shift in its
   * centre. Shifts outside of the mask are forbidden: `ones([1, 1, 10, 10, 10])` allows shifts from -5 to 4.
   */
  searchMask?: Tensor
}

/**
 * Estimate a 2D or 3D shift using an FFT-based normalized cross-correlation.
 *
 * The images are centered by their joint mean, weighted with the mask and correlated for all integer shifts,
 * summed over the channels. The correlation is normalized by the energies of both images in the overlap. Shifts
 * for which the masks overlap by less than half of the maximum are excluded. The shift with the largest
 * correlation is refined to a fraction of a voxel by a parabola through the peak and its two neighbours along each
 * axis.
 *
 * @param fixed - Fixed image, shape `(*batch, channels, z, y, x)`.
 * @param moving - Moving image of the same shape. Complex images are registered phase-sensitively; pass magnitude
 *   images to ignore the phase.
 * @param options - See {@link CorrelationRegistrationOptions}.
 * @returns Estimated shift in voxels to apply to `moving` to align it to `fixed`, each component of shape
 *   `(*batch)`. For 2D inputs (`z = 1`) the z-shift is zero.
 * @throws If the shapes of the images, the mask or the search mask are invalid, `smoothMaskSigma` is not positive,
 *   or no shift with a finite correlation is found.
 */
export async function correlationRegistration(
  fixed: Tensor,
  moving: Tensor,
  options: CorrelationRegistrationOptions = {},
): Promise<SpatialDimension<Tensor>> {
  const { mask, smoothMaskSigma = 1.5, searchMask } = options
  const eps = 1e-8
  if (fixed.shape.join() !== moving.shape.join()) {
    throw new Error(`fixed and moving must have same shape, got [${fixed.shape}] and [${moving.shape}].`)
  }
  if (fixed.rank < 5) throw new Error(`Expected at least 5 dimensions (*batch, channels, z, y, x), got ${fixed.rank}.`)
  if (smoothMaskSigma <= 0) throw new Error(`smoothMaskSigma must be positive, got ${smoothMaskSigma}.`)
  if (mask && mask.shape.slice(-3).join() !== fixed.shape.slice(-3).join()) {
    throw new Error(`mask must have the same spatial shape as fixed and moving, got [${mask.shape.slice(-3)}] and [${fixed.shape.slice(-3)}].`)
  }
  if (searchMask && searchMask.dtype !== 'bool') throw new Error(`searchMask must be boolean, got ${searchMask.dtype}.`)
  if (searchMask && searchMask.rank < 5) {
    throw new Error(`Expected searchMask with at least 5 dimensions (*batch, 1, z, y, x), got ${searchMask.rank}.`)
  }
  if (searchMask && searchMask.shape.at(-4) !== 1) {
    throw new Error(`searchMask must have a singleton channel dimension, got ${searchMask.shape.at(-4)}.`)
  }

  const dim = fixed.shape.at(-3) === 1 ? 2 : 3
  const spatialDims = [-3, -2, -1].slice(-dim)
  const batchShape = fixed.shape.slice(0, -4)
  const cropShape = fixed.shape.slice(-3)
  const spatialShape = cropShape.slice(-dim)
  const normalizationDims = [1, 2, 3, 4]
  const batch = fixed.flatten(0, -5).shape[0]

  // values of the correlation at the peak and at its two neighbours along each dimension
  const [peakIndex, neighbourhood] = tidy(() => {
    const fixedFlat = fixed.flatten(0, -5)
    const movingFlat = moving.flatten(0, -5)
    let maskFlat = ones([batch, 1, ...cropShape])
    if (mask) {
      maskFlat = gaussianFilter(mask.flatten(0, -5).cast('float32').expand(maskFlat.shape), smoothMaskSigma, spatialDims)
      maskFlat = maskFlat.div(maskFlat.max(spatialDims, true).clamp(eps)).clamp(0, 1)
    }
    const maskPerChannel = maskFlat.expand(fixedFlat.shape)

    // joint centering removes the common DC component before the correlation
    const weightSum = maskPerChannel.sum(normalizationDims, true).mul(2).clamp(eps)
    const jointMean = fixedFlat.add(movingFlat).mul(maskPerChannel).sum(normalizationDims, true).div(weightSum)
    let fixedWeighted = fixedFlat.sub(jointMean).mul(maskPerChannel)
    let movingWeighted = movingFlat.sub(jointMean).mul(maskPerChannel)
    // a shared scaling keeps both images on the same numerical scale
    const jointScale = fixedWeighted.abs().max(normalizationDims, true).maximum(movingWeighted.abs().max(normalizationDims, true)).clamp(eps)
    fixedWeighted = fixedWeighted.div(jointScale)
    movingWeighted = movingWeighted.div(jointScale)

    // spectra of the images padded to twice their size, and correlations with zero shift in the centre
    const padding = fixedFlat.shape.map((size, d): [number, number] => [0, d >= 5 - dim ? size : 0])
    const spectrum = (x: Tensor): Tensor => x.cast('complex64').pad(padding).fft(spatialDims)
    const energy = (x: Tensor): Tensor => spectrum(x.abs().square().sum(1, true))
    const centered = (product: Tensor): Tensor => padOrCrop(product.ifft(spatialDims).real().fftshift(spatialDims), cropShape)
    const maskSpectrum = spectrum(maskFlat)
    let correlation = centered(spectrum(fixedWeighted).mul(spectrum(movingWeighted).conj()).sum(1, true))
    if (searchMask) correlation = where(padOrCrop(searchMask.flatten(0, -5), cropShape), correlation, -Infinity)
    // the normalization with the local energies gives the NCC instead of the raw cross-correlation
    const fixedEnergy = centered(energy(fixedWeighted).mul(maskSpectrum.conj()))
    const movingEnergy = centered(maskSpectrum.mul(energy(movingWeighted).conj()))
    correlation = correlation.div(fixedEnergy.clamp(0).mul(movingEnergy.clamp(0)).sqrt().clamp(eps))
    // suppress shifts with too little support
    const overlap = centered(maskSpectrum.mul(maskSpectrum.conj()))
    correlation = where(overlap.ge(overlap.max(spatialDims, true).mul(0.5)), correlation, -Infinity).reshape([batch, -1])

    const peak = correlation.argmax(-1, true)
    const strides = spatialShape.map((_, d) => spatialShape.slice(d + 1).reduce((a, b) => a * b, 1))
    const offsets = tensor(Int32Array.from([0, ...strides.flatMap((stride) => [-stride, stride])]))
    const neighbours = peak.add(offsets).clamp(0, correlation.shape[1] - 1)
    return [peak.squeeze(-1), correlation.takeAlongDim(neighbours, -1)]
  })
  const [index, values] = [await peakIndex.data(), await neighbourhood.data()]
  peakIndex.dispose()
  neighbourhood.dispose()

  // The vertex of the parabola through q(-1) = minus, q(0) = peak, q(1) = plus is at
  // 0.5 * (minus - plus) / (minus - 2 * peak + plus). Only finite triplets inside the image are refined.
  const shift = new Float32Array(batch * 3)
  for (let b = 0; b < batch; b++) {
    const peak = values[b * (2 * dim + 1)]
    if (!Number.isFinite(peak)) throw new Error('No finite correlation peak found.')
    spatialShape.forEach((size, axis) => {
      const stride = spatialShape.slice(axis + 1).reduce((x, y) => x * y, 1)
      const position = Math.floor(index[b] / stride) % size
      const [minus, plus] = values.subarray(b * (2 * dim + 1) + 1 + 2 * axis)
      const curvature = minus - 2 * peak + plus
      let delta = 0
      if (position > 0 && position < size - 1 && Number.isFinite(curvature) && Math.abs(curvature) > eps) {
        delta = Math.min(Math.max((0.5 * (minus - plus)) / curvature, -0.5), 0.5)
      }
      shift[b * 3 + 3 - dim + axis] = position - Math.floor(size / 2) + delta
    })
  }
  return SpatialDimension.fromArrayZYX(tensor(shift, { shape: [...batchShape, 3] }))
}
