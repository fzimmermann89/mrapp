import { IData } from '../../data/IData.ts'
import { L1NormViewAsReal } from '../../operators/functionals/L1NormViewAsReal.ts'
import { WaveletOp } from '../../operators/WaveletOp.ts'
import { waveletFilters } from '../../operators/wavelets.ts'
import type { WaveletType } from '../../operators/wavelets.ts'
import { Tensor, broadcastShapes, isComplex, isFloating, tensor, tidy } from '../../tensor/index.ts'
import { normalizeIndex } from '../../utils/reshape.ts'

/** Options of {@link waveletDenoising}. */
export interface WaveletDenoisingOptions {
  /** Orthogonal discrete wavelet supported by `WaveletOp`. Biorthogonal wavelets are not supported. Default `'db4'`. */
  waveletName?: WaveletType
  /**
   * Nonnegative number of levels. By default the maximum level without boundary effects. A level of zero
   * thresholds the image directly.
   */
  level?: number
}

/**
 * Soft threshold the wavelet coefficients of an image and reconstruct it.
 *
 * All coefficients are thresholded, including the low-frequency approximation band. Real and imaginary parts of
 * complex coefficients are shrunk separately with `L1NormViewAsReal`. This penalizes `|Re(c)| + |Im(c)|` instead of
 * the complex magnitude and is not phase invariant.
 *
 * This is the exact proximal mapping of the weighted L1 penalty of the wavelet coefficients only if the transform
 * is orthonormal, e.g. Haar with lengths divisible by `2^level`. `WaveletOp` pads with zeros and usually has
 * redundant boundary coefficients for longer filters; thresholding followed by reconstruction is then in general
 * not the proximal mapping of the analysis penalty.
 *
 * @param idata - Input image with float32 or complex64 dtype, as a tensor or an `IData`.
 * @param regularizationDim - One, two or three distinct dimensions along which to transform; negative values count
 *   from the end. Their lengths have to be positive and even, as required by `WaveletOp`.
 * @param regularizationWeight - Finite, nonnegative real threshold of the coefficients; not a noise standard
 *   deviation. A tensor has to broadcast to exactly the packed coefficient shape of `WaveletOp`; there is no
 *   separate scale axis. It is shared by real and imaginary parts. The values of a tensor are not checked, as that
 *   would need a read back.
 * @param options - See {@link WaveletDenoisingOptions}.
 * @returns Denoised image of the type and shape of `idata`. For an `IData` the header is kept.
 * @throws If the dtype, the dimensions, the level, the wavelet or the weight is invalid.
 */
export function waveletDenoising<Image extends Tensor | IData>(
  idata: Image,
  regularizationDim: readonly number[],
  regularizationWeight: number | Tensor,
  options: WaveletDenoisingOptions = {},
): Image {
  const { waveletName = 'db4', level } = options
  const image = idata instanceof Tensor ? idata : idata.data
  if (!isFloating(image.dtype)) throw new Error('Input must have float32 or complex64 dtype')
  const dims = regularizationDim.map((d) => normalizeIndex(image.rank, d))
  if (new Set(dims).size !== dims.length) throw new Error('Repeated values are not allowed in regularizationDim')
  if (dims.some((d) => image.shape[d] === 0)) throw new Error('Selected axes must have positive lengths')
  if (level !== undefined && (!Number.isInteger(level) || level < 0)) throw new Error('level must be a nonnegative integer or undefined')
  if (!waveletFilters(waveletName).orthogonal) throw new Error('waveletDenoising only supports orthogonal wavelets')
  const invalidNumber = typeof regularizationWeight === 'number' && !(Number.isFinite(regularizationWeight) && regularizationWeight >= 0)
  if (invalidNumber || (regularizationWeight instanceof Tensor && isComplex(regularizationWeight.dtype))) {
    throw new Error('regularizationWeight must be finite, real and nonnegative')
  }
  const result = tidy(() => {
    const threshold = tensor(regularizationWeight).cast('float32')
    const waveletOp = new WaveletOp({ domainShape: dims.map((d) => image.shape[d]), dims: [...regularizationDim], waveletName, level })
    const coefficients = waveletOp.forward(image)
    if (broadcastShapes(threshold.shape, coefficients.shape).join() !== coefficients.shape.join()) {
      throw new Error('regularizationWeight must broadcast to exactly the packed coefficient shape')
    }
    return waveletOp.adjoint(new L1NormViewAsReal().prox(coefficients, threshold))
  })
  return (idata instanceof Tensor ? result : new IData(result, idata.header)) as Image
}
