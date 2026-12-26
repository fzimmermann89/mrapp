import { Tensor, broadcastTensors, isComplex, where, zerosLike } from '../../tensor/index.ts'
import { Operator } from '../Operator.ts'
import { localMax, localSum, windowOf } from './localSum.ts'

/** Options of `ssim3d` and `SSIM`. */
export interface SSIMOptions {
  /**
   * Nonnegative weight or mask, broadcastable to the target. Only windows in which all values are greater than zero
   * count, and each window is weighted by the mean of the weight in it. Without it all windows are used with equal
   * weight.
   */
  weight?: Tensor
  /**
   * Value range of the data. By default the maximum minus the minimum of each target volume (inside the mask). For
   * stability it is advised to give it.
   */
  dataRange?: number | Tensor
  /** Constant of the luminance term. Commonly 0.01 and rarely changed. */
  k1?: number
  /** Constant of the contrast term. Commonly 0.03 and rarely changed. */
  k2?: number
  /**
   * Size of the rectangular sliding windows, usually 7 (default) or 11. One along dimensions of the target of size one.
   */
  windowSize?: number
  /**
   * `'full'` (default) returns the weighted mean over all windows as a scalar, `'volume'` one value per volume, and
   * `'none'` the map of the windows without padding.
   */
  reduction?: 'full' | 'volume' | 'none'
}

/** The dimensions (z, y, x) of a volume. */
const VOLUME = [-3, -2, -1]
/** Lower bound of the data range, the spacing of `float32` at one. */
const EPS = 2 ** -23

/**
 * Compute the structural similarity (SSIM) of two volumes of shape `(*other, z, y, x)`.
 *
 * For complex inputs it is the mean of the SSIM of the real and the imaginary parts. The weight is not checked for
 * negative values. See `SSIM` for details.
 *
 * @param target - Ground truth tensor of shape `(*other, z, y, x)`, or broadcastable with `prediction`.
 * @param prediction - Predicted tensor.
 * @param options - Weight, data range, constants, window size and reduction.
 * @returns A scalar for `'full'`, `(*other)` for `'volume'`, and for `'none'` the map
 *   `(*other, z - w_z + 1, y - w_y + 1, x - w_x + 1)` with one value per window of size `(w_z, w_y, w_x)`.
 * @throws If the inputs have fewer than three dimensions or a window does not fit into the volume.
 */
export function ssim3d(target: Tensor, prediction: Tensor, options: SSIMOptions = {}): Tensor {
  const { dataRange, k1 = 0.01, k2 = 0.03, windowSize = 7, reduction = 'full' } = options
  if (isComplex(target.dtype) || isComplex(prediction.dtype)) {
    const imag = (x: Tensor): Tensor => (isComplex(x.dtype) ? x.imag() : zerosLike(x))
    return ssim3d(target.real(), prediction.real(), options).add(ssim3d(imag(target), imag(prediction), options)).div(2)
  }
  if (target.rank < 3) throw new Error('Input must be at least 3D (z, y, x)')
  const [t, p, mask] = broadcastTensors(...[target, prediction, options.weight].filter((x) => x !== undefined)) as [Tensor, Tensor, Tensor?]
  const window = windowOf(t.shape, windowSize)
  const windowVolume = window.reduce((a, b) => a * b)
  const localMean = (x: Tensor): Tensor => localSum(x, window).div(windowVolume)

  let weight: Tensor | undefined
  if (mask) {
    const valid = localSum(mask.gt(0).cast('float32'), window).eq(windowVolume)
    weight = localMean(mask.cast('float32')).mul(valid.cast('float32'))
    weight = weight.div(weight.sum(VOLUME, true).clamp(1e-12))
  }

  let range: number | Tensor
  if (dataRange !== undefined) range = dataRange
  else if (weight) {
    const inside = weight.gt(0)
    const largest = where(inside, localMax(t, window), -Infinity).max(VOLUME, true)
    const smallest = where(inside, localMax(t.neg(), window).neg(), Infinity).min(VOLUME, true)
    range = largest.sub(smallest)
  } else range = t.max(VOLUME, true).sub(t.min(VOLUME, true))
  if (range instanceof Tensor) range = range.clamp(EPS)
  else range = Math.max(range, EPS)

  // the variances do not depend on an offset, removing it reduces their numerical error
  const inMask = mask?.gt(0)
  const offsetOf = (x: Tensor): Tensor => (inMask ? where(inMask, x, 0).sum(VOLUME, true).div(inMask.cast('float32').sum(VOLUME, true).clamp(1)) : x.mean(VOLUME, true))
  const [offsetTarget, offsetPrediction] = [offsetOf(t), offsetOf(p)]
  const [centredTarget, centredPrediction] = [t.sub(offsetTarget), p.sub(offsetPrediction)]
  let meanTarget = localMean(centredTarget)
  let meanPrediction = localMean(centredPrediction)
  const normalization = windowVolume / Math.max(windowVolume - 1, 1)
  const covariance = (a: Tensor, b: Tensor, meanA: Tensor, meanB: Tensor): Tensor => localMean(a.mul(b)).sub(meanA.mul(meanB)).mul(normalization)
  const varianceTarget = covariance(centredTarget, centredTarget, meanTarget, meanTarget)
  const variancePrediction = covariance(centredPrediction, centredPrediction, meanPrediction, meanPrediction)
  const covarianceBoth = covariance(centredTarget, centredPrediction, meanTarget, meanPrediction)
  meanTarget = meanTarget.add(offsetTarget)
  meanPrediction = meanPrediction.add(offsetPrediction)

  const c1 = range instanceof Tensor ? range.mul(k1).square() : (k1 * range) ** 2
  const c2 = range instanceof Tensor ? range.mul(k2).square() : (k2 * range) ** 2
  // written such that both terms are exactly one for identical images
  const luminance = meanTarget.sub(meanPrediction).square().div(meanTarget.square().add(meanPrediction.square()).add(c1)).rsub(1)
  const variances = varianceTarget.add(variancePrediction)
  const contrastStructure = covarianceBoth.mul(2).sub(variances).div(variances.add(c2)).add(1)
  let ssimMap = luminance.mul(contrastStructure)
  if (!weight) {
    if (reduction === 'full') return ssimMap.mean()
    if (reduction === 'volume') return ssimMap.mean(VOLUME)
    return ssimMap
  }
  ssimMap = where(weight.gt(0), ssimMap, 0)
  if (reduction === 'full') return ssimMap.mul(weight).sum(VOLUME).mean()
  if (reduction === 'volume') return ssimMap.mul(weight).sum(VOLUME)
  return ssimMap
}

/**
 * (Masked) structural similarity of the input with a target.
 *
 * The Structural Similarity Index Measure [SSIM] measures the similarity of two images. It considers differences in
 * luminance, contrast and structure. Values range from -1 to 1, where 1 means perfect structural similarity; two random
 * images have an SSIM of 0.
 *
 * The SSIM is calculated with a rectangular sliding window over volumes, i.e. 3D patches of the last three dimensions.
 * For 2D data add a singleton dimension. With a mask as weight only windows fully inside the mask count, which can be
 * used to ignore the background. For complex inputs the SSIM of the real and the imaginary parts are averaged. For
 * stability it is advised to give the data range; otherwise it is estimated per volume from the target.
 *
 * References:
 * - [SSIM] Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). Image quality assessment: from error
 *   visibility to structural similarity. IEEE TMI, 13(4), 600-612. https://doi.org/10.1109/TIP.2003.819861
 */
export class SSIM extends Operator<[Tensor]> {
  /** Target volume with shape `(*other, z, y, x)`. */
  target: Tensor
  /** Weight, data range, constants, window size and reduction. */
  readonly options: SSIMOptions

  /**
   * @param target - Target volume with at least three dimensions, `(*other, z, y, x)`.
   * @param options - Weight, data range, constants, window size and reduction.
   */
  constructor(target: Tensor, options: SSIMOptions = {}) {
    super()
    this.target = target
    this.options = options
  }

  /**
   * Calculate the structural similarity between the input and the target.
   *
   * @param x - Prediction, broadcastable with the target.
   * @returns The SSIM, in the shape given by the reduction: a scalar for `'full'`.
   */
  forward(x: Tensor): Tensor {
    return ssim3d(this.target, x, this.options)
  }
}
