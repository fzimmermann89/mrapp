import { Tensor, broadcastTensors, isComplex, where, zerosLike } from '../../tensor/index.ts'
import { Operator } from '../Operator.ts'
import { localMax, localSum, windowOf } from './localSum.ts'

export interface SSIMOptions {
  /** Nonnegative weight or mask, broadcastable to the target. Only windows fully inside its support count. */
  weight?: Tensor
  /** Value range of the target. By default the range of each target volume (inside the mask). */
  dataRange?: number | Tensor
  /** Constant of the luminance term. */
  k1?: number
  /** Constant of the contrast term. */
  k2?: number
  /** Size of the windows; one along dimensions of size one. */
  windowSize?: number
  /** `'full'` averages over everything, `'volume'` over each volume, `'none'` returns the map of the windows. */
  reduction?: 'full' | 'volume' | 'none'
}

const VOLUME = [-3, -2, -1]
const EPS = 2 ** -23

/**
 * Structural similarity of `target` and `prediction` of shape `(*other, z, y, x)`.
 *
 * For complex inputs it is the mean of the SSIM of the real and the imaginary parts. `'none'` returns
 * `(*other, z', y', x')` with one value per window and `'volume'` returns `(*other)`. The weight is not checked
 * for negative values.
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

/** Structural similarity of the input with `target`, optionally masked. See `ssim3d`. */
export class SSIM extends Operator<[Tensor]> {
  target: Tensor
  readonly options: SSIMOptions

  constructor(target: Tensor, options: SSIMOptions = {}) {
    super()
    this.target = target
    this.options = options
  }

  forward(x: Tensor): Tensor {
    return ssim3d(this.target, x, this.options)
  }
}
