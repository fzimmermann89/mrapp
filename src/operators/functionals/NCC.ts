import { Tensor, broadcastTensors, isComplex, zerosLike } from '../../tensor/index.ts'
import { Operator } from '../Operator.ts'
import { localSum, windowOf } from './localSum.ts'

/** How the correlation is reduced: `'full'`, `'volume'` or `'none'`. */
type Reduction = 'full' | 'volume' | 'none'

/** Options of `ncc3d` and `NCC`. */
export interface NCCOptions {
  /**
   * Nonnegative weight or mask, broadcastable to the target. With windows, only windows that are fully inside its
   * support count.
   */
  weight?: Tensor
  /**
   * Size of the rectangular sliding windows of a local correlation. Along dimensions of size one the window has size
   * one. Without it the correlation is global over `(z, y, x)`.
   */
  windowSize?: number
  /**
   * `'full'` (default) returns the scalar mean over the volumes, `'volume'` one value per volume, and `'none'` the map
   * of the windows of a local correlation or, for a global one, the same as `'volume'`.
   */
  reduction?: Reduction
  /** Small positive constant that bounds the denominators from below, `1e-12` by default. */
  eps?: number
}

/** The dimensions (z, y, x) of a volume. */
const VOLUME = [-3, -2, -1]

/** Weighted average over the windows of each volume and, for `'full'`, the mean over the volumes. */
function reduceMap(nccMap: Tensor, windowWeight: Tensor, reduction: Reduction, eps: number): Tensor {
  const normalized = windowWeight.div(windowWeight.sum(VOLUME, true).clamp(eps))
  const volume = nccMap.mul(normalized).sum(VOLUME)
  if (reduction === 'full') return volume.mean()
  return volume
}

/** Global normalized cross-correlation of real volumes, without windows. */
function globalNcc3d(target: Tensor, prediction: Tensor, weight: Tensor | undefined, reduction: Reduction, eps: number): Tensor {
  const window = weight?.cast('float32') ?? zerosLike(target).add(1)
  const sum = window.sum(VOLUME, true).clamp(eps)
  const average = (x: Tensor): Tensor => window.mul(x).sum(VOLUME, true).div(sum)
  const targetCentered = target.sub(average(target))
  const predictionCentered = prediction.sub(average(prediction))
  const covariance = average(targetCentered.mul(predictionCentered))
  const variances = average(targetCentered.square()).mul(average(predictionCentered.square()))
  const nccMap = covariance.div(variances.clamp(eps ** 2).sqrt())
  if (reduction === 'none') return nccMap.squeeze(VOLUME)
  return reduceMap(nccMap, window.mean(VOLUME, true), reduction, eps)
}

/** Local normalized cross-correlation of real volumes in sliding windows. */
function windowedNcc3d(
  target: Tensor,
  prediction: Tensor,
  weight: Tensor | undefined,
  windowSize: number,
  reduction: Reduction,
  eps: number,
): Tensor {
  const window = windowOf(target.shape, windowSize)
  const windowVolume = window.reduce((a, b) => a * b)
  const weights = weight?.cast('float32') ?? zerosLike(target).add(1)
  let valid: Tensor | number = 1
  if (weight) valid = localSum(weights.gt(0).cast('float32'), window).eq(windowVolume).cast('float32')
  const sum = (x: Tensor): Tensor => localSum(weights.mul(x), window).mul(valid)
  const weightLocal = localSum(weights, window).mul(valid)
  const weightSum = weightLocal.clamp(eps)
  const meanTarget = sum(target).div(weightSum)
  const meanPrediction = sum(prediction).div(weightSum)
  const covariance = sum(target.mul(prediction)).div(weightSum).sub(meanTarget.mul(meanPrediction))
  const varianceTarget = sum(target.square()).div(weightSum).sub(meanTarget.square())
  const variancePrediction = sum(prediction.square()).div(weightSum).sub(meanPrediction.square())
  const nccMap = covariance.div(varianceTarget.mul(variancePrediction).clamp(eps ** 2).sqrt())
  if (reduction === 'none') return nccMap
  return reduceMap(nccMap, weightLocal.div(windowVolume), reduction, eps)
}

/**
 * Compute the global or local normalized cross-correlation (NCC) of two tensors of shape `(*other, z, y, x)`.
 *
 * The correlation is the covariance of target and prediction divided by the product of their standard deviations, over
 * the volume or within each window. For complex inputs it is the mean of the correlations of the real and the imaginary
 * parts. The weight is not checked for negative values.
 *
 * @param target - Ground truth tensor of shape `(*other, z, y, x)`, or broadcastable with `prediction`.
 * @param prediction - Predicted tensor.
 * @param options - Weight, window size, reduction and `eps`.
 * @returns A scalar for `'full'` and `(*other)` for `'volume'`. `'none'` returns `(*other)` without windows and the map
 *   `(*other, z', y', x')` of the windows with them.
 * @throws If the inputs have fewer than three dimensions, if `windowSize` or `eps` is not positive, or if `reduction`
 *   is unknown.
 */
export function ncc3d(target: Tensor, prediction: Tensor, options: NCCOptions = {}): Tensor {
  const { weight, windowSize, reduction = 'full', eps = 1e-12 } = options
  if (isComplex(target.dtype) || isComplex(prediction.dtype)) {
    const imag = (x: Tensor): Tensor => (isComplex(x.dtype) ? x.imag() : zerosLike(x))
    return ncc3d(target.real(), prediction.real(), options).add(ncc3d(imag(target), imag(prediction), options)).div(2)
  }
  if (target.rank < 3) throw new Error('Input must be at least 3D (z, y, x)')
  if (windowSize !== undefined && windowSize <= 0) throw new Error('windowSize must be positive or undefined')
  if (!(eps > 0)) throw new Error('eps must be positive')
  if (!['full', 'volume', 'none'].includes(reduction)) throw new Error("reduction must be one of {'full', 'volume', 'none'}")
  const [t, p, w] = broadcastTensors(...[target, prediction, weight].filter((x) => x !== undefined)) as [Tensor, Tensor, Tensor?]
  if (windowSize !== undefined) return windowedNcc3d(t, p, w, windowSize, reduction, eps)
  return globalNcc3d(t, p, w, reduction, eps)
}

/**
 * (Masked) global or local normalized cross-correlation of the input with a target. See `ncc3d`.
 *
 * The value is 1 for inputs that are a positive affine function of the target. To use it as a loss, negate it.
 */
export class NCC extends Operator<[Tensor]> {
  /** Target volume with shape `(*other, z, y, x)`. */
  target: Tensor
  /** Weight, window size, reduction and `eps`. */
  readonly options: NCCOptions

  /**
   * @param target - Target volume with at least three dimensions, `(*other, z, y, x)`.
   * @param options - Weight, window size, reduction and `eps`.
   */
  constructor(target: Tensor, options: NCCOptions = {}) {
    super()
    this.target = target
    this.options = options
  }

  /**
   * Calculate the normalized cross-correlation between the input and the target.
   *
   * @param x - Prediction, broadcastable with the target.
   * @returns The correlation, in the shape given by the reduction: a scalar for `'full'`.
   */
  forward(x: Tensor): Tensor {
    return ncc3d(this.target, x, this.options)
  }
}
