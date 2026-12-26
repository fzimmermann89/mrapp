import { Tensor, broadcastTensors, isComplex, zerosLike } from '../../tensor/index.ts'
import { Operator } from '../Operator.ts'
import { localSum, windowOf } from './localSum.ts'

type Reduction = 'full' | 'volume' | 'none'

export interface NCCOptions {
  /** Nonnegative weight or mask, broadcastable to the target. */
  weight?: Tensor
  /** Size of the local windows. Without it the correlation is global over `(z, y, x)`. */
  windowSize?: number
  /** `'full'` averages over everything, `'volume'` over each volume, `'none'` returns the map of the windows. */
  reduction?: Reduction
  /** Lower bound of the denominators. */
  eps?: number
}

const VOLUME = [-3, -2, -1]

/** Weighted average over the windows of each volume and, for `'full'`, the mean over the volumes. */
function reduceMap(nccMap: Tensor, windowWeight: Tensor, reduction: Reduction, eps: number): Tensor {
  const normalized = windowWeight.div(windowWeight.sum(VOLUME, true).clamp(eps))
  const volume = nccMap.mul(normalized).sum(VOLUME)
  if (reduction === 'full') return volume.mean()
  return volume
}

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
 * Global or local normalized cross-correlation of `target` and `prediction` of shape `(*other, z, y, x)`.
 *
 * For complex inputs it is the mean of the correlations of the real and the imaginary parts. `'none'` returns
 * shape `(*other)` without windows and `(*other, z', y', x')` with windows, `'volume'` returns `(*other)`.
 * Windows that are not fully inside the support of `weight` do not count. The weight is not checked for negative
 * values.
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

/** Normalized cross-correlation of the input with `target`, global or in local windows, optionally masked. */
export class NCC extends Operator<[Tensor]> {
  target: Tensor
  readonly options: NCCOptions

  constructor(target: Tensor, options: NCCOptions = {}) {
    super()
    this.target = target
    this.options = options
  }

  forward(x: Tensor): Tensor {
    return ncc3d(this.target, x, this.options)
  }
}
