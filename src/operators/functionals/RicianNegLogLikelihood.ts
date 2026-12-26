import { Tensor, isComplex, tensor, where, zerosLike } from '../../tensor/index.ts'
import { Operator } from '../Operator.ts'

/** Modified Bessel function of the first kind of order zero for `|x| < 10`, as its power series. */
function i0(x: Tensor): Tensor {
  const quarterSquare = x.square().div(4)
  let series = zerosLike(x)
  for (let k = 18; k > 0; k--) series = series.add(1).mul(quarterSquare.div(k * k))
  return series.add(1)
}

/** The reduced likelihood, evaluated without cancellation of the derivatives of the Bessel function. */
function ricianNll(amplitude: Tensor, target: Tensor, noiseStd: Tensor): Tensor {
  const z = amplitude.div(noiseStd).mul(target.div(noiseStd))
  const large = z.abs().ge(10)
  const u = where(large, 0, amplitude).div(noiseStd)
  const v = where(large, 0, target).div(noiseStd)
  const smallValue = u.square().add(v.square()).div(2).sub(i0(u.mul(v)).log())

  // DLMF 10.40.1: i0(z) exp(-z) ~ P(1/z) / sqrt(2 pi z); the inactive inputs are replaced by safe values.
  const a = where(large, amplitude.abs(), noiseStd)
  const y = where(large, target, noiseStd)
  const inverseZ = noiseStd.div(a).mul(noiseStd.div(y))
  let correction = zerosLike(inverseZ)
  for (let k = 8; k > 0; k--) correction = correction.add(1).mul(inverseZ.mul((2 * k - 1) ** 2 / (8 * k)))
  const logZ = a.log().add(y.log()).sub(noiseStd.log().mul(2))
  const residual = where(large, amplitude.abs().sub(target), 0).div(noiseStd)
  const largeValue = residual.square().div(2).add(logZ.add(Math.log(2 * Math.PI)).div(2)).sub(correction.log1p())
  return where(large, largeValue, smallValue).add(noiseStd.log().mul(2))
}

export interface RicianNegLogLikelihoodOptions {
  /** Weight of the samples, nonnegative. One by default. */
  weight?: number | Tensor
  /** Dimensions over which the likelihood is reduced. */
  dims?: number | number[]
  /** Calculate the mean over `dims` instead of the sum. */
  divideByN?: boolean
  /** Keep the reduced dimensions with size one. */
  keepdim?: boolean
}

/**
 * Rician negative log likelihood of the nonnegative amplitude `x` for the observed magnitudes `target`, without
 * the terms that do not depend on `x` and `noiseStd`.
 *
 * `target` and `weight` must be nonnegative and `noiseStd` positive. Numbers are checked; of tensors only the
 * dtype is checked. `x` is real and broadcasts with the parameters.
 */
export class RicianNegLogLikelihood extends Operator<[Tensor]> {
  target: Tensor
  weight: Tensor
  noiseStd: Tensor
  readonly dims?: number[]
  readonly divideByN: boolean
  readonly keepdim: boolean

  constructor(target: number | Tensor, noiseStd: number | Tensor, options: RicianNegLogLikelihoodOptions = {}) {
    super()
    const { weight = 1 } = options
    for (const [name, value] of Object.entries({ target, weight, noiseStd })) {
      const positive = name === 'noiseStd'
      const valid = value instanceof Tensor ? !isComplex(value.dtype) : Number.isFinite(value) && (positive ? value > 0 : value >= 0)
      if (!valid) throw new Error(`${name} must be finite, real and ${positive ? 'strictly positive' : 'nonnegative'}`)
    }
    this.target = tensor(target)
    this.weight = tensor(weight)
    this.noiseStd = tensor(noiseStd)
    this.dims = options.dims === undefined ? undefined : [options.dims].flat()
    this.divideByN = options.divideByN ?? false
    this.keepdim = options.keepdim ?? false
  }

  forward(x: Tensor): Tensor {
    if (x.dtype !== 'float32') throw new Error('RicianNegLogLikelihood supports float32 amplitudes')
    const value = this.weight.mul(ricianNll(x, this.target, this.noiseStd))
    if (this.divideByN) return value.mean(this.dims, this.keepdim)
    return value.sum(this.dims, this.keepdim)
  }
}
