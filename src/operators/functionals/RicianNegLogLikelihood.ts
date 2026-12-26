import { Tensor, isComplex, tensor, where, zerosLike } from '../../tensor/index.ts'
import { Operator } from '../Operator.ts'

/** Modified Bessel function of the first kind of order zero for `|x| < 10`, as its power series. */
function i0(x: Tensor): Tensor {
  const quarterSquare = x.square().div(4)
  let series = zerosLike(x)
  for (let k = 18; k > 0; k--) series = series.add(1).mul(quarterSquare.div(k * k))
  return series.add(1)
}

/**
 * The reduced likelihood per sample, evaluated without cancellation of the derivatives of the Bessel function: the
 * power series for `amplitude * target / noiseStd^2 < 10` and the asymptotic expansion above.
 */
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

/** Weight and reduction of `RicianNegLogLikelihood`. */
export interface RicianNegLogLikelihoodOptions {
  /** Weight of the samples, nonnegative. One by default. */
  weight?: number | Tensor
  /** Dimension or dimensions over which the likelihood is reduced. All dimensions by default. */
  dims?: number | number[]
  /** Calculate the mean over `dims` instead of the sum. `false` by default. */
  divideByN?: boolean
  /** Keep the reduced dimensions with size one. `false` by default. */
  keepdim?: boolean
}

/**
 * Rician negative log likelihood of the nonnegative amplitude `x` for the observed magnitudes `target`, without the
 * terms that do not depend on `x` and `noiseStd`.
 *
 * Per sample it is `(x^2 + y^2) / (2 s^2) - log I0(x y / s^2) + 2 log s` for the amplitude `x`, the observed magnitude
 * `y`, the noise standard deviation `s` and the modified Bessel function `I0`. The samples are multiplied by `weight`
 * and summed or averaged over `dims`.
 *
 * `target` and `weight` must be nonnegative and `noiseStd` positive. Numbers are checked; of tensors only the dtype is
 * checked. `x` is real and broadcasts with the parameters.
 */
export class RicianNegLogLikelihood extends Operator<[Tensor]> {
  /** Observed magnitudes, nonnegative. */
  target: Tensor
  /** Weight of the samples. */
  weight: Tensor
  /** Standard deviation of the noise of the real and the imaginary channel, in the units of `target`. */
  noiseStd: Tensor
  /** Dimensions over which the likelihood is reduced; `undefined` means all. */
  readonly dims?: number[]
  /** Whether the mean is calculated instead of the sum. */
  readonly divideByN: boolean
  /** Whether the reduced dimensions are kept with size one. */
  readonly keepdim: boolean

  /**
   * @param target - Observed magnitudes, real and nonnegative.
   * @param noiseStd - Standard deviation of the noise, real and strictly positive.
   * @param options - Weight and reduction.
   * @throws If a parameter given as a number is not finite or has the wrong sign, or if one given as a tensor is
   *   complex.
   */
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

  /**
   * Evaluate the negative log likelihood.
   *
   * @param x - Amplitudes of the signal without noise, a `float32` tensor that broadcasts with `target`, `noiseStd` and
   *   `weight`. The sign of `x` does not matter.
   * @returns The weighted sum, or with `divideByN` the mean, of the likelihood over `dims`.
   * @throws If `x` is not `float32`.
   */
  forward(x: Tensor): Tensor {
    if (x.dtype !== 'float32') throw new Error('RicianNegLogLikelihood supports float32 amplitudes')
    const value = this.weight.mul(ricianNll(x, this.target, this.noiseStd))
    if (this.divideByN) return value.mean(this.dims, this.keepdim)
    return value.sum(this.dims, this.keepdim)
  }
}
