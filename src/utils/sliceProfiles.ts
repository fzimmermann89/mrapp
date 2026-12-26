/** Slice profiles and slice-selective RF pulse templates. */
import { Tensor, linspace, tensor, zerosLike } from '../tensor/index.ts'
import { interp } from './interpolate.ts'
import { GYROMAGNETIC_RATIO_PROTON } from './unitConversion.ts'

/** Base class for slice profiles. */
export abstract class SliceProfileBase {
  /**
   * Evaluate the slice profile at positions.
   *
   * @param x - Positions relative to the nominal center of the profile, in the unit of the widths of the profile.
   * @returns Relative intensity of the profile at the positions, of the shape of `x`.
   */
  abstract forward(x: Tensor): Tensor

  /**
   * Sample random positions with the profile as probability density function.
   *
   * @param _size - Shape of the positions to sample.
   * @returns Sampled positions.
   * @throws Always, unless a profile overrides it: none of the profiles here does.
   */
  randomSample(_size: readonly number[]): Tensor {
    throw new Error('Not implemented')
  }
}

/** Base class for slice-selective RF pulse templates. */
export abstract class SliceRFPulseBase {
  /**
   * Create a discrete RF waveform in Tesla.
   *
   * The waveform has `round(duration / dt)` samples and is scaled such that its time integral gives the flip angle on
   * resonance, `flipAngle = 2 pi gamma sum(rf) dt` with the gyromagnetic ratio `gamma` of the proton.
   *
   * @param flipAngle - Flip angle in rad.
   * @param duration - Duration of the pulse in s.
   * @param dt - Sampling time in s.
   * @returns Real waveform of shape `(samples)`.
   */
  abstract forward(flipAngle: Tensor | number, duration: number, dt: number): Tensor

  /**
   * Create a discrete RF waveform in Tesla and its phase in rad. The phase of the templates is zero.
   *
   * @param flipAngle - Flip angle in rad.
   * @param duration - Duration of the pulse in s.
   * @param dt - Sampling time in s.
   */
  rfAndPhase(flipAngle: Tensor | number, duration: number, dt: number): [rf: Tensor, phase: Tensor] {
    const rf = this.forward(flipAngle, duration, dt)
    return [rf, zerosLike(rf)]
  }
}

/** Number of samples of a pulse, `duration / dt` rounded half to even as Python rounds. */
function nSamples(duration: number, dt: number): number {
  if (duration <= 0 || dt <= 0) throw new Error('duration and dt must be positive.')
  // Python rounds half to even
  const ratio = duration / dt
  const samples = ratio % 1 === 0.5 ? 2 * Math.round(ratio / 2) : Math.round(ratio)
  if (samples < 1) throw new Error('duration / dt must produce at least one RF sample.')
  return samples
}

/** Scale a waveform such that `2 pi gamma sum(waveform) dt` is the flip angle in rad. */
const scaleWaveformToFlipAngle = (waveform: Tensor, flipAngle: Tensor | number, dt: number): Tensor =>
  waveform.mul(tensor(flipAngle).div(waveform.sum().mul(2 * Math.PI * GYROMAGNETIC_RATIO_PROTON * dt)))

/**
 * Gaussian RF pulse template: samples of `exp(-t^2 / (2 sigma^2))` for `t` from -0.5 to 0.5 of the duration, with
 * `sigma = fwhmFraction / (2 sqrt(2 log 2))`.
 */
export class GaussianRFPulse extends SliceRFPulseBase {
  /** RF Gaussian FWHM relative to the pulse duration. */
  readonly fwhmFraction: Tensor | number

  /**
   * @param fwhmFraction - RF Gaussian FWHM relative to the pulse duration.
   */
  constructor(fwhmFraction: Tensor | number = 0.35) {
    super()
    this.fwhmFraction = fwhmFraction
  }

  /** Create a Gaussian RF waveform in Tesla, see `SliceRFPulseBase.forward`. */
  forward(flipAngle: Tensor | number, duration: number, dt: number): Tensor {
    const time = linspace(-0.5, 0.5, nSamples(duration, dt))
    const sigma = tensor(this.fwhmFraction).div(2 * Math.sqrt(2 * Math.log(2)))
    return scaleWaveformToFlipAngle(time.div(sigma).square().mul(-0.5).exp(), flipAngle, dt)
  }
}

/**
 * Apodized sinc RF pulse template: samples of `sinc(timeBandwidth t) (1 - apodization + apodization cos(2 pi t))` for
 * `t` from -0.5 to 0.5 of the duration.
 */
export class SincRFPulse extends SliceRFPulseBase {
  /** Time-bandwidth product of the sinc pulse. */
  readonly timeBandwidth: Tensor | number
  /** Raised-cosine apodization in `[0, 1]`: 0 is no window, 0.5 a Hann window. */
  readonly apodization: Tensor | number

  /**
   * @param timeBandwidth - Time-bandwidth product of the sinc pulse.
   * @param apodization - Raised-cosine apodization in `[0, 1]`.
   */
  constructor(timeBandwidth: Tensor | number = 4.0, apodization: Tensor | number = 0.5) {
    super()
    this.timeBandwidth = timeBandwidth
    this.apodization = apodization
  }

  /** Create an apodized sinc RF waveform in Tesla, see `SliceRFPulseBase.forward`. */
  forward(flipAngle: Tensor | number, duration: number, dt: number): Tensor {
    const time = linspace(-0.5, 0.5, nSamples(duration, dt))
    const apodization = tensor(this.apodization)
    const window = apodization.mul(time.mul(2 * Math.PI).cos()).add(1).sub(apodization)
    return scaleWaveformToFlipAngle(time.mul(this.timeBandwidth).sinc().mul(window), flipAngle, dt)
  }
}

/** Gaussian slice profile `exp(-x^2 / (0.36 fwhm^2))`, where `0.36` approximates `1 / (4 log 2)`. */
export class SliceGaussian extends SliceProfileBase {
  /** Full width at half maximum of the Gaussian. */
  readonly fwhm: Tensor | number

  /**
   * @param fwhm - Full width at half maximum of the Gaussian.
   */
  constructor(fwhm: Tensor | number) {
    super()
    this.fwhm = fwhm
  }

  /** Evaluate the Gaussian slice profile at the positions `x`. */
  forward(x: Tensor): Tensor {
    return x.square().neg().div(tensor(this.fwhm).square().mul(0.36)).exp()
  }
}

/**
 * Rectangular slice profile with smoothed flanks.
 *
 * Implemented as a convolution of a rectangular profile of width `fwhmRect` with a Gaussian of width `fwhmGauss`,
 * normalised to one at the center. A width of zero disables the rectangle or the smoothing.
 */
export class SliceSmoothedRectangular extends SliceProfileBase {
  /** Full width at half maximum of the rectangular profile. */
  readonly fwhmRect: number
  /** Full width at half maximum of the Gaussian profile. */
  readonly fwhmGauss: number

  /**
   * @param fwhmRect - Full width at half maximum of the rectangular profile. Zero gives a Gaussian profile.
   * @param fwhmGauss - Full width at half maximum of the Gaussian profile. Zero disables the smoothing.
   */
  constructor(fwhmRect: number, fwhmGauss: number) {
    super()
    this.fwhmRect = fwhmRect
    this.fwhmGauss = fwhmGauss
  }

  /** Evaluate the smoothed rectangular slice profile at the positions `x`. Throws if both widths are zero. */
  forward(x: Tensor): Tensor {
    const scaled = x.mul(2 / this.fwhmRect)
    if (this.fwhmGauss > 0 && this.fwhmRect > 0) {
      const n = (Math.sqrt(Math.log(2)) * this.fwhmRect) / this.fwhmGauss
      const flanks = scaled.neg().add(1).mul(n).erf().add(scaled.add(1).mul(n).erf())
      return flanks.div(tensor([n]).erf().mul(2))
    }
    if (this.fwhmRect > 0) return scaled.abs().le(1).cast('float32')
    if (this.fwhmGauss > 0) return x.div(this.fwhmGauss).square().mul(-4 * Math.log(2)).exp()
    throw new Error('At least one of the widths has to be greater zero.')
  }
}

/**
 * Slice profile based on linear interpolation of a measured profile. It is zero outside of the measured positions and
 * does not support gradients with respect to the position.
 */
export class SliceInterpolate extends SliceProfileBase {
  /** Positions of the measured profile in increasing order. */
  private readonly xs: Tensor
  /** Intensity at each of `xs`. */
  private readonly weights: Tensor

  /**
   * @param positions - Positions of the measured profile, in any order.
   * @param values - Intensities of the measured profile.
   * @throws If there are fewer than two samples, a different number of positions and values, or repeated positions.
   */
  constructor(positions: readonly number[] | Float32Array, values: readonly number[] | Float32Array) {
    super()
    if (positions.length !== values.length) throw new Error('positions and values must have the same shape.')
    if (positions.length < 2) throw new Error('positions and values must contain at least two samples.')
    const sorter = Array.from(positions, (_, k) => k).sort((a, b) => positions[a] - positions[b])
    if (sorter.some((k, j) => j > 0 && !(positions[sorter[j - 1]] < positions[k]))) throw new Error('positions must not contain repeated entries.')
    this.xs = tensor(Float32Array.from(sorter, (k) => positions[k]))
    this.weights = tensor(Float32Array.from(sorter, (k) => values[k]))
  }

  /** Evaluate the interpolated slice profile at the positions `x`. Throws if `x` requires gradients. */
  forward(x: Tensor): Tensor {
    if (x.requiresGrad) throw new Error('Interpolated profile does not support gradients.')
    return interp(x, this.xs, this.weights, { left: 0, right: 0 })
  }
}
