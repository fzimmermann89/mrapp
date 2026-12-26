/** Slice profiles and slice-selective RF pulse templates. */
import { Tensor, linspace, tensor, zerosLike } from '../tensor/index.ts'
import { interp } from './interpolate.ts'
import { GYROMAGNETIC_RATIO_PROTON } from './unitConversion.ts'

/** Base class for slice profiles. */
export abstract class SliceProfileBase {
  /** Relative intensity of the profile at the positions `x`, relative to the nominal center of the profile. */
  abstract forward(x: Tensor): Tensor

  /** Sample random positions of shape `size` with the profile as probability density. */
  randomSample(_size: readonly number[]): Tensor {
    throw new Error('Not implemented')
  }
}

/** Base class for slice-selective RF pulse templates. */
export abstract class SliceRFPulseBase {
  /** Discrete RF waveform in Tesla for a flip angle in rad, with `duration` and the sampling time `dt` in s. */
  abstract forward(flipAngle: Tensor | number, duration: number, dt: number): Tensor

  /** The discrete RF waveform and its phase in rad. */
  rfAndPhase(flipAngle: Tensor | number, duration: number, dt: number): [rf: Tensor, phase: Tensor] {
    const rf = this.forward(flipAngle, duration, dt)
    return [rf, zerosLike(rf)]
  }
}

function nSamples(duration: number, dt: number): number {
  if (duration <= 0 || dt <= 0) throw new Error('duration and dt must be positive.')
  // Python rounds half to even
  const ratio = duration / dt
  const samples = ratio % 1 === 0.5 ? 2 * Math.round(ratio / 2) : Math.round(ratio)
  if (samples < 1) throw new Error('duration / dt must produce at least one RF sample.')
  return samples
}

const scaleWaveformToFlipAngle = (waveform: Tensor, flipAngle: Tensor | number, dt: number): Tensor =>
  waveform.mul(tensor(flipAngle).div(waveform.sum().mul(2 * Math.PI * GYROMAGNETIC_RATIO_PROTON * dt)))

/** Gaussian RF pulse template. `fwhmFraction` is the FWHM of the Gaussian relative to the pulse duration. */
export class GaussianRFPulse extends SliceRFPulseBase {
  readonly fwhmFraction: Tensor | number

  constructor(fwhmFraction: Tensor | number = 0.35) {
    super()
    this.fwhmFraction = fwhmFraction
  }

  forward(flipAngle: Tensor | number, duration: number, dt: number): Tensor {
    const time = linspace(-0.5, 0.5, nSamples(duration, dt))
    const sigma = tensor(this.fwhmFraction).div(2 * Math.sqrt(2 * Math.log(2)))
    return scaleWaveformToFlipAngle(time.div(sigma).square().mul(-0.5).exp(), flipAngle, dt)
  }
}

/** Apodized sinc RF pulse template with a time-bandwidth product and a raised-cosine apodization in [0, 1]. */
export class SincRFPulse extends SliceRFPulseBase {
  readonly timeBandwidth: Tensor | number
  readonly apodization: Tensor | number

  constructor(timeBandwidth: Tensor | number = 4.0, apodization: Tensor | number = 0.5) {
    super()
    this.timeBandwidth = timeBandwidth
    this.apodization = apodization
  }

  forward(flipAngle: Tensor | number, duration: number, dt: number): Tensor {
    const time = linspace(-0.5, 0.5, nSamples(duration, dt))
    const apodization = tensor(this.apodization)
    const window = apodization.mul(time.mul(2 * Math.PI).cos()).add(1).sub(apodization)
    return scaleWaveformToFlipAngle(time.mul(this.timeBandwidth).sinc().mul(window), flipAngle, dt)
  }
}

/** Gaussian slice profile with the full width at half maximum `fwhm`. */
export class SliceGaussian extends SliceProfileBase {
  readonly fwhm: Tensor | number

  constructor(fwhm: Tensor | number) {
    super()
    this.fwhm = fwhm
  }

  forward(x: Tensor): Tensor {
    return x.square().neg().div(tensor(this.fwhm).square().mul(0.36)).exp()
  }
}

/**
 * Rectangular slice profile with smoothed flanks: a rectangular profile of width `fwhmRect` convolved with a
 * Gaussian of width `fwhmGauss`. A width of zero disables the rectangle or the smoothing.
 */
export class SliceSmoothedRectangular extends SliceProfileBase {
  readonly fwhmRect: number
  readonly fwhmGauss: number

  constructor(fwhmRect: number, fwhmGauss: number) {
    super()
    this.fwhmRect = fwhmRect
    this.fwhmGauss = fwhmGauss
  }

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

/** Slice profile that interpolates the measured intensities `values` at `positions` and is zero outside. */
export class SliceInterpolate extends SliceProfileBase {
  private readonly xs: Tensor
  private readonly weights: Tensor

  constructor(positions: readonly number[] | Float32Array, values: readonly number[] | Float32Array) {
    super()
    if (positions.length !== values.length) throw new Error('positions and values must have the same shape.')
    if (positions.length < 2) throw new Error('positions and values must contain at least two samples.')
    const sorter = Array.from(positions, (_, k) => k).sort((a, b) => positions[a] - positions[b])
    if (sorter.some((k, j) => j > 0 && !(positions[sorter[j - 1]] < positions[k]))) throw new Error('positions must not contain repeated entries.')
    this.xs = tensor(Float32Array.from(sorter, (k) => positions[k]))
    this.weights = tensor(Float32Array.from(sorter, (k) => values[k]))
  }

  forward(x: Tensor): Tensor {
    if (x.requiresGrad) throw new Error('Interpolated profile does not support gradients.')
    return interp(x, this.xs, this.weights, { left: 0, right: 0 })
  }
}
