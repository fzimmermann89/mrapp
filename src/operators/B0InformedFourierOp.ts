import { Tensor, einsum, eye, lstsq, ones, polar, step, tensor } from '../tensor/index.ts'
import { LinearOperator } from './LinearOperator.ts'

/**
 * Base class of the B0-informed Fourier operators.
 *
 * Accounts for off-resonance by a separable approximation of the phase accumulated during the readout:
 * `sum_l temporalBasis[l] * F(spatialBasis[l] * x)`. Base of the Multi-Frequency Interpolation, the Time-Segmented
 * Reconstruction and the Conjugate Phase Fourier operators, which differ in the bases.
 */
export abstract class B0InformedFourierOp extends LinearOperator {
  /** The underlying Fourier operator without off-resonance. */
  readonly fourierOp: LinearOperator
  /** Spatial basis `(l, ..., z, y, x)`. */
  readonly spatialBasis: Tensor
  /** Temporal basis `(l, samples)` along the readout k0. */
  readonly temporalBasis: Tensor

  /**
   * @param fourierOp - The underlying Fourier operator.
   * @param spatialBasis - Spatial basis with shape `(l, ..., z, y, x)`.
   * @param temporalBasis - Temporal basis with shape `(l, samples)` along the readout k0.
   */
  constructor(fourierOp: LinearOperator, spatialBasis: Tensor, temporalBasis: Tensor) {
    super()
    this.fourierOp = fourierOp
    this.spatialBasis = spatialBasis
    this.temporalBasis = temporalBasis
  }

  /**
   * Apply the B0-informed Fourier transform, from images to k-space with off-resonance.
   *
   * @param x - Images with shape `(..., coils, z, y, x)`.
   * @returns k-space data with shape `(..., coils, k2, k1, k0)`.
   */
  forward(x: Tensor): Tensor {
    const imgWeighted = einsum('... z y x, l ... z y x -> l ... z y x', x, this.spatialBasis)
    const kWeighted = this.fourierOp.forward(imgWeighted)
    return einsum('l ... z y x, l x -> ... z y x', kWeighted, this.temporalBasis)
  }

  /**
   * Apply the adjoint of the B0-informed Fourier operator, from k-space to images.
   *
   * @param y - k-space data with shape `(..., coils, k2, k1, k0)`.
   * @returns Images with shape `(..., coils, z, y, x)`.
   */
  adjoint(y: Tensor): Tensor {
    const kWeighted = einsum('... z y x, l x -> l ... z y x', y, this.temporalBasis.conj())
    const imgWeighted = this.fourierOp.adjoint(kWeighted)
    return einsum('l ... z y x, l ... z y x -> ... z y x', imgWeighted, this.spatialBasis.conj())
  }
}

/** The distinct values among `steps` evenly spaced quantiles of `values`, in ascending order. */
function uniqueQuantiles(values: Float32Array | Int32Array, steps: number): number[] {
  const sorted = Float32Array.from(values).sort()
  const quantiles = Array.from({ length: steps }, (_, i) => {
    const position = steps === 1 ? 0 : (i / (steps - 1)) * (sorted.length - 1)
    const low = Math.floor(position)
    const high = Math.min(low + 1, sorted.length - 1)
    return Math.fround(sorted[low] + (sorted[high] - sorted[low]) * (position - low))
  })
  return [...new Set(quantiles)].sort((a, b) => a - b)
}

/** `exp(-i a[l] b)` for a vector `a` and a real tensor `b`, with shape `(l, *b.shape)`. */
const phaseBasis = (a: Tensor, b: Tensor): Tensor => polar(1, a.reshape([a.size, ...b.shape.map(() => 1)]).mul(b).neg())

/**
 * Multi-Frequency Interpolation (MFI) B0-informed Fourier operator.
 *
 * Approximates the off-resonance phase with discrete frequency bins and linear interpolation of the image between the
 * bins [1].
 *
 * The operator reads the off-resonance map during setup and is made with `await MultiFrequencyFourierOp.create(...)`.
 *
 * References:
 * - [1] Man LC, Pauly JM, Macovski A. Multifrequency interpolation for fast off-resonance correction. Magn Reson Med.
 *   1997;37(5):785-792.
 */
export class MultiFrequencyFourierOp extends B0InformedFourierOp {
  /**
   * Create the operator.
   *
   * @param fourierOp - The underlying Fourier operator.
   * @param b0Map - Off-resonance map in Hz with shape `(..., z, y, x)`.
   * @param readoutTimes - Time of each readout sample in s, with shape `(samples,)`.
   * @param options.nBins - Number of frequency bins, 32 by default. Their centres are quantiles of the map; equal
   *   quantiles give one bin.
   * @returns The operator.
   * @throws If `nBins` is not positive.
   */
  static async create(fourierOp: LinearOperator, b0Map: Tensor, readoutTimes: Tensor, options: { nBins?: number } = {}): Promise<MultiFrequencyFourierOp> {
    const { nBins = 32 } = options
    if (nBins <= 0) throw new Error('nBins must be strictly positive.')
    const b0MapRad = b0Map.mul(2 * Math.PI)
    const centers = uniqueQuantiles(await b0MapRad.data(), nBins)
    const n = centers.length
    return step(b0MapRad, () => {
      const temporalBasis = phaseBasis(tensor(Float32Array.from(centers)), readoutTimes)
      if (n === 1) return new MultiFrequencyFourierOp(fourierOp, ones([1, ...b0Map.shape], 'complex64'), temporalBasis)
      // weights of the linear interpolation between neighbouring centres: rising from the left, falling to the right
      const column = (values: (l: number) => number): Tensor => tensor(Float32Array.from(centers, (_, l) => values(l)), { shape: [n, ...b0Map.shape.map(() => 1)] })
      const rise = b0MapRad
        .sub(column((l) => centers[Math.max(l - 1, 0)]))
        .mul(column((l) => (l ? 1 / (centers[l] - centers[l - 1]) : 0)))
        .add(column((l) => Number(l === 0)))
      const fall = column((l) => centers[Math.min(l + 1, n - 1)])
        .sub(b0MapRad)
        .mul(column((l) => (l < n - 1 ? 1 / (centers[l + 1] - centers[l]) : 0)))
        .add(column((l) => Number(l === n - 1)))
      return new MultiFrequencyFourierOp(fourierOp, rise.minimum(fall).clamp(0).cast('complex64'), temporalBasis)
    })
  }
}

/**
 * Time-Segmented Reconstruction (TSR) B0-informed Fourier operator.
 *
 * Approximates the phase by dividing the readout into time segments and using least squares optimal interpolators for
 * the temporal components [1].
 *
 * The operator reads the off-resonance map and the readout times during setup and is made with
 * `await TimeSegmentedFourierOp.create(...)`.
 *
 * References:
 * - [1] Noll DC, Meyer CH, Pauly JM, Nishimura DG, Macovski A. A homogeneity correction method for magnetic resonance
 *   imaging with time-varying gradients. IEEE Trans Med Imaging. 1991;10(4):629-637.
 */
export class TimeSegmentedFourierOp extends B0InformedFourierOp {
  /**
   * Create the operator.
   *
   * @param fourierOp - The underlying Fourier operator.
   * @param b0Map - Off-resonance map in Hz with shape `(..., z, y, x)`.
   * @param readoutTimes - Time of each readout sample in s, with shape `(samples,)`.
   * @param options.nSegments - Number of time segments, 32 by default. They are equally spaced from the first to the
   *   last readout time.
   * @param options.nDesignFrequencies - Number of frequencies for the least squares design of the interpolators, 64 by
   *   default. They are quantiles of the map. The interpolators are the minimum norm solution up to single precision.
   * @returns The operator.
   * @throws If `nSegments` is not positive.
   */
  static async create(
    fourierOp: LinearOperator,
    b0Map: Tensor,
    readoutTimes: Tensor,
    options: { nSegments?: number; nDesignFrequencies?: number } = {},
  ): Promise<TimeSegmentedFourierOp> {
    const { nSegments = 32, nDesignFrequencies = 64 } = options
    if (nSegments <= 0) throw new Error('nSegments must be strictly positive.')
    const b0MapRad = b0Map.mul(2 * Math.PI)
    const times = await readoutTimes.data()
    const frequencies = uniqueQuantiles(await b0MapRad.data(), nDesignFrequencies)
    const spacing = nSegments === 1 ? 0 : (times.at(-1)! - times[0]) / (nSegments - 1)
    const timeSegments = Array.from({ length: nSegments }, (_, l) => times[0] + l * spacing)
    return step(b0MapRad, () => {
      const designFrequencies = tensor(frequencies)
      const segmentPhases = phaseBasis(designFrequencies, tensor(timeSegments))
      const targetPhases = phaseBasis(designFrequencies, readoutTimes)
      // https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=10517636 eq 5
      const temporalBasis = lstsq(segmentPhases, targetPhases)
      return new TimeSegmentedFourierOp(fourierOp, phaseBasis(tensor(timeSegments), b0MapRad), temporalBasis)
    })
  }
}

/**
 * Conjugate Phase (CP) B0-informed Fourier operator.
 *
 * Evaluates the phase accumulation exactly, without a separable approximation, with one Fourier transform per readout
 * sample, which is very expensive [1].
 *
 * References:
 * - [1] Maeda A, Sano K, Yokoyama T. Reconstruction by two-dimensional time phase correction. IEEE Trans Med Imaging.
 *   1988;7(1):26-31.
 */
export class ConjugatePhaseFourierOp extends B0InformedFourierOp {
  /**
   * @param fourierOp - The underlying Fourier operator.
   * @param b0Map - Off-resonance map in Hz with shape `(..., z, y, x)`.
   * @param readoutTimes - Time of each readout sample in s, with shape `(samples,)`.
   */
  constructor(fourierOp: LinearOperator, b0Map: Tensor, readoutTimes: Tensor) {
    super(fourierOp, phaseBasis(readoutTimes, b0Map.mul(2 * Math.PI)), eye(readoutTimes.size, 'complex64'))
  }
}
