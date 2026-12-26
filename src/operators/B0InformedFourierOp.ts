import { Tensor, einsum, eye, lstsq, ones, polar, step, tensor } from '../tensor/index.ts'
import { LinearOperator } from './LinearOperator.ts'

/**
 * Base class of the B0-informed Fourier operators.
 *
 * Accounts for off-resonance by a separable approximation of the phase accumulated during the readout:
 * `sum_l temporalBasis[l] * F(spatialBasis[l] * x)`. Base of the multi-frequency interpolation, the time-segmented
 * and the conjugate phase operator.
 */
export abstract class B0InformedFourierOp extends LinearOperator {
  readonly fourierOp: LinearOperator
  /** Spatial basis `(l, ..., z, y, x)`. */
  readonly spatialBasis: Tensor
  /** Temporal basis `(l, samples)` along the readout k0. */
  readonly temporalBasis: Tensor

  constructor(fourierOp: LinearOperator, spatialBasis: Tensor, temporalBasis: Tensor) {
    super()
    this.fourierOp = fourierOp
    this.spatialBasis = spatialBasis
    this.temporalBasis = temporalBasis
  }

  /** Transform images `(..., coils, z, y, x)` to k-space `(..., coils, k2, k1, k0)` with off-resonance. */
  forward(x: Tensor): Tensor {
    const imgWeighted = einsum('... z y x, l ... z y x -> l ... z y x', x, this.spatialBasis)
    const kWeighted = this.fourierOp.forward(imgWeighted)
    return einsum('l ... z y x, l x -> ... z y x', kWeighted, this.temporalBasis)
  }

  /** Transform k-space data `(..., coils, k2, k1, k0)` to images `(..., coils, z, y, x)`. */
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
 * Approximates the off-resonance phase with discrete frequency bins and linear interpolation of the image
 * between the bins (Man, Pauly, Macovski, Magn Reson Med 1997).
 */
export class MultiFrequencyFourierOp extends B0InformedFourierOp {
  /**
   * `b0Map` is the off-resonance in Hz `(..., z, y, x)`, `readoutTimes` the time of each readout sample in s
   * `(samples,)`. The centres of up to `nBins` frequency bins are quantiles of the map.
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
 * Approximates the phase with time segments of the readout and least squares optimal temporal interpolators
 * (Noll et al., IEEE Trans Med Imaging 1991).
 */
export class TimeSegmentedFourierOp extends B0InformedFourierOp {
  /**
   * `b0Map` is the off-resonance in Hz `(..., z, y, x)`, `readoutTimes` the time of each readout sample in s
   * `(samples,)`. The interpolators between `nSegments` time segments are fitted at up to `nDesignFrequencies`
   * quantiles of the map. They are the minimum norm solution up to single precision.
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
 * Evaluates the phase exactly with one Fourier transform per readout sample, which is very expensive
 * (Maeda, Sano, Yokoyama, IEEE Trans Med Imaging 1988).
 */
export class ConjugatePhaseFourierOp extends B0InformedFourierOp {
  /**
   * `b0Map` is the off-resonance in Hz `(..., z, y, x)`, `readoutTimes` the time of each readout sample in s
   * `(samples,)`.
   */
  constructor(fourierOp: LinearOperator, b0Map: Tensor, readoutTimes: Tensor) {
    super(fourierOp, phaseBasis(readoutTimes, b0Map.mul(2 * Math.PI)), eye(readoutTimes.size, 'complex64'))
  }
}
