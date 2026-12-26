import { FastFourierOp } from '../../operators/FastFourierOp.ts'
import { polar, stack, tensor, tidy, tidyAsync, where } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { normalizeIndex, normalizeIndices } from '../../utils/reshape.ts'

/** Acquired part of a partial Fourier axis. */
export interface PartialFourierCenter {
  /** Symmetric taper of the fully acquired centre, broadcastable along the partial Fourier axis. */
  center: Tensor
  /** Number of acquired conjugate pairs around the centre. */
  radius: number
  /** Acquired side: -1 if the samples start at the lower edge, otherwise +1. */
  side: number
}

/**
 * The symmetric centre taper, its radius and the acquired side of a mask along `axis`, or `null` if all samples
 * are acquired. Reads the mask back.
 */
export async function partialFourierCenter(acquiredMask: Tensor, axis: number): Promise<PartialFourierCenter | null> {
  const others = acquiredMask.shape.map((_, d) => d).filter((d) => d !== axis)
  const lines = tidy(() => stack([acquiredMask.any(others), acquiredMask.all(others)]))
  const values = await lines.data()
  lines.dispose()
  const size = acquiredMask.shape[axis]
  const support = Array.from(values.subarray(0, size), (value) => value !== 0)
  if (values.subarray(size).every((value) => value !== 0)) return null
  if (support.some((value, i) => value !== (values[size + i] !== 0))) {
    throw new Error('acquiredMask must be identical along all dimensions except the partial Fourier axis.')
  }
  const [first, last] = [support.indexOf(true), support.lastIndexOf(true)]
  if (first < 0) throw new Error('acquiredMask must contain acquired samples.')
  if (support.slice(first, last + 1).includes(false) || (first !== 0 && last !== size - 1)) {
    throw new Error('Acquired support must be contiguous and touch an edge of the partial Fourier axis.')
  }
  const dc = Math.floor(size / 2)
  const radius = Math.min(dc - first, last - dc)
  if (radius < 1) throw new Error('Partial Fourier phase calibration requires DC and at least one acquired conjugate pair.')
  const taper = Float32Array.from({ length: size }, (_, i) => (Math.abs(i - dc) <= radius ? 0.5 * (1 + Math.cos((Math.PI * (i - dc)) / (radius + 1))) : 0))
  return { center: tensor(taper, { shape: acquiredMask.shape.map((_, d) => (d === axis ? size : 1)) }), radius, side: first === 0 ? -1 : 1 }
}

/**
 * Complete Cartesian k-space using homodyne ramp weighting.
 *
 * Returns `F(p Re(conj(p) F^H(w k)))` with the phase `p` estimated from a tapered symmetric centre and linear
 * ramp weights `w`. `kspace` are complex data on the full centred Cartesian grid, `acquiredMask` is a boolean
 * mask as for `pocs`, `dims` are the axes of the centred orthonormal FFT, including `partialFourierDim`.
 * The result has the shape of `kspace` and keeps signed image amplitudes. Acquired values may change; fully
 * sampled data are returned unchanged.
 */
export async function homodyne(kspace: Tensor, acquiredMask: Tensor, dims: readonly number[], partialFourierDim: number): Promise<Tensor> {
  if (acquiredMask.dtype !== 'bool') throw new Error('acquiredMask must be boolean.')
  const fourierDims = normalizeIndices(kspace.rank, dims)
  const axis = normalizeIndex(kspace.rank, partialFourierDim)
  if (!fourierDims.includes(axis)) throw new Error('Fourier dimensions must be non-empty and include partialFourierDim.')
  const fourierOp = new FastFourierOp({ dims: fourierDims })
  return tidyAsync(async (own) => {
    const mask = own(() => acquiredMask.expand(kspace.shape))
    const support = own(await partialFourierCenter(mask, axis))
    if (!support) return kspace
    const { center, radius, side } = support
    const size = kspace.shape[axis]
    const ramp = Float32Array.from({ length: size }, (_, i) => Math.min(2, Math.max(0, 1 + (side * (i - Math.floor(size / 2))) / radius)))
    // the Nyquist sample is its own conjugate and is not doubled
    if (size % 2 === 0) ramp[0] = 1
    return tidy(() => {
      const measured = where(mask, kspace, 0)
      const lowResolution = fourierOp.adjoint(measured.mul(center))
      const phase = polar(1, lowResolution.angle())
      const weightedImage = fourierOp.adjoint(measured.mul(tensor(ramp, { shape: center.shape })))
      return fourierOp.forward(phase.mul(phase.conj().mul(weightedImage).real()))
    })
  })
}
