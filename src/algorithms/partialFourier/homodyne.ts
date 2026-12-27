import { FastFourierOp } from '../../operators/FastFourierOp.ts'
import { normalizeDim, normalizeDims, polar, stack, tensor, tidy, tidyAsync, where } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'

/**
 * Check the arguments of the partial Fourier reconstructions.
 *
 * @returns The Fourier operator along `dims`, the nonnegative partial Fourier axis, and the mask with the shape of
 *   `kspace`.
 */
export function partialFourierSetup(kspace: Tensor, acquiredMask: Tensor, dims: readonly number[], partialFourierDim: number): { fourierOp: FastFourierOp; axis: number; mask: Tensor } {
  if (acquiredMask.dtype !== 'bool') throw new Error('acquiredMask must be boolean.')
  const fourierDims = normalizeDims(dims, kspace.rank)
  const axis = normalizeDim(partialFourierDim, kspace.rank)
  if (!fourierDims.includes(axis)) throw new Error('Fourier dimensions must be non-empty and include partialFourierDim.')
  return { fourierOp: new FastFourierOp({ dims: fourierDims }), axis, mask: acquiredMask.expand(kspace.shape) }
}

/** Acquired part of a partial Fourier axis, as found by {@link partialFourierCenter}. */
export interface PartialFourierCenter {
  /**
   * Hann taper over the symmetrically acquired centre and zero outside of it. It has the rank of the mask, the
   * size of the partial Fourier axis along that axis and one along the others.
   */
  center: Tensor
  /** Number of acquired conjugate pairs around DC, which is at index `floor(size / 2)`. */
  radius: number
  /** Acquired side: -1 if the samples start at the lower edge, otherwise +1. */
  side: number
}

/**
 * Find the symmetrically acquired centre of a partial Fourier acquisition. Reads the mask back.
 *
 * @param acquiredMask - Boolean mask of the acquired samples on the full centred Cartesian grid.
 * @param axis - Partial Fourier axis, as a nonnegative index.
 * @returns The taper of the centre, its radius and the acquired side, or `null` if all samples are acquired.
 * @throws If the mask differs along another dimension than `axis`, is empty, if the acquired samples are not
 *   contiguous or do not touch an edge, or if they do not include DC and at least one conjugate pair.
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
 * Returns `F(p Re(conj(p) F^H(w k)))` with the phase `p` estimated from a tapered symmetric centre. The weights `w`
 * are a linear ramp along the partial Fourier axis: 0 where the conjugate sample was acquired instead, rising from
 * 0 to 2 over the symmetrically acquired centre, and 2 where only this side was acquired.
 *
 * @param kspace - Complex data on the full centred Cartesian grid.
 * @param acquiredMask - Boolean acquisition mask, broadcastable to `kspace`; see `pocs` for the requirements.
 * @param dims - Axes of the centred orthonormal FFT, including `partialFourierDim`.
 * @param partialFourierDim - Partial Fourier axis. Negative values count from the end.
 * @returns Phase-restored k-space with the shape of `kspace`. Signed image amplitudes are retained. Acquired values
 *   may change; fully sampled data are returned unchanged.
 * @throws If the mask is not boolean or not a valid partial Fourier mask, or if `dims` does not include
 *   `partialFourierDim`.
 */
export async function homodyne(kspace: Tensor, acquiredMask: Tensor, dims: readonly number[], partialFourierDim: number): Promise<Tensor> {
  return tidyAsync(async (own) => {
    const { fourierOp, axis, mask } = own(() => partialFourierSetup(kspace, acquiredMask, dims, partialFourierDim))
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
