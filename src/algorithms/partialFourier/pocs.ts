import { FastFourierOp } from '../../operators/FastFourierOp.ts'
import { polar, step, tidy, tidyAsync, where } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { normalizeIndex, normalizeIndices } from '../../utils/reshape.ts'
import { partialFourierCenter } from './homodyne.ts'

/**
 * Complete Cartesian k-space using projection onto convex sets (POCS).
 *
 * The phase `p` is estimated from a tapered symmetric centre. Then the projection `x -> p Re(conj(p) x)` in image
 * space alternates with the replacement of the acquired data in k-space.
 *
 * @param kspace - Complex data on the full centred Cartesian grid.
 * @param acquiredMask - Boolean mask broadcastable to `kspace`. The acquired interval has to touch an edge along
 *   `partialFourierDim`, include DC and a conjugate pair, and be the same for all batches and coils. The other axes
 *   have to be fully sampled.
 * @param dims - Axes of the centred orthonormal FFT, including `partialFourierDim`.
 * @param partialFourierDim - Partial Fourier axis. Negative values count from the end.
 * @param options.nIterations - Number of projections. Zero returns the zero-filled acquired data. Default 10.
 * @returns Completed k-space with the shape of `kspace`. Acquired values are preserved exactly; fully sampled data
 *   are returned unchanged.
 * @throws If `nIterations` is negative, the mask is not boolean or not a valid partial Fourier mask, or if `dims`
 *   does not include `partialFourierDim`.
 */
export async function pocs(kspace: Tensor, acquiredMask: Tensor, dims: readonly number[], partialFourierDim: number, options: { nIterations?: number } = {}): Promise<Tensor> {
  const { nIterations = 10 } = options
  if (nIterations < 0) throw new Error('nIterations must be non-negative.')
  if (acquiredMask.dtype !== 'bool') throw new Error('acquiredMask must be boolean.')
  const fourierDims = normalizeIndices(kspace.rank, dims)
  const axis = normalizeIndex(kspace.rank, partialFourierDim)
  if (!fourierDims.includes(axis)) throw new Error('Fourier dimensions must be non-empty and include partialFourierDim.')
  const fourierOp = new FastFourierOp({ dims: fourierDims })
  return tidyAsync(async (own) => {
    const mask = own(() => acquiredMask.expand(kspace.shape))
    const support = own(await partialFourierCenter(mask, axis))
    if (!support) return kspace
    return tidy(() => {
      const measured = where(mask, kspace, 0)
      if (nIterations === 0) return measured
      const phase = polar(1, fourierOp.adjoint(measured.mul(support.center)).angle())
      let completed = measured.detach()
      for (let iteration = 0; iteration < nIterations; iteration++) {
        completed = step(completed, (current) => {
          const image = fourierOp.adjoint(current)
          return where(mask, measured, fourierOp.forward(phase.mul(phase.conj().mul(image).real())))
        })
      }
      return completed
    })
  })
}
