import type { SpatialDimension } from '../../data/SpatialDimension.ts'
import { Complex, cat, eigh, einsum, sizeOf, tensor, tidy, where } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { slidingWindow } from '../../utils/slidingWindow.ts'

/** Options of {@link espirit}. */
export interface EspiritOptions {
  /**
   * Relative singular value cutoff of the calibration kernels, as in SigPy: kernels with
   * `s_i / s_max > singularValueThreshold` are retained. BART thresholds the relative eigenvalues of the calibration
   * Gram matrix: for BART `ecalib -t t` use `sqrt(t)`, e.g. about 0.141421 for `-t 0.02`. The eigendecomposition of
   * the Gram matrix loses precision for very small cutoffs. In `[0, 1]`, default 0.02.
   */
  singularValueThreshold?: number
  /** Edge size of the calibration kernel, i.e. of the scanning window, clipped to the size of the data. Default 6. */
  kernelWidth?: number
  /**
   * Eigenvalue cutoff of the support of the maps, independent of the kernel cutoff. Maps with eigenvalues at or
   * below this value are set to zero. In `[0, 1]`, default 0.8.
   */
  cropThreshold?: number
  /** Number of iterations of the power method. Default 10. */
  nIterations?: number
}

/** Complex tensor `exp(i * angles)` of `shape` from host values. */
const phasor = (angles: number[], shape: number[]): Tensor =>
  tensor(Float32Array.from(angles.flatMap((angle) => [Math.cos(angle), Math.sin(angle)])), { shape, dtype: 'complex64' })

/** Cross-correlations `(coils, coils, 2c-1, 2b-1, 2a-1)` of kernels `(n, coils, c, b, a)` on their signed-lag grid. */
function espiritCorrelations(kernels: Tensor): Tensor {
  const padding = kernels.shape.map((n, d): [number, number] => [0, d < 2 ? 0 : n - 1])
  const transformed = kernels.pad(padding).fft([-3, -2, -1])
  return einsum('n c z y x, n d z y x -> c d z y x', transformed, transformed.conj()).ifft([-3, -2, -1])
}

/**
 * Calculate coil sensitivity maps using the ESPIRiT method [UEC2013].
 *
 * This is for a single set of Cartesian coil k-space data; apply it to each set individually, or use
 * `CsmData.fromKDataEspirit`, which does this for a whole dataset. The implementation is inspired by
 * `sigpy.mri.app.EspiritCalib`.
 *
 * The kernels are the eigenvectors of the Gram matrix of all calibration patches of `kernelWidth` whose singular
 * value is above the threshold. The map in each voxel is the dominant eigenvector of the kernel covariance, found
 * by power iterations and normalized to unit norm over the coils, with the phase of the first coil removed. Voxels
 * with a dominant eigenvalue at or below `cropThreshold` are zero. Covariance and power iterations are evaluated
 * in slabs along the largest image axis to limit the working memory.
 *
 * References:
 * - [UEC2013] Uecker M, Lai P, Murphy MJ, Virtue P, Elad M, Pauly JM, Vasanawala SS, Lustig M (2013) ESPIRiT - an
 *   eigenvalue approach to autocalibrating parallel MRI: Where SENSE meets GRAPPA. MRM
 *
 * @param coilKSpace - Cartesian calibration k-space of each coil, shape `(coils, kz, ky, kx)`.
 * @param imgShape - Shape of the reconstructed image.
 * @param options - See {@link EspiritOptions}.
 * @returns Coil sensitivity maps, shape `(coils, *imgShape.zyx)`.
 * @throws If `coilKSpace` is not a nonempty 4D tensor, if an option is out of its range, or if the image is
 *   smaller than the calibration kernel.
 */
export function espirit(coilKSpace: Tensor, imgShape: SpatialDimension<number>, options: EspiritOptions = {}): Tensor {
  const { singularValueThreshold = 0.02, kernelWidth = 6, cropThreshold = 0.8, nIterations = 10 } = options
  if (coilKSpace.rank !== 4 || coilKSpace.shape.some((n) => n < 1)) throw new Error('ESPIRiT expects nonempty (coils, kz, ky, kx) calibration data.')
  if (kernelWidth < 1 || nIterations < 1) throw new Error('kernelWidth and nIterations must be positive.')
  if ([singularValueThreshold, cropThreshold].some((threshold) => !(threshold >= 0 && threshold <= 1))) {
    throw new Error('ESPIRiT thresholds must lie between zero and one.')
  }
  const kernelShape = coilKSpace.shape.slice(-3).map((n) => Math.min(n, kernelWidth))
  if (imgShape.zyx.some((out, d) => out < kernelShape[d])) throw new Error('The output grid must be at least as large as the calibration kernel.')
  const nCoils = coilKSpace.shape[0]

  // split along the largest image axis, the other two transforms stay FFTs
  const axis = imgShape.zyx.indexOf(Math.max(...imgShape.zyx))
  const shape = [imgShape.zyx[axis], ...imgShape.zyx.filter((_, d) => d !== axis)]
  const support = [axis, ...[0, 1, 2].filter((d) => d !== axis)].map((d) => 2 * kernelShape[d] - 1)
  // signed correlation lags and their flat (modulo) positions on the in-slice output grid
  const lags = support.map((n) => Array.from({ length: n }, (_, k) => ((k + (n >> 1)) % n) - (n >> 1)))
  const modulo = (lag: number, size: number): number => ((lag % size) + size) % size
  const index = lags[1].flatMap((y) => lags[2].map((x) => modulo(y, shape[1]) * shape[2] + modulo(x, shape[2])))
  const centerPhase = (lag: number, size: number): number => ((-2 * Math.PI) / size) * (size >> 1) * lag
  const centering = lags[1].flatMap((y) => lags[2].map((x) => centerPhase(y, shape[1]) + centerPhase(x, shape[2])))
  const slicesPerBatch = Math.max(1, Math.floor(2 ** 18 / (shape[1] * shape[2])))

  return tidy(() => {
    // calibration matrix of all kernel-sized patches, shape (patches, coils * kernel size)
    const patches = slidingWindow(coilKSpace, kernelShape, { dims: [1, 2, 3] })
    const mat = patches.reshape([sizeOf(patches.shape.slice(0, 3)), nCoils * sizeOf(kernelShape)])
    // Gram eigenvalues are squared singular values; kernels below the cutoff are zeroed, which keeps the shapes static
    const [eigenvalues, eigenvectors] = eigh(mat.adjoint().matmul(mat))
    const retained = eigenvalues.gt(eigenvalues.narrow(-1, eigenvalues.size - 1, 1).mul(singularValueThreshold ** 2))
    const kernels = where(retained.unsqueeze(-1), eigenvectors.adjoint(), 0).reshape([eigenvalues.size, nCoils, ...kernelShape])
    const correlations = espiritCorrelations(kernels)
      .moveaxis(axis + 2, -3)
      .mul(phasor(centering, [support[1], support[2]]))
      .div(sizeOf(kernelShape))

    const maps: Tensor[] = []
    for (let start = 0; start < shape[0]; start += slicesPerBatch) {
      const nSlices = Math.min(slicesPerBatch, shape[0] - start)
      // explicit inverse Fourier sum along the split axis and ifft2 for the other two, accumulating signed lags
      // modulo the output size
      const fourierPhase = Array.from({ length: nSlices }, (_, p) => lags[0].map((lag) => ((2 * Math.PI) / shape[0]) * (start + p - (shape[0] >> 1)) * lag))
      const map = tidy(() => {
        const values = einsum('p z, c d z y x -> c d p y x', phasor(fourierPhase.flat(), [nSlices, support[0]]), correlations)
        const aha = values.flatten(-2).indexAdd(-1, index, shape[1] * shape[2]).unflatten(-1, shape.slice(1)).ifft([-2, -1], 'forward')

        // seed with the summed covariance columns plus a small part of the column with maximal diagonal, which
        // breaks symmetries; use that column alone where the combined seed nearly cancels
        const seed = einsum('c c p y x -> c p y x', aha).real().argmax(0)
        const fallback = aha.takeAlongDim(seed.reshape([1, 1, ...seed.shape]), 1).squeeze(1)
        const norm = (x: Tensor): Tensor => x.abs().square().sum(0, true).sqrt()
        let v = aha.sum(1).add(fallback.mul(0.01))
        v = where(norm(v).gt(norm(fallback).mul(1e-3)), v, fallback)

        // power iterations for the dominant eigenvector in each voxel
        for (let iteration = 0; iteration < nIterations; iteration++) {
          v = einsum('a b z y x, b z y x -> a z y x', aha, v.div(norm(v).clamp(1e-12)))
        }
        const maxEig = norm(v)
        const csm = v.div(maxEig.clamp(1e-12))

        // phase relative to the first coil, or to the strongest coil where the first vanishes
        const first = csm.narrow(0, 0, 1)
        const strongest = csm.takeAlongDim(csm.abs().argmax(0, true), 0)
        const reference = where(first.abs().gt(1e-12), first, strongest)
        const phase = where(reference.abs().gt(1e-12), reference.conj().div(reference.abs().clamp(1e-12)), new Complex(1, 0))
        return where(maxEig.gt(cropThreshold), csm.mul(phase), 0)
      })
      maps.push(map)
    }
    return cat(maps, 1).moveaxis(1, axis + 1)
  })
}
