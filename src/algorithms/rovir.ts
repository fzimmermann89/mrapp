import { EinsumOp } from '../operators/EinsumOp.ts'
import { cholesky, diagonal, eigh, einsum, eye, item, qr, solveTriangular, tidy } from '../tensor/index.ts'
import type { Tensor } from '../tensor/index.ts'

/**
 * Orthonormal ROVir coil compression operator.
 *
 * ROVir emphasizes the signal inside a region of interest while suppressing a background region. The covariances
 * of the coil images inside the ROI and in the background are estimated, the generalized eigenproblem is solved
 * by whitening with the background covariance, and the dominant eigenvectors are kept. A small multiple of the
 * identity is added to the background covariance, which stabilizes the problem if it is close to singular.
 *
 * An additional QR step produces an orthonormal compression matrix. This differs from the original formulation
 * [KIM2021], which uses the generalized eigenvectors directly; they are orthogonal with respect to the background
 * covariance, not orthonormal. The QR step preserves the compressed subspace but loses the interpretation of the
 * individual coils by their signal-to-interference ratio and the strict ordering by eigenvalue. The orthonormal
 * basis is convenient for prewhitened input, because it leaves the noise statistics unchanged.
 *
 * References:
 * - [KIM2021] Kim D, Cauley SF, Nayak KS, Leahy RM, Haldar JP (2021) Region-optimized virtual (ROVir) coils:
 *   Localization and/or suppression of spatial regions using sensor-domain beamforming. Magn Reson Med 86(1),
 *   197-212. https://doi.org/10.1002/mrm.28706
 *
 * @param img - Prewhitened coil images, shape `(coil, z, y, x)`.
 * @param roiMask - Mask of shape `(z, y, x)`; nonzero voxels are the ROI. The background is its complement.
 * @param options.nCompressedCoils - Number of virtual coils to retain, between 1 and the number of coils.
 * @returns Operator `(..., coil, z, y, x) -> (..., compressedCoil, z, y, x)`.
 * @throws If the shapes do not match, `nCompressedCoils` is out of range, or the ROI is empty or covers the full
 *   image.
 */
export async function rovir(img: Tensor, roiMask: Tensor, options: { nCompressedCoils: number }): Promise<EinsumOp> {
  const { nCompressedCoils } = options
  if (img.rank !== 4) throw new Error(`img must have shape (coil, z, y, x), got [${img.shape}]`)
  const nCoils = img.shape[0]
  if (roiMask.shape.join() !== img.shape.slice(1).join()) throw new Error(`roi must have shape [${img.shape.slice(1)}], got [${roiMask.shape}]`)
  if (!(nCompressedCoils >= 1 && nCompressedCoils <= nCoils)) throw new Error(`nCompressedCoils must be in [1, ${nCoils}], got ${nCompressedCoils}`)
  const nRoi = await item(() => roiMask.cast('bool').sum())
  if (nRoi === 0) throw new Error('roi does not contain any voxels')
  if (nRoi === roiMask.size) throw new Error('roi covers the full image; ROVir needs background voxels')

  return tidy(() => {
    const roi = roiMask.cast('bool').cast('float32')
    // for the compression w^H x the covariance is E[x x^H] with x a column coil vector
    const covariance = (mask: Tensor, count: number): Tensor => einsum('coil1 z y x, coil2 z y x, z y x -> coil1 coil2', img, img.conj(), mask).div(count)
    const roiCovariance = covariance(roi, nRoi)
    let backgroundCovariance = covariance(roi.neg().add(1), roi.size - nRoi)
    const identity = eye(nCoils, img.dtype)
    // stabilize the generalized eigenvalue problem if the background covariance is close to singular
    const backgroundScale = diagonal(backgroundCovariance).real().mean().clamp(1e-10)
    backgroundCovariance = backgroundCovariance.add(identity.mul(backgroundScale.mul(1e-6)))
    const backgroundWhitener = solveTriangular(cholesky(backgroundCovariance), identity, false)

    let whitenedRoiCovariance = backgroundWhitener.matmul(roiCovariance).matmul(backgroundWhitener.adjoint())
    whitenedRoiCovariance = whitenedRoiCovariance.add(whitenedRoiCovariance.adjoint()).mul(0.5)
    // the eigenvalues are ascending: the dominant eigenvectors are the last columns
    const [, eigenvectors] = eigh(whitenedRoiCovariance)
    const compressionVectors = backgroundWhitener.adjoint().matmul(eigenvectors.flip(-1).narrow(-1, 0, nCompressedCoils))
    const [orthonormalVectors] = qr(compressionVectors)
    return new EinsumOp(orthonormalVectors.adjoint(), 'compressedCoil coil, ... coil z y x -> ... compressedCoil z y x')
  })
}
