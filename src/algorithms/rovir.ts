import { EinsumOp } from '../operators/EinsumOp.ts'
import { cholesky, diagonal, eigh, einsum, eye, item, qr, solveTriangular, tidy } from '../tensor/index.ts'
import type { Tensor } from '../tensor/index.ts'

/**
 * Orthonormal ROVir coil compression operator `(..., coil, z, y, x) -> (..., compressedCoil, z, y, x)`.
 *
 * ROVir keeps the `nCompressedCoils` virtual coils with the most signal inside the region `roiMask (z, y, x)`
 * relative to the background, its complement: the dominant generalized eigenvectors of the covariances of the
 * prewhitened coil images `img (coil, z, y, x)` in both regions. A QR decomposition makes the compression
 * matrix orthonormal, which keeps the compressed subspace and leaves the noise statistics unchanged.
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
