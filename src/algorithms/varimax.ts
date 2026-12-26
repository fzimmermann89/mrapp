import { eye, svd, tidy } from '../tensor/index.ts'
import type { Tensor } from '../tensor/index.ts'

/**
 * Apply an orthogonal varimax rotation.
 *
 * Each iteration updates the rotation `R` of the loadings `L = phi^T` to `U V^H` from the singular value
 * decomposition `U S V^H = L^H (Lambda * (|Lambda|^2 - gamma mean(|Lambda|^2)))`, with `Lambda = L R` and the mean
 * over the channels. There is no convergence check.
 *
 * @param phi - Input matrix of shape `(*batch, components, channels)`. The rotation is across the components.
 * @param gamma - Power parameter of the orthomax criterion. 1 gives varimax.
 * @param nIterations - Number of rotation iterations.
 * @returns Rotated matrix with the shape of `phi`.
 * @throws If `nIterations` is negative.
 */
export function varimax(phi: Tensor, gamma = 1.0, nIterations = 20): Tensor {
  if (nIterations < 0) throw new Error('Number of iterations must be non-negative.')
  return tidy(() => {
    const loadings = phi.transpose()
    let rotation = eye(loadings.shape.at(-1)!, phi.dtype)
    for (let i = 0; i < nIterations; i++) {
      const rotated = loadings.matmul(rotation)
      const squaredMagnitude = rotated.abs().square()
      const weighted = rotated.mul(squaredMagnitude.sub(squaredMagnitude.mean(-2, true).mul(gamma)))
      const [u, , vh] = svd(loadings.adjoint().matmul(weighted))
      rotation = u.matmul(vh)
    }
    return loadings.matmul(rotation).transpose()
  })
}
