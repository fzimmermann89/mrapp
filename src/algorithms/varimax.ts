import { eye, svd, tidy } from '../tensor/index.ts'
import type { Tensor } from '../tensor/index.ts'

/**
 * Orthogonal varimax rotation of `phi` of shape `(*batch, components, channels)` across the components.
 *
 * `gamma` is the power of the orthomax criterion, 1 gives varimax. Returns the rotated matrix of the same shape.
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
