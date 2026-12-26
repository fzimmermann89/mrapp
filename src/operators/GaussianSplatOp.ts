import type { SpatialDimension } from '../data/SpatialDimension.ts'
import { arange, broadcastTensors, einsum, stack, type Tensor } from '../tensor/index.ts'
import type { KTrajectoryLike } from './CartesianSamplingOp.ts'
import { Operator } from './Operator.ts'

type Parameters = [coefficients: Tensor, centers: Tensor, sigma: Tensor]

/** Contract the blob dimension of `(... coils blobs)` coefficients with one `(... size blobs)` factor per axis. */
function synthesize(coefficients: Tensor, factors: Tensor[]): Tensor {
  if (factors.length === 3) {
    return einsum('... coils blobs, ... z blobs, ... y blobs, ... x blobs -> ... coils z y x', coefficients, ...factors)
  }
  return einsum('... coils blobs, ... y blobs, ... x blobs -> ... coils y x', coefficients, ...factors).unsqueeze(-3)
}

/**
 * Sample unit-integral, axis-aligned Gaussians on a centered pixel grid.
 *
 * `forward(coefficients, centers, sigma)` takes integrated intensities `(... coils blobs)`, and centers relative
 * to the central pixel and standard deviations in pixels, both `(... ndim blobs)` in (z,) y, x order. It returns
 * the image `(... coils z y x)`. Blobs are truncated at the image boundary.
 */
export class GaussianSplatOp extends Operator<Parameters> {
  readonly axes: Tensor[]

  /** A singleton z dimension of `reconMatrix` selects 2D blobs. */
  constructor(reconMatrix: SpatialDimension<number>) {
    super()
    const sizes = reconMatrix.zyx.slice(reconMatrix.z > 1 ? 0 : 1)
    this.axes = sizes.map((n) => arange(n).sub(Math.floor(n / 2)).unsqueeze(-1))
  }

  forward(coefficients: Tensor, centers: Tensor, sigma: Tensor): Tensor {
    const widths = sigma.unbind(-2).map((width) => width.unsqueeze(-2))
    const factors = centers.unbind(-2).map((center, k) => {
      const offset = this.axes[k].sub(center.unsqueeze(-2))
      return offset.div(widths[k]).square().mul(-0.5).exp().div(widths[k].mul(Math.sqrt(2 * Math.PI)))
    })
    return synthesize(coefficients, factors)
  }
}

/**
 * Evaluate the continuous Fourier transform of the blobs of `GaussianSplatOp`.
 *
 * Uses the orthonormal scaling of `FourierOp` and returns k-space `(... coils k2 k1 k0)`. Unlike an FFT of
 * sampled blobs, this model has no truncation at image boundaries and no aliasing of narrow Gaussians.
 */
export class GaussianSplatKSpaceOp extends Operator<Parameters> {
  readonly omega: Tensor[]
  readonly scale: number

  /**
   * `traj` is a separable trajectory with kz, ky and kx along k2, k1 and k0, in grid units. For a singleton z
   * dimension of `encodingMatrix`, kz has to be zero, which is not checked.
   */
  constructor(encodingMatrix: SpatialDimension<number>, traj: KTrajectoryLike) {
    super()
    const ones = (k: Tensor, dims: number[]): boolean => dims.every((d) => k.shape.at(d) === 1)
    const is2d = encodingMatrix.z === 1
    if (!ones(traj.kz, [-2, -1]) || !ones(traj.ky, [-3, -1]) || !ones(traj.kx, [-3, -2]) || (is2d && !ones(traj.kz, [-3]))) {
      throw new Error('Expected a separable trajectory with kz, ky and kx along k2, k1 and k0.')
    }
    // (... coils k2 k1 k0) to (... samples 1) along the direction of each trajectory component
    const along = (k: Tensor, dim: number): Tensor => k.moveaxis(dim, -1).select(-2, 0).select(-2, 0).select(-2, 0).unsqueeze(-1)
    const ks = [along(traj.kz, -3), along(traj.ky, -2), along(traj.kx, -1)].slice(is2d ? 1 : 0)
    const sizes = encodingMatrix.zyx.slice(is2d ? 1 : 0)
    this.omega = ks.map((k, i) => k.cast('float32').mul((2 * Math.PI) / sizes[i]))
    this.scale = 1 / Math.sqrt(sizes.reduce((a, b) => a * b))
  }

  forward(coefficients: Tensor, centers: Tensor, sigma: Tensor): Tensor {
    const widths = sigma.unbind(-2)
    const factors = centers.unbind(-2).map((center, k) => {
      const decay = this.omega[k].mul(widths[k].unsqueeze(-2)).square().mul(-0.5)
      const phase = this.omega[k].mul(center.unsqueeze(-2)).neg()
      return stack(broadcastTensors(decay, phase), -1).viewAsComplex().exp()
    })
    return synthesize(coefficients, factors).mul(this.scale)
  }
}
