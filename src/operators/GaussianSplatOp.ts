import type { SpatialDimension } from '../data/SpatialDimension.ts'
import { arange, broadcastTensors, stack, type Tensor } from '../tensor/index.ts'
import type { KTrajectoryLike } from './CartesianSamplingOp.ts'
import { Operator } from './Operator.ts'

/**
 * The inputs of the Gaussian splat operators: coefficients `(... coils blobs)`, centers and standard deviations
 * `(... ndim blobs)`.
 */
type Parameters = [coefficients: Tensor, centers: Tensor, sigma: Tensor]

/** Products of all rows of `(... n blobs)` and `(... m blobs)` for each blob, with shape `(... n*m blobs)`. */
const rowProducts = (a: Tensor, b: Tensor): Tensor => a.unsqueeze(-2).mul(b.unsqueeze(-3)).flatten(-3, -2)

/**
 * Contract the blob dimension of `(... coils blobs)` coefficients with one `(... size blobs)` factor per axis.
 *
 * The coefficients are multiplied with the first factor and the other factors with each other, so that the sum over the
 * blobs is a matrix product. The result has the shape `(... coils z y x)`, with a singleton z dimension for two factors.
 */
function synthesize(coefficients: Tensor, factors: Tensor[]): Tensor {
  const [first, ...others] = factors
  const image = rowProducts(coefficients, first).matmul(others.reduce(rowProducts).transpose())
  const sizes = factors.map((factor) => factor.shape.at(-2)!)
  return image.reshape([...image.shape.slice(0, -2), coefficients.shape.at(-2)!, ...(sizes.length === 2 ? [1] : []), ...sizes])
}

/**
 * Sample unit-integral, axis-aligned Gaussians on a centered pixel grid.
 *
 * `forward(coefficients, centers, sigma)` takes integrated intensities `(... coils blobs)`, and centers relative to the
 * central pixel and standard deviations in pixels, both `(... ndim blobs)` in (z,) y, x order. It returns the image
 * `(... coils z y x)`, the sum over the blobs of
 * `coefficient * prod_d exp(-(r_d - center_d)^2 / (2 sigma_d^2)) / (sqrt(2 pi) sigma_d)`. Blobs are truncated at the
 * image boundary. The operator is not linear in centers and standard deviations and is differentiable in all inputs.
 */
export class GaussianSplatOp extends Operator<Parameters> {
  /**
   * Pixel coordinates relative to the central pixel `floor(n / 2)`, one tensor of shape `(n, 1)` per spatial axis in
   * (z,) y, x order.
   */
  readonly axes: Tensor[]

  /**
   * @param reconMatrix - Shape of the image. A singleton z dimension selects 2D blobs, whose centers and standard
   *   deviations have two components, y and x.
   */
  constructor(reconMatrix: SpatialDimension<number>) {
    super()
    const sizes = reconMatrix.zyx.slice(reconMatrix.z > 1 ? 0 : 1)
    this.axes = sizes.map((n) => arange(n).sub(Math.floor(n / 2)).unsqueeze(-1))
  }

  /**
   * Evaluate the sum of the Gaussians at the pixel centers.
   *
   * @param coefficients - Integrated intensity of each blob per coil, with shape `(... coils blobs)`.
   * @param centers - Centers of the blobs in pixels relative to the central pixel, with shape `(... ndim blobs)` in
   *   (z,) y, x order.
   * @param sigma - Standard deviations of the blobs in pixels along each axis, with shape `(... ndim blobs)`.
   * @returns The image with shape `(... coils z y x)`, with a singleton z dimension for 2D blobs.
   */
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
 * Uses the orthonormal scaling of `FourierOp` and returns k-space `(... coils k2 k1 k0)`: the sum over the blobs of
 * `coefficient * prod_d exp(-(omega_d sigma_d)^2 / 2 - i omega_d center_d) / sqrt(prod(sizes))` with
 * `omega_d = 2 pi k_d / size_d`. Unlike an FFT of sampled blobs, this model has no truncation at image boundaries and
 * no aliasing of narrow Gaussians.
 */
export class GaussianSplatKSpaceOp extends Operator<Parameters> {
  /**
   * Angular frequencies `2 pi k / size` in radians per pixel, one tensor of shape `(..., samples, 1)` per spatial axis
   * in (z,) y, x order.
   */
  readonly omega: Tensor[]
  /** Orthonormal scaling `1 / sqrt(prod(sizes))` of the encoding matrix. */
  readonly scale: number

  /**
   * @param encodingMatrix - Shape of the encoded k-space. A singleton z dimension selects 2D blobs; kz then has to be
   *   zero, which is not checked.
   * @param traj - Separable trajectory with kz, ky and kx along k2, k1 and k0, in grid units, i.e. cycles per field of
   *   view.
   * @throws If the trajectory is not separable in this way.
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

  /**
   * Evaluate the Fourier transform of the sum of the Gaussians at the trajectory.
   *
   * @param coefficients - Integrated intensity of each blob per coil, with shape `(... coils blobs)`.
   * @param centers - Centers of the blobs in pixels relative to the central pixel, with shape `(... ndim blobs)` in
   *   (z,) y, x order.
   * @param sigma - Standard deviations of the blobs in pixels along each axis, with shape `(... ndim blobs)`.
   * @returns Complex k-space data with shape `(... coils k2 k1 k0)`.
   */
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
