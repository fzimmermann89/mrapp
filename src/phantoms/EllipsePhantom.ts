/** Numerical phantom with ellipses. */
import { KData } from '../data/KData.ts'
import { KHeader } from '../data/KHeader.ts'
import type { KTrajectory } from '../data/KTrajectory.ts'
import { SpatialDimension } from '../data/SpatialDimension.ts'
import type { Tensor } from '../tensor/index.ts'
import { arange, broadcastShapes, item, polar, tidy, zeros } from '../tensor/index.ts'
import { besselJ1 } from './besselJ1.ts'

/** Parameters of an ellipse. Centre and radii are relative to the field of view, which spans [-0.5, 0.5). */
export interface EllipseParameters {
  /** Center of the ellipse in x direction. */
  centerX: number
  /** Center of the ellipse in y direction. */
  centerY: number
  /** Radius (half axis) in x direction. */
  radiusX: number
  /** Radius (half axis) in y direction. */
  radiusY: number
  /** Intensity of the ellipse, which is added to that of overlapping ellipses. */
  intensity: number
}

/**
 * Numerical phantom as the sum of different ellipses.
 *
 * The phantom has an analytic k-space representation, so k-space data can be calculated for any trajectory
 * without discretization errors.
 */
export class EllipsePhantom {
  /** The ellipses of the phantom. */
  ellipses: EllipseParameters[]

  /**
   * @param ellipses - Ellipses defined by their center, radii and intensity. Default: three ellipses with
   *   different parameters.
   */
  constructor(ellipses?: readonly EllipseParameters[]) {
    this.ellipses = [
      { centerX: 0.2, centerY: 0.2, radiusX: 0.1, radiusY: 0.25, intensity: 1 },
      { centerX: 0.1, centerY: -0.1, radiusX: 0.3, radiusY: 0.1, intensity: 2 },
      { centerX: -0.2, centerY: 0.2, radiusX: 0.18, radiusY: 0.25, intensity: 4 },
    ]
    if (ellipses) this.ellipses = [...ellipses]
  }

  /**
   * 2D analytic k-space data at the k-space locations `ky` (phase encoding) and `kx` (frequency encoding).
   *
   * For a corresponding image with 256 x 256 voxels, the locations should be within [-128, 127]. `ky` and `kx`
   * have to broadcast; the result has the broadcast shape.
   *
   * The Fourier representation of ellipses is described analytically by Bessel functions, see Koay C, Sarlls J,
   * Oezarslan E (2007) Three-dimensional analytical magnetic resonance imaging phantom in the Fourier domain.
   * MRM 58(2) https://doi.org/10.1002/mrm.21292
   *
   * @param ky - k-space locations in ky (phase encoding direction).
   * @param kx - k-space locations in kx (frequency encoding direction).
   * @returns Complex k-space data of the broadcasted shape of `ky` and `kx`.
   */
  kspace(ky: Tensor, kx: Tensor): Tensor {
    const shape = broadcastShapes(kx.shape, ky.shape)
    return tidy(() => {
      let kdata = zeros(shape, 'complex64')
      for (const ellipse of this.ellipses) {
        const radii = kx.square().mul((ellipse.radiusX * 2) ** 2).add(ky.square().mul((ellipse.radiusY * 2) ** 2))
        const arg = radii.cast('float32').sqrt().clamp(1e-6)
        const cdata = besselJ1(arg.mul(Math.PI)).div(arg).mul(2 * 2 * ellipse.radiusX * ellipse.radiusY * 0.5)
        const phase = kx.mul(ellipse.centerX).add(ky.mul(ellipse.centerY)).mul(-2 * Math.PI)
        kdata = kdata.add(polar(cdata.mul(ellipse.intensity), phase))
      }
      return kdata
    })
  }

  /**
   * Image representation of the phantom with `imageDimensions` voxels.
   *
   * This is a 2D simulation: the result has the shape `(1, 1, 1, imageDimensions.y, imageDimensions.x)`. A voxel
   * has the sum of the intensities of the ellipses its center lies in.
   *
   * @param imageDimensions - Number of voxels in the image, of which `x` and `y` are used.
   * @returns Complex image of shape `(1, 1, 1, imageDimensions.y, imageDimensions.x)`.
   */
  imageSpace(imageDimensions: SpatialDimension<number>): Tensor {
    const [ny, nx] = [imageDimensions.y, imageDimensions.x]
    return tidy(() => {
      const ix = arange(nx).sub(nx >> 1).div(nx)
      const iy = arange(ny).sub(ny >> 1).div(ny).reshape([ny, 1])
      let idata = zeros([ny, nx], 'complex64')
      for (const ellipse of this.ellipses) {
        const distanceX = ix.sub(ellipse.centerX).square().div(ellipse.radiusX ** 2)
        const distanceY = iy.sub(ellipse.centerY).square().div(ellipse.radiusY ** 2)
        const inEllipse = distanceX.add(distanceY).le(1)
        idata = idata.add(inEllipse.cast('complex64').mul(ellipse.intensity))
      }
      return idata.reshape([1, 1, 1, ny, nx])
    })
  }

  /**
   * k-space data of the phantom for a 2D trajectory, with header and trajectory.
   *
   * Fields of view are 1 m in plane and 0.01 m through plane; encoding and recon matrix are `encodingMatrix`. The
   * data are scaled by the square root of the number of encoded points, as an orthonormal FFT of the image.
   * Reads values back.
   *
   * @param trajectory - k-space locations, with `kz` zero.
   * @param encodingMatrix - Encoding matrix, also used as reconstruction matrix.
   * @returns Single coil k-space data with the shape of the trajectory.
   * @throws If `kz` of the trajectory is not zero.
   */
  async kdata(trajectory: KTrajectory, encodingMatrix: SpatialDimension<number>): Promise<KData> {
    if (await item(() => trajectory.kz.ne(0).any())) throw new Error('Only 2D k-space data is supported')
    const [reconFov, encodingFov] = [new SpatialDimension(0.01, 1, 1), new SpatialDimension(0.01, 1, 1)]
    const header = new KHeader({ reconFov, encodingFov, encodingMatrix, reconMatrix: encodingMatrix })
    // Scaling by sqrt(number of points) gives the correct scaling after an FFT with normalization "ortho"
    const data = tidy(() => this.kspace(trajectory.ky, trajectory.kx).mul(Math.sqrt(encodingMatrix.y * encodingMatrix.x)))
    return new KData(header, data, trajectory)
  }
}
