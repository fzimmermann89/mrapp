import { SpatialDimension } from '../data/SpatialDimension.ts'
import type { Tensor } from '../tensor/index.ts'
import { LinearOperator } from './LinearOperator.ts'
import { ZeroPadOp } from './ZeroPadOp.ts'

/** Options of `FastFourierOp`. */
export interface FastFourierOpOptions {
  /**
   * Dimensions along which the transform is applied, by default the last three, which are `(k2, k1, k0)` of k-space
   * data and `(z, y, x)` of image data.
   */
  dims?: readonly number[]
  /**
   * Shape of the k-space data along `dims`. Has to be given together with `reconMatrix`; if both are left out, nothing
   * is padded or cropped. A `SpatialDimension` describing the k-space shape in `(k2, k1, k0)` is allowed if all `dims`
   * are in (-3, -2, -1); only the entries of the dimensions in `dims` are used then. Otherwise a list of the same
   * length as `dims`.
   */
  encodingMatrix?: SpatialDimension | readonly number[]
  /**
   * Shape of the image along `dims`. Has to be given together with `encodingMatrix`. A `SpatialDimension` describing
   * the image shape in `(z, y, x)` is allowed if all `dims` are in (-3, -2, -1); otherwise a list of the same length as
   * `dims`.
   */
  reconMatrix?: SpatialDimension | readonly number[]
}

/**
 * Fast Fourier operator: centred, orthonormal fast Fourier transform from image space to Cartesian k-space.
 *
 * Applies the transform along the selected dimensions, with zero padding or cropping along these dimensions: if
 * `reconMatrix` and `encodingMatrix` are given, the image is padded or cropped from `reconMatrix` to `encodingMatrix`
 * before the transform. The adjoint is the inverse transform followed by the opposite cropping or padding.
 *
 * The normalization is `'ortho'`, i.e. the normalization constant is split between forward and adjoint [FFT]. Inputs
 * and outputs of forward and adjoint have the zero frequency in the centre of the data.
 *
 * See `FourierOp` for a Fourier operator that sorts the k-space data according to a trajectory.
 *
 * References:
 * - [FFT] https://numpy.org/doc/stable/reference/routines.fft.html
 */
export class FastFourierOp extends LinearOperator {
  /** Dimensions along which the transform is applied. */
  readonly dims: readonly number[]
  /** Padding or cropping from the shape of the image to the shape of k-space; does nothing if no shapes were given. */
  readonly padOp: ZeroPadOp

  /**
   * @param options - Dimensions of the transform and the shapes of image and k-space.
   * @throws If only one of `encodingMatrix` and `reconMatrix` is given, or if one is a `SpatialDimension` and `dims`
   *   has entries outside (-3, -2, -1).
   */
  constructor(options: FastFourierOpOptions = {}) {
    super()
    const { dims = [-3, -2, -1], encodingMatrix, reconMatrix } = options
    this.dims = dims
    if ((encodingMatrix === undefined) !== (reconMatrix === undefined)) {
      throw new Error('Either both or none of encodingMatrix and reconMatrix have to be set')
    }
    const along = (matrix: SpatialDimension | readonly number[]): readonly number[] => {
      if (!(matrix instanceof SpatialDimension)) return matrix
      if (!dims.every((d) => d >= -3 && d < 0)) {
        throw new Error(`A SpatialDimension can only be used if each value in dims is in (-3, -2, -1), got [${dims}]`)
      }
      return dims.map((d) => matrix.zyx.at(d)!)
    }
    if (encodingMatrix && reconMatrix) this.padOp = new ZeroPadOp(dims, along(reconMatrix), along(encodingMatrix))
    else this.padOp = new ZeroPadOp([], [], [])
  }

  /**
   * Apply the fast Fourier transform from image space to k-space.
   *
   * @param x - Image data on a Cartesian grid, with the shape `reconMatrix` along `dims` if it was given.
   * @returns The transform of `x`, with the shape `encodingMatrix` along `dims` if it was given.
   */
  forward(x: Tensor): Tensor {
    const dims = [...this.dims]
    return this.padOp.forward(x).fft(dims, 'ortho', true)
  }

  /**
   * Apply the inverse fast Fourier transform from k-space to image space.
   *
   * @param y - k-space data on a Cartesian grid, with the shape `encodingMatrix` along `dims` if it was given.
   * @returns The inverse transform of `y`, with the shape `reconMatrix` along `dims` if it was given.
   */
  adjoint(y: Tensor): Tensor {
    const dims = [...this.dims]
    return this.padOp.adjoint(y.ifft(dims, 'ortho', true))
  }
}
