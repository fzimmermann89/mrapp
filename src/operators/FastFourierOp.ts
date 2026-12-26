import { SpatialDimension } from '../data/SpatialDimension.ts'
import type { Tensor } from '../tensor/index.ts'
import { LinearOperator } from './LinearOperator.ts'
import { ZeroPadOp } from './ZeroPadOp.ts'

export interface FastFourierOpOptions {
  /** Dimensions along which the transform is applied, by default the last three (k2, k1, k0). */
  dims?: readonly number[]
  /**
   * Shape of the k-space data along `dims`. A `SpatialDimension` is allowed if all `dims` are in (-3, -2, -1);
   * only the entries of the dimensions in `dims` are used then.
   */
  encodingMatrix?: SpatialDimension | readonly number[]
  /** Shape of the image along `dims`. Has to be given together with `encodingMatrix`. */
  reconMatrix?: SpatialDimension | readonly number[]
}

/**
 * Centred, orthonormal fast Fourier transform from image space to Cartesian k-space.
 *
 * The image is zero padded or cropped from `reconMatrix` to `encodingMatrix` before the transform, if both are
 * given. The adjoint is the inverse transform followed by the opposite cropping or padding.
 */
export class FastFourierOp extends LinearOperator {
  readonly dims: readonly number[]
  readonly padOp: ZeroPadOp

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

  /** Transform from image space to k-space. */
  forward(x: Tensor): Tensor {
    const dims = [...this.dims]
    return this.padOp.forward(x).fft(dims, 'ortho', true)
  }

  /** Transform from k-space to image space. */
  adjoint(y: Tensor): Tensor {
    const dims = [...this.dims]
    return this.padOp.adjoint(y.ifft(dims, 'ortho', true))
  }
}
