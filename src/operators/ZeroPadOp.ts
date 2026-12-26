import type { Tensor } from '../tensor/index.ts'
import { padOrCrop } from '../utils/padOrCrop.ts'
import { LinearOperator } from './LinearOperator.ts'

/**
 * Zero padding or cropping of selected dimensions.
 *
 * The forward pads with zeros where `paddedShape` is larger than `originalShape` and crops where it is smaller. The
 * adjoint does the opposite. Padding and cropping are centred, in the convention of a centred Fourier transform.
 */
export class ZeroPadOp extends LinearOperator {
  /** Dimensions along which the padding is applied. */
  readonly dims: readonly number[]
  /** Shape of the original data along `dims`. */
  readonly originalShape: readonly number[]
  /** Shape of the padded data along `dims`. */
  readonly paddedShape: readonly number[]

  /**
   * @param dims - Dimensions along which the padding is applied.
   * @param originalShape - Shape of the original data along `dims`, with the same length as `dims`.
   * @param paddedShape - Shape of the padded data along `dims`, with the same length as `dims`.
   * @throws If the three lists differ in length.
   */
  constructor(dims: readonly number[], originalShape: readonly number[], paddedShape: readonly number[]) {
    if (dims.length !== originalShape.length || dims.length !== paddedShape.length) {
      throw new Error('dims, originalShape and paddedShape have to be of same length')
    }
    super()
    this.dims = dims
    this.originalShape = originalShape
    this.paddedShape = paddedShape
  }

  /**
   * Apply the zero padding or cropping.
   *
   * @param x - Input tensor. Its shape along `dims` should match `originalShape`.
   * @returns The padded or cropped tensor with `paddedShape` along `dims`.
   */
  forward(x: Tensor): Tensor {
    return padOrCrop(x, this.paddedShape, this.dims)
  }

  /**
   * Apply the adjoint: cropping where the forward pads and zero padding where it crops.
   *
   * @param y - Input tensor. Its shape along `dims` should match `paddedShape`.
   * @returns The cropped or padded tensor with `originalShape` along `dims`.
   */
  adjoint(y: Tensor): Tensor {
    return padOrCrop(y, this.originalShape, this.dims)
  }
}
