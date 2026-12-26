import { Tensor, mulConj } from '../tensor/index.ts'
import { LinearOperator } from './LinearOperator.ts'

/**
 * Sensitivity operator: multiplication of an image with coil sensitivity maps.
 *
 * The forward operator expands an image of shape `(*other, 1, z, y, x)` to the coil images `(*other, coils, z, y, x)`
 * according to the coil sensitivity maps; the adjoint reduces coil images to a single image.
 */
export class SensitivityOp extends LinearOperator {
  /** The coil sensitivity maps with shape `(*other, coils, z, y, x)`. */
  readonly csm: Tensor

  /**
   * @param csm - The coil sensitivity maps with shape `(*other, coils, z, y, x)` as a tensor, or an object such as
   *   `CsmData` that holds them in `data`.
   */
  constructor(csm: Tensor | { data: Tensor }) {
    super()
    this.csm = csm instanceof Tensor ? csm : csm.data
  }

  /**
   * Apply the coil sensitivity maps to expand the coil dimension.
   *
   * Multiplies the image, a single coil image or a combined image, with the coil sensitivity maps.
   *
   * @param img - Image data with shape `(*other, 1, z, y, x)`.
   * @returns Multi-coil image data with shape `(*other, coils, z, y, x)`.
   */
  forward(img: Tensor): Tensor {
    return this.csm.mul(img)
  }

  /**
   * Apply the adjoint sensitivity mapping to reduce the coil dimension.
   *
   * Multiplies the multi-coil image data with the complex conjugate of the coil sensitivity maps and sums along the
   * coil dimension, which is a coil combination.
   *
   * @param img - Multi-coil image data with shape `(*other, coils, z, y, x)`.
   * @returns Combined image data with shape `(*other, 1, z, y, x)`.
   */
  adjoint(img: Tensor): Tensor {
    return mulConj(img, this.csm).sum(-4, true)
  }
}
