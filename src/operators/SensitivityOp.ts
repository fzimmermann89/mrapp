import { Tensor, mulConj } from '../tensor/index.ts'
import { LinearOperator } from './LinearOperator.ts'

/**
 * Multiplication of an image with coil sensitivity maps.
 *
 * The forward operator expands an image of shape `(*other, 1, z, y, x)` to the coil images
 * `(*other, coils, z, y, x)`; the adjoint combines coil images.
 */
export class SensitivityOp extends LinearOperator {
  readonly csm: Tensor

  /** `csm` are the coil sensitivity maps with shape `(*other, coils, z, y, x)`. */
  constructor(csm: Tensor | { data: Tensor }) {
    super()
    this.csm = csm instanceof Tensor ? csm : csm.data
  }

  forward(img: Tensor): Tensor {
    return this.csm.mul(img)
  }

  adjoint(img: Tensor): Tensor {
    return mulConj(img, this.csm).sum(-4, true)
  }
}
