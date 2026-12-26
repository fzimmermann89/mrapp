import type { Tensor } from '../tensor/index.ts'
import { padOrCrop } from '../utils/padOrCrop.ts'
import { LinearOperator } from './LinearOperator.ts'

/** Zero padding of the dimensions `dims` from `originalShape` to `paddedShape`. The adjoint crops. */
export class ZeroPadOp extends LinearOperator {
  readonly dims: readonly number[]
  readonly originalShape: readonly number[]
  readonly paddedShape: readonly number[]

  constructor(dims: readonly number[], originalShape: readonly number[], paddedShape: readonly number[]) {
    if (dims.length !== originalShape.length || dims.length !== paddedShape.length) {
      throw new Error('dims, originalShape and paddedShape have to be of same length')
    }
    super()
    this.dims = dims
    this.originalShape = originalShape
    this.paddedShape = paddedShape
  }

  forward(x: Tensor): Tensor {
    return padOrCrop(x, this.paddedShape, this.dims)
  }

  adjoint(y: Tensor): Tensor {
    return padOrCrop(y, this.originalShape, this.dims)
  }
}
