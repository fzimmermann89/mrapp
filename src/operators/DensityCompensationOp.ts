import { Tensor } from '../tensor/index.ts'
import { EinsumOp } from './EinsumOp.ts'

/** Element-wise multiplication of k-space data with density compensation factors. */
export class DensityCompensationOp extends EinsumOp {
  /** `dcf` are the density compensation factors or data holding them. */
  constructor(dcf: Tensor | { data: Tensor }) {
    super(dcf instanceof Tensor ? dcf : dcf.data, '...,... -> ...')
  }

  /**
   * Element-wise square root `W` of the operator.
   *
   * For real, non-negative factors `W` is self-adjoint and `W^H W = W^2` is this operator, which is useful for
   * left-preconditioning of a data term. Negative factors give NaN.
   */
  sqrt(): this {
    return new (this.constructor as new (dcf: Tensor) => this)(this.matrix.sqrt())
  }
}
