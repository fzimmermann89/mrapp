import { Tensor } from '../tensor/index.ts'
import { EinsumOp } from './EinsumOp.ts'

/**
 * Density compensation operator: element-wise multiplication of k-space data with density compensation factors (DCF).
 *
 * `forward` maps k-space data to density compensated k-space data of the broadcast shape of data and factors. The
 * adjoint multiplies with the complex conjugate factors.
 */
export class DensityCompensationOp extends EinsumOp {
  /**
   * @param dcf - The density compensation factors as a tensor, or an object such as `DcfData` that holds them in
   *   `data`. They have to broadcast with the k-space data `(*other, coils, k2, k1, k0)`.
   */
  constructor(dcf: Tensor | { data: Tensor }) {
    super(dcf instanceof Tensor ? dcf : dcf.data, '...,... -> ...')
  }

  /**
   * Element-wise square root `W` of the operator.
   *
   * For real, non-negative factors `W` is self-adjoint and `W^H W = W^2` is this operator, which is useful for
   * left-preconditioning of a data term. Negative factors are not rejected; they give NaN.
   *
   * @returns An operator of the same class with the square roots of the factors.
   */
  sqrt(): this {
    return new (this.constructor as new (dcf: Tensor) => this)(this.matrix.sqrt())
  }
}
