import type { Tensor } from '../tensor/index.ts'
import { FiniteDifferenceOp } from './FiniteDifferenceOp.ts'
import { LinearOperator } from './LinearOperator.ts'
import { RearrangeOp } from './RearrangeOp.ts'

/**
 * Symmetrized gradient `E(v) = (grad v + (grad v)^T) / 2`, the symmetric part of the discrete gradient.
 *
 * The first dimension of the input indexes the components of a vector field and has size `dim.length`. Directional
 * finite differences are computed with `FiniteDifferenceOp` along `dim` and symmetrized over the first two dimensions,
 * `E(v)[i, j] = ((grad v)[i, j] + (grad v)[j, i]) / 2`. An input `(dim.length, *S)` gives
 * `(dim.length, dim.length, *S)`.
 */
export class SymmetrizedGradientOp extends LinearOperator {
  /** Number of finite difference directions, which is the number of components of the vector field. */
  private readonly nDim: number
  /** The symmetrization composed with the finite differences. */
  private readonly operator: LinearOperator

  /**
   * @param dim - Dimensions along which finite differences are computed. Dimension 0 indexes the components and must
   *   not be part of `dim`.
   * @param mode - Finite difference scheme: `'forward'`, `'backward'` or `'central'`.
   * @param padMode - Values beyond the boundary: zero (`'zeros'`) or periodic (`'circular'`).
   * @throws If `dim` contains 0.
   */
  constructor(dim: readonly number[], mode: 'central' | 'forward' | 'backward' = 'backward', padMode: 'zeros' | 'circular' = 'zeros') {
    super()
    if (dim.includes(0)) throw new Error('dim must not contain axis 0, which indexes vector components.')
    this.nDim = dim.length
    const finiteDifferenceOp = new FiniteDifferenceOp(dim, mode, padMode)
    const transposeOp = new RearrangeOp('sym_grad_dim grad_dim ... -> grad_dim sym_grad_dim ...')
    this.operator = transposeOp.add(1).rmul(0.5).compose(finiteDifferenceOp)
  }

  /**
   * Apply the symmetrized gradient.
   *
   * @param v - Vector field with shape `(dim.length, *S)`.
   * @returns The symmetrized gradient with shape `(dim.length, dim.length, *S)`.
   * @throws If the first dimension of `v` does not have size `dim.length`.
   */
  forward(v: Tensor): Tensor {
    if (v.shape[0] !== this.nDim) {
      throw new Error('First dimension of input tensor has to match the number of finite difference directions.')
    }
    return this.operator.forward(v)
  }

  /**
   * Apply the adjoint of the symmetrized gradient.
   *
   * @param w - Tensor with shape `(dim.length, dim.length, *S)`.
   * @returns Tensor with shape `(dim.length, *S)`.
   * @throws If the first two dimensions of `w` do not have size `dim.length`.
   */
  adjoint(w: Tensor): Tensor {
    if (w.shape[0] !== this.nDim || w.shape[1] !== this.nDim) {
      throw new Error('First two dimensions of input tensor must match the number of finite difference directions.')
    }
    return this.operator.adjoint(w)
  }
}
