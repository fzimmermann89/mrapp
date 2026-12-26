import { einsum } from '../tensor/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { LinearOperator } from './LinearOperator.ts'

/**
 * Linear operator that implements sum products in Einstein notation, `A_{indices_A} x^{indices_x} = y_{indices_y}`.
 *
 * The rule names the axes of the matrix `A`, the input `x` and the output `y`. The names are separated by spaces
 * (einops convention). The operator implements tensor contractions such as the different matrix-vector or matrix-matrix
 * products `A x`, depending on the rule and the shapes of `A` and `x`. Examples are:
 * - one matrix `A` applied to a batch of vectors `x = [x_1, ..., x_N]`, i.e.
 *   `diag(A, ..., A) [x_1, ..., x_N]^T = [A x_1, ..., A x_N]^T`, by the rule `'i j, ... j -> ... i'`;
 * - a batch of matrices `A_1, ..., A_N` applied to one vector `x`, i.e. `diag(A_1, ..., A_N) [x, ..., x]^T`, by the
 *   rule `'... i j, j -> ... i'`;
 * - a batch of matrices applied to a batch of vectors, i.e. `diag(A_1, ..., A_N) [x_1, ..., x_N]^T`, by the rule
 *   `'... i j, ... j -> ... i'`. This is the default.
 *
 * Mixed dtypes of matrix and input are promoted.
 */
export class EinsumOp extends LinearOperator {
  /** The matrix `A`, the first factor of the sum product. */
  readonly matrix: Tensor
  /** The rule of the forward. */
  readonly forwardPattern: string
  /** The rule with input and output indices swapped. */
  readonly adjointPattern: string

  /**
   * @param matrix - The matrix `A` used as the first factor of the sum product `A x`.
   * @param einsumRule - Einstein summation rule of the forward in the form `'indices_A, indices_x -> indices_y'`.
   * @throws If the rule does not have this form.
   */
  constructor(matrix: Tensor, einsumRule = '... i j, ... j -> ... i') {
    super()
    const match = einsumRule.match(/(.+),(.+)->(.+)/)
    if (!match) throw new Error(`Einsum pattern should match (.+),(.+)->(.+) but got ${einsumRule}.`)
    const [, indicesMatrix, indicesInput, indicesOutput] = match
    this.adjointPattern = `${indicesMatrix},${indicesOutput}->${indicesInput}`
    this.forwardPattern = einsumRule
    this.matrix = matrix
  }

  /**
   * Apply the sum product of the matrix with `x` according to the rule.
   *
   * @param x - Input tensor with the axes `indices_x` of the rule.
   * @returns The sum product, with the axes `indices_y`.
   */
  forward(x: Tensor): Tensor {
    return einsum(this.forwardPattern, this.matrix, x)
  }

  /**
   * Apply the sum product of the complex conjugate matrix with `y`, i.e. multiply with the Hermitian adjoint of `A`.
   *
   * @param y - Tensor with the axes `indices_y` of the rule.
   * @returns The adjoint sum product, with the axes `indices_x`. Axes that only `x` has in a batch of size one are not
   *   expanded again.
   */
  adjoint(y: Tensor): Tensor {
    return einsum(this.adjointPattern, this.matrix.conj(), y)
  }
}
