import { einsum } from '../tensor/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { LinearOperator } from './LinearOperator.ts'

/**
 * Sum products in Einstein notation, `A_{indices_A} x^{indices_x} = y_{indices_y}`.
 *
 * The rule names the axes of the matrix, the input and the output, separated by spaces, e.g. the default
 * `'... i j, ... j -> ... i'` for a batch of matrix-vector products. Other examples are `'i j, ... j -> ... i'`
 * for one matrix applied to a batch of vectors and `'... i j, j -> ... i'` for a batch of matrices applied to
 * one vector. Mixed dtypes are promoted.
 */
export class EinsumOp extends LinearOperator {
  readonly matrix: Tensor
  readonly forwardPattern: string
  /** The rule with input and output indices swapped. */
  readonly adjointPattern: string

  constructor(matrix: Tensor, einsumRule = '... i j, ... j -> ... i') {
    super()
    const match = einsumRule.match(/(.+),(.+)->(.+)/)
    if (!match) throw new Error(`Einsum pattern should match (.+),(.+)->(.+) but got ${einsumRule}.`)
    const [, indicesMatrix, indicesInput, indicesOutput] = match
    this.adjointPattern = `${indicesMatrix},${indicesOutput}->${indicesInput}`
    this.forwardPattern = einsumRule
    this.matrix = matrix
  }

  /** Sum product of the matrix with `x`. */
  forward(x: Tensor): Tensor {
    return einsum(this.forwardPattern, this.matrix, x)
  }

  /** Sum product of the conjugate matrix with `y`. */
  adjoint(y: Tensor): Tensor {
    return einsum(this.adjointPattern, this.matrix.conj(), y)
  }
}
