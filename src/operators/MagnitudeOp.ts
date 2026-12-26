import type { Tensor } from '../tensor/index.ts'
import { Operator } from './Operator.ts'

/**
 * Element-wise magnitude of the input tensors.
 *
 * The operator takes any number of tensors and returns as many. It is not linear.
 */
export class MagnitudeOp extends Operator<Tensor[], Tensor[]> {
  /**
   * Calculate the element-wise magnitude (absolute value) of each input tensor.
   *
   * @param x - One or more input tensors, real or complex.
   * @returns A list with one real tensor per input, each in the shape of its input.
   */
  forward(...x: Tensor[]): Tensor[] {
    return x.map((xi) => xi.abs())
  }
}
