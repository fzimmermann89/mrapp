import type { Tensor } from '../tensor/index.ts'
import { Operator } from './Operator.ts'

/**
 * Element-wise phase of the input tensors.
 *
 * The operator takes any number of tensors and returns as many. It is not linear.
 */
export class PhaseOp extends Operator<Tensor[], Tensor[]> {
  /**
   * Calculate the element-wise phase (angle) of each input tensor.
   *
   * @param x - One or more input tensors, real or complex.
   * @returns A list with one real tensor per input, each in the shape of its input. The phase is in radians.
   */
  forward(...x: Tensor[]): Tensor[] {
    return x.map((xi) => xi.angle())
  }
}
