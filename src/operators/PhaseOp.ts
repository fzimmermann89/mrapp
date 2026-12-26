import type { Tensor } from '../tensor/index.ts'
import { Operator } from './Operator.ts'

/** Element-wise phase in radians of the input tensors, which may be real or complex. */
export class PhaseOp extends Operator<Tensor[], Tensor[]> {
  forward(...x: Tensor[]): Tensor[] {
    return x.map((xi) => xi.angle())
  }
}
