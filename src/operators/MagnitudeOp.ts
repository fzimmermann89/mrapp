import type { Tensor } from '../tensor/index.ts'
import { Operator } from './Operator.ts'

/** Element-wise magnitude of the input tensors. */
export class MagnitudeOp extends Operator<Tensor[], Tensor[]> {
  forward(...x: Tensor[]): Tensor[] {
    return x.map((xi) => xi.abs())
  }
}
