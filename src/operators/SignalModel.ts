import type { Tensor } from '../tensor/index.ts'
import { Operator } from './Operator.ts'

/** Signal model: an operator mapping parameter tensors to one signal tensor. */
export abstract class SignalModel<In extends Tensor[] = Tensor[]> extends Operator<In> {}
