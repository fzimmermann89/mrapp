import type { Tensor } from '../tensor/index.ts'
import { Operator } from './Operator.ts'

/**
 * Base class of signal models: operators that map quantitative parameter tensors, such as `m0` and `t1`, to one signal
 * tensor.
 *
 * The type parameter `In` lists the parameter tensors. `forward` returns the signal as one tensor, usually with the
 * dimension of the acquisitions (time points, flip angles, ...) in front of the broadcast shape of the parameters.
 */
export abstract class SignalModel<In extends Tensor[] = Tensor[]> extends Operator<In> {}
