import { tensor } from '../../tensor/index.ts'
import type { Tensor, TensorLike } from '../../tensor/index.ts'
import { unsqueezeRight } from '../../utils/reshape.ts'
import { SignalModel } from '../SignalModel.ts'

/** Mono-exponential decay `m0 exp(-decayTime / decayConstant)`, for example to model T2. */
export class MonoExponentialDecay extends SignalModel<[m0: Tensor, decayConstant: Tensor]> {
  readonly decayTime: Tensor

  /** `decayTime` are the time points at which the model is evaluated, with shape `(time, ...)`. */
  constructor(decayTime: TensorLike) {
    super()
    this.decayTime = tensor(decayTime)
  }

  /** Signal of shape `(time, ...)` for the equilibrium signal `m0` and the `decayConstant` of shape `(...)`. */
  forward(m0: Tensor, decayConstant: Tensor): Tensor {
    const ndim = Math.max(m0.rank, decayConstant.rank)
    const decayTime = unsqueezeRight(this.decayTime, ndim - this.decayTime.rank + 1)
    return m0.mul(decayTime.div(decayConstant).neg().exp())
  }
}
