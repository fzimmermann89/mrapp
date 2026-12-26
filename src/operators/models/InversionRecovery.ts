import { sub, tensor } from '../../tensor/index.ts'
import type { Tensor, TensorLike } from '../../tensor/index.ts'
import { unsqueezeRight } from '../../utils/reshape.ts'
import { SignalModel } from '../SignalModel.ts'

/** Inversion recovery signal model `m0 (1 - 2 exp(-ti / t1))` for T1 mapping. */
export class InversionRecovery extends SignalModel<[m0: Tensor, t1: Tensor]> {
  readonly ti: Tensor

  /** `ti` are the inversion times with shape `(time, ...)`. */
  constructor(ti: TensorLike) {
    super()
    this.ti = tensor(ti)
  }

  /** Signal of shape `(time, ...)` for the equilibrium signal `m0` and the relaxation time `t1` of shape `(...)`. */
  forward(m0: Tensor, t1: Tensor): Tensor {
    const ndim = Math.max(m0.rank, t1.rank)
    const ti = unsqueezeRight(this.ti, ndim - this.ti.rank + 1)
    return m0.mul(sub(1, ti.div(t1).neg().exp().mul(2)))
  }
}
