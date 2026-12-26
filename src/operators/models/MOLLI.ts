import { sub, tensor } from '../../tensor/index.ts'
import type { Tensor, TensorLike } from '../../tensor/index.ts'
import { unsqueezeRight } from '../../utils/reshape.ts'
import { SignalModel } from '../SignalModel.ts'

/**
 * Modified Look-Locker inversion recovery (MOLLI) signal model `a (1 - (1 + c) exp(-ti c / t1))`.
 *
 * This is the original model `a - b exp(-ti / t1*)` with `t1* = t1 / (b / a - 1)` and `c = b / a`.
 */
export class MOLLI extends SignalModel<[a: Tensor, c: Tensor, t1: Tensor]> {
  readonly ti: Tensor

  /** `ti` are the inversion times with shape `(time, ...)`. */
  constructor(ti: TensorLike) {
    super()
    this.ti = tensor(ti)
  }

  /** Signal of shape `(time, ...)` for the parameters `a`, `c = b / a` and the relaxation time `t1` of shape `(...)`. */
  forward(a: Tensor, c: Tensor, t1: Tensor): Tensor {
    const ndim = Math.max(a.rank, c.rank, t1.rank)
    const ti = unsqueezeRight(this.ti, ndim - this.ti.rank + 1)
    return a.mul(sub(1, c.add(1).mul(ti.neg().div(t1).mul(c).exp())))
  }
}
