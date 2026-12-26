import { sub, tensor } from '../../tensor/index.ts'
import type { Tensor, TensorLike } from '../../tensor/index.ts'
import { unsqueezeRight } from '../../utils/reshape.ts'
import { SignalModel } from '../SignalModel.ts'

/** Saturation recovery signal model `m0 (1 - exp(-saturationTime / t1))` for T1 mapping. */
export class SaturationRecovery extends SignalModel<[m0: Tensor, t1: Tensor]> {
  readonly saturationTime: Tensor

  /** `saturationTime` is the delay between saturation and acquisition with shape `(time, ...)`. */
  constructor(saturationTime: TensorLike) {
    super()
    this.saturationTime = tensor(saturationTime)
  }

  /** Signal of shape `(time, ...)` for the equilibrium signal `m0` and the relaxation time `t1` of shape `(...)`. */
  forward(m0: Tensor, t1: Tensor): Tensor {
    const ndim = Math.max(m0.rank, t1.rank)
    const saturationTime = unsqueezeRight(this.saturationTime, ndim - this.saturationTime.rank + 1)
    return m0.mul(sub(1, saturationTime.div(t1).neg().exp()))
  }
}
