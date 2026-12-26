import { sub, tensor } from '../../tensor/index.ts'
import type { Tensor, TensorLike } from '../../tensor/index.ts'
import { unsqueezeRight } from '../../utils/reshape.ts'
import { SignalModel } from '../SignalModel.ts'

/**
 * Saturation recovery signal model for T1 mapping.
 *
 * The signal is `S(tSat) = m0 (1 - exp(-tSat / t1))` for the saturation times `tSat`.
 */
export class SaturationRecovery extends SignalModel<[m0: Tensor, t1: Tensor]> {
  /** Delay between saturation and acquisition, with shape `(time, ...)`. */
  readonly saturationTime: Tensor

  /**
   * @param saturationTime - Delay between saturation and acquisition with shape `(time, ...)`, in the unit of `t1`,
   *   usually s.
   */
  constructor(saturationTime: TensorLike) {
    super()
    this.saturationTime = tensor(saturationTime)
  }

  /**
   * Apply the saturation recovery signal model `m0 (1 - exp(-saturationTime / t1))`.
   *
   * @param m0 - Equilibrium signal / proton density, with shape `(...)`, for example `(*other, coils, z, y, x)` or
   *   `(samples)`.
   * @param t1 - Longitudinal relaxation time T1 in the unit of `saturationTime`, with shape `(...)`.
   * @returns The signal for each saturation time, with shape `(time, ...)`, for example
   *   `(time, *other, coils, z, y, x)` or `(time, samples)`.
   */
  forward(m0: Tensor, t1: Tensor): Tensor {
    const ndim = Math.max(m0.rank, t1.rank)
    const saturationTime = unsqueezeRight(this.saturationTime, ndim - this.saturationTime.rank + 1)
    return m0.mul(sub(1, saturationTime.div(t1).neg().exp()))
  }
}
