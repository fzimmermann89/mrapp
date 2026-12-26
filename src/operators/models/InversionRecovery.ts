import { sub, tensor } from '../../tensor/index.ts'
import type { Tensor, TensorLike } from '../../tensor/index.ts'
import { unsqueezeRight } from '../../utils/reshape.ts'
import { SignalModel } from '../SignalModel.ts'

/**
 * Inversion recovery signal model for T1 mapping.
 *
 * The signal is `S(ti) = m0 (1 - 2 exp(-ti / t1))` for the inversion times `ti`.
 */
export class InversionRecovery extends SignalModel<[m0: Tensor, t1: Tensor]> {
  /** Inversion times with shape `(time, ...)`, in the unit of `t1`. */
  readonly ti: Tensor

  /** @param ti - Inversion times with shape `(time, ...)`, in the unit of `t1`, usually s. */
  constructor(ti: TensorLike) {
    super()
    this.ti = tensor(ti)
  }

  /**
   * Apply the inversion recovery signal model `m0 (1 - 2 exp(-ti / t1))`.
   *
   * @param m0 - Equilibrium signal / proton density, with shape `(...)`, for example `(*other, coils, z, y, x)` or
   *   `(samples)`.
   * @param t1 - Longitudinal relaxation time T1 in the unit of `ti`, with shape `(...)`.
   * @returns The signal for each inversion time, with shape `(time, ...)`, for example `(time, *other, coils, z, y, x)`
   *   or `(time, samples)`.
   */
  forward(m0: Tensor, t1: Tensor): Tensor {
    const ndim = Math.max(m0.rank, t1.rank)
    const ti = unsqueezeRight(this.ti, ndim - this.ti.rank + 1)
    return m0.mul(sub(1, ti.div(t1).neg().exp().mul(2)))
  }
}
