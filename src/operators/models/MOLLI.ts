import { sub, tensor } from '../../tensor/index.ts'
import type { Tensor, TensorLike } from '../../tensor/index.ts'
import { unsqueezeRight } from '../../utils/reshape.ts'
import { SignalModel } from '../SignalModel.ts'

/**
 * Signal model for Modified Look-Locker inversion recovery (MOLLI).
 *
 * The model is `Mz(t) = a (1 - (1 + c) exp(-t / t1*))` with `t1* = t1 / c`. This is a small modification of the
 * original MOLLI signal model [MESS2004], `Mz(t) = a - b exp(-t / t1*)` with `t1 = t1* (b / a - 1)`: the parameter `c`
 * is `b / a - 1`.
 *
 * For a meaningful result choose positive `c`, `t` and `t1`.
 *
 * References:
 * - [MESS2004] Messroghli DR, Radjenovic A, Kozerke S, Higgins DM, Sivananthan MU, Ridgway JP (2004) Modified
 *   look-locker inversion recovery (MOLLI) for high-resolution T1 mapping of the heart. MRM, 52(1).
 *   https://doi.org/10.1002/mrm.20110
 */
export class MOLLI extends SignalModel<[a: Tensor, c: Tensor, t1: Tensor]> {
  /** Inversion times with shape `(time, ...)`, in the unit of `t1`. */
  readonly ti: Tensor

  /** @param ti - Inversion times with shape `(time, ...)`, in the unit of `t1`, usually s. */
  constructor(ti: TensorLike) {
    super()
    this.ti = tensor(ti)
  }

  /**
   * Apply the MOLLI signal model `S(ti) = a (1 - (1 + c) exp(-ti c / t1))`.
   *
   * @param a - Parameter `a` of the model, the signal after full recovery during the acquisition, with shape `(...)`,
   *   for example `(*other, coils, z, y, x)` or `(samples)`.
   * @param c - Parameter `c = b / a - 1` of the model, without unit, with shape `(...)`.
   * @param t1 - Longitudinal relaxation time T1 in the unit of `ti`, with shape `(...)`.
   * @returns The signal for each inversion time, with shape `(time, ...)`, for example `(time, *other, coils, z, y, x)`
   *   or `(time, samples)`.
   */
  forward(a: Tensor, c: Tensor, t1: Tensor): Tensor {
    const ndim = Math.max(a.rank, c.rank, t1.rank)
    const ti = unsqueezeRight(this.ti, ndim - this.ti.rank + 1)
    return a.mul(sub(1, c.add(1).mul(ti.neg().div(t1).mul(c).exp())))
  }
}
