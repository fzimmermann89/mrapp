import { tensor } from '../../tensor/index.ts'
import type { Tensor, TensorLike } from '../../tensor/index.ts'
import { unsqueezeRight } from '../../utils/reshape.ts'
import { SignalModel } from '../SignalModel.ts'

/**
 * Signal model for a mono-exponential decay, for example to model T2.
 *
 * The signal is `S(t) = m0 exp(-t / T)` for the decay times `t` and the decay constant `T`.
 */
export class MonoExponentialDecay extends SignalModel<[m0: Tensor, decayConstant: Tensor]> {
  /** Time points at which the model is evaluated, with shape `(time, ...)`. */
  readonly decayTime: Tensor

  /**
   * @param decayTime - Time points at which the model is evaluated, with shape `(time, ...)`, in the unit of the decay
   *   constant, usually s.
   */
  constructor(decayTime: TensorLike) {
    super()
    this.decayTime = tensor(decayTime)
  }

  /**
   * Apply the mono-exponential decay signal model `m0 exp(-decayTime / decayConstant)`.
   *
   * @param m0 - Equilibrium signal / proton density, with shape `(...)`, for example `(*other, coils, z, y, x)` or
   *   `(samples)`.
   * @param decayConstant - Exponential decay constant (e.g. T2, T2* or T1rho) in the unit of `decayTime`, with shape
   *   `(...)`.
   * @returns The signal for each decay time, with shape `(time, ...)`, for example `(time, *other, coils, z, y, x)` or
   *   `(time, samples)`.
   */
  forward(m0: Tensor, decayConstant: Tensor): Tensor {
    const ndim = Math.max(m0.rank, decayConstant.rank)
    const decayTime = unsqueezeRight(this.decayTime, ndim - this.decayTime.rank + 1)
    return m0.mul(decayTime.div(decayConstant).neg().exp())
  }
}
