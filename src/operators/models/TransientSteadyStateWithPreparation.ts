import { div, sub, tensor } from '../../tensor/index.ts'
import type { Tensor, TensorLike } from '../../tensor/index.ts'
import { unsqueezeRight } from '../../utils/reshape.ts'
import { SignalModel } from '../SignalModel.ts'

/**
 * Longitudinal magnetisation during a continuous spoiled acquisition after a preparation pulse.
 *
 * The preparation scales the equilibrium magnetisation by `m0ScalingPreparation` (-1 for an inversion). It then
 * relaxes with `t1` for `delayAfterPreparation` to `mInit`. During the acquisition the signal is
 * `m0* + (mInit - m0*) exp(-t / t1*)` with `1 / t1* = 1 / t1 - ln(cos(flipAngle)) / repetitionTime` and
 * `m0* = m0 t1* / t1`. Assumes perfect spoiling and a repetition time much shorter than `t1` and `t1*`
 * (Deichmann and Haase 1992, Look and Locker 1970).
 */
export class TransientSteadyStateWithPreparation extends SignalModel<[m0: Tensor, t1: Tensor, flipAngle: Tensor]> {
  readonly samplingTime: Tensor
  readonly repetitionTime: Tensor
  readonly m0ScalingPreparation: Tensor
  readonly delayAfterPreparation: Tensor

  /**
   * `samplingTime` are the time points of the acquisition with shape `(time, ...)`, where 0 is the first
   * data point after preparation and delay. `repetitionTime`, `m0ScalingPreparation` and
   * `delayAfterPreparation` may vary per voxel and broadcast from the left with the parameters.
   */
  constructor(
    samplingTime: TensorLike,
    repetitionTime: TensorLike,
    options: { m0ScalingPreparation?: TensorLike; delayAfterPreparation?: TensorLike } = {},
  ) {
    super()
    this.samplingTime = tensor(samplingTime)
    this.repetitionTime = tensor(repetitionTime)
    this.m0ScalingPreparation = tensor(options.m0ScalingPreparation ?? 1)
    this.delayAfterPreparation = tensor(options.delayAfterPreparation ?? 0)
  }

  /**
   * Signal of shape `(time, ...)` for the equilibrium signal `m0`, the relaxation time `t1` and the
   * `flipAngle` of the acquisition in radians, all of shape `(...)`.
   */
  forward(m0: Tensor, t1: Tensor, flipAngle: Tensor): Tensor {
    const ndim = Math.max(m0.rank, t1.rank, flipAngle.rank)
    const repetitionTime = unsqueezeRight(this.repetitionTime, ndim - this.repetitionTime.rank)
    const m0ScalingPreparation = unsqueezeRight(this.m0ScalingPreparation, ndim - this.m0ScalingPreparation.rank)
    const delayAfterPreparation = unsqueezeRight(this.delayAfterPreparation, ndim - this.delayAfterPreparation.rank)
    const samplingTime = unsqueezeRight(this.samplingTime, ndim - this.samplingTime.rank + 1)
    const prepared = m0.mul(m0ScalingPreparation)
    const mStart = m0.add(prepared.sub(m0).mul(delayAfterPreparation.div(t1).neg().exp()))
    const lnCosTr = flipAngle.cos().log().div(repetitionTime)
    const r1Star = div(1, t1).sub(lnCosTr)
    const m0Star = m0.div(sub(1, t1.mul(lnCosTr)))
    return m0Star.add(mStart.sub(m0Star).mul(samplingTime.neg().mul(r1Star).exp()))
  }
}
