import { div, sub, tensor } from '../../tensor/index.ts'
import type { Tensor, TensorLike } from '../../tensor/index.ts'
import { unsqueezeRight } from '../../utils/reshape.ts'
import { SignalModel } from '../SignalModel.ts'

/**
 * Signal model for the transient steady state: the longitudinal magnetisation during a continuous spoiled acquisition
 * after a preparation pulse.
 *
 * The effect of the preparation pulse is a scaling of the equilibrium magnetisation. A delay after the preparation can
 * be defined, during which T1 relaxation towards M0 occurs. The acquisition starts after this delay. Perfect spoiling
 * is assumed, so T2 effects are not part of the model, and the repetition time has to be much shorter than `t1` and
 * `t1*` [DEI1992] [LOO1970].
 *
 * A continuous acquisition after an inversion pulse, for example, has three parts:
 * - The 180° pulse inverts the equilibrium magnetisation `m0` to `-m0`, which is described by
 *   `m0ScalingPreparation = -1`.
 * - Commonly a strong spoiler gradient follows, to compensate for an imperfect inversion. During this time the
 *   magnetisation is `Mz(t) = m0 + (s m0 - m0) exp(-t / t1)` with the scaling `s`.
 * - During the acquisition the magnetisation is `Mz(t) = m0* + (mInit - m0*) exp(-t / t1*)` with the initial
 *   magnetisation `mInit = m0 + (s m0 - m0) exp(-delayAfterPreparation / t1)`, the effective relaxation time
 *   `1 / t1* = 1 / t1 - ln(cos(flipAngle)) / repetitionTime` and the steady state magnetisation `m0* = m0 t1* / t1`.
 *
 * References:
 * - [DEI1992] Deichmann R, Haase A (1992) Quantification of T1 values by SNAPSHOT-FLASH NMR imaging. J. Magn. Reson.
 *   612 http://doi.org/10.1016/0022-2364(92)90347-A
 * - [LOO1970] Look D, Locker R (1970) Time Saving in Measurement of NMR and EPR Relaxation Times. Rev. Sci. Instrum 41
 *   https://doi.org/10.1063/1.1684482
 */
export class TransientSteadyStateWithPreparation extends SignalModel<[m0: Tensor, t1: Tensor, flipAngle: Tensor]> {
  /** Time points of the acquisition with shape `(time, ...)`, where 0 is the first data point. */
  readonly samplingTime: Tensor
  /** Repetition time of the acquisition. */
  readonly repetitionTime: Tensor
  /** Scaling of the equilibrium magnetisation by the preparation pulse. */
  readonly m0ScalingPreparation: Tensor
  /** Time between the preparation pulse and the start of the acquisition. */
  readonly delayAfterPreparation: Tensor

  /**
   * `repetitionTime`, `m0ScalingPreparation` and `delayAfterPreparation` may vary per voxel and broadcast from the left
   * with the parameters. All times are in the unit of `t1`, usually s.
   *
   * @param samplingTime - Time points at which the model is evaluated, with shape `(time, ...)`. 0 is the first
   *   acquired data point after the preparation pulse and the spoiler gradients. To account for the T1 relaxation
   *   between preparation and start of the acquisition, set `delayAfterPreparation`.
   * @param repetitionTime - Repetition time.
   * @param options.m0ScalingPreparation - Scaling of the equilibrium magnetisation due to the preparation pulse before
   *   the acquisition, e.g. -1 for an inversion. 1 by default.
   * @param options.delayAfterPreparation - Time between the preparation pulse and the start of the acquisition, during
   *   which standard longitudinal relaxation occurs. 0 by default.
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
   * Apply the transient steady state signal model `Mz(t) = m0* + (mInit - m0*) exp(-t / t1*)`.
   *
   * `mInit` is the magnetisation after preparation and delay, `m0*` the effective steady state magnetisation and `t1*`
   * the effective T1 during the continuous acquisition.
   *
   * @param m0 - Equilibrium signal / proton density, with shape `(...)`, for example `(*other, coils, z, y, x)` or
   *   `(samples)`.
   * @param t1 - Longitudinal relaxation time T1 in the unit of the times of the model, with shape `(...)`.
   * @param flipAngle - Flip angle of the RF pulses of the acquisition in rad, with shape `(...)`.
   * @returns The signal for each sampling time, with shape `(time, ...)`, for example `(time, *other, coils, z, y, x)`
   *   or `(time, samples)`.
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
