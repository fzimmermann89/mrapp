import { sub, tensor } from '../../tensor/index.ts'
import type { Tensor, TensorLike } from '../../tensor/index.ts'
import { unsqueezeRight } from '../../utils/reshape.ts'
import { SignalModel } from '../SignalModel.ts'

/**
 * Spoiled gradient echo signal model.
 *
 * Assumes perfect spoiling and a longitudinal steady state. The signal is
 * `m0 sin(flipAngle) (1 - e1) e2 / (1 - cos(flipAngle) e1)` with `e1 = exp(-repetitionTime / t1)` and
 * `e2 = exp(-echoTime / t2star)`. This is a simplified special case of `TransientSteadyStateWithPreparation`.
 */
export class SpoiledGRE extends SignalModel<[m0: Tensor, t1: Tensor, t2star: Tensor]> {
  /** Flip angle in rad. */
  readonly flipAngle: Tensor
  /** Echo time, in the unit of `t2star`. */
  readonly echoTime: Tensor
  /** Repetition time, in the unit of `t1`. */
  readonly repetitionTime: Tensor

  /**
   * @param flipAngle - Flip angle in rad.
   * @param echoTime - Echo time, in the unit of `t2star`, usually s.
   * @param repetitionTime - Repetition time, in the unit of `t1`, usually s. All three are scalars or tensors that
   *   broadcast from the left with the signal `(1, ...)`.
   */
  constructor(flipAngle: TensorLike, echoTime: TensorLike, repetitionTime: TensorLike) {
    super()
    this.flipAngle = tensor(flipAngle)
    this.echoTime = tensor(echoTime)
    this.repetitionTime = tensor(repetitionTime)
  }

  /**
   * Calculate the spoiled gradient echo signal.
   *
   * @param m0 - Equilibrium signal / proton density, with shape `(...)`, for example `(*other, coils, z, y, x)` or
   *   `(samples)`.
   * @param t1 - Longitudinal relaxation time T1 in the unit of the repetition time, with shape `(...)`.
   * @param t2star - Effective transverse relaxation time T2* in the unit of the echo time, with shape `(...)`.
   * @returns The signal with shape `(1, ...)`, for example `(1, *other, coils, z, y, x)` or `(1, samples)`.
   */
  forward(m0: Tensor, t1: Tensor, t2star: Tensor): Tensor {
    const ndim = Math.max(m0.rank, t1.rank, t2star.rank) + 1
    const flipAngle = unsqueezeRight(this.flipAngle, ndim - this.flipAngle.rank)
    const echoTime = unsqueezeRight(this.echoTime, ndim - this.echoTime.rank)
    const repetitionTime = unsqueezeRight(this.repetitionTime, ndim - this.repetitionTime.rank)
    const e1 = repetitionTime.neg().div(t1).exp()
    const e2 = echoTime.neg().div(t2star).exp()
    return m0.mul(flipAngle.sin()).mul(sub(1, e1)).mul(e2).div(sub(1, flipAngle.cos().mul(e1)))
  }
}
