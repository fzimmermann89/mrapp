import { sub, tensor } from '../../tensor/index.ts'
import type { Tensor, TensorLike } from '../../tensor/index.ts'
import { unsqueezeRight } from '../../utils/reshape.ts'
import { SignalModel } from '../SignalModel.ts'

/**
 * Spoiled gradient echo signal model with perfect spoiling in the longitudinal steady state:
 * `m0 sin(flipAngle) (1 - e1) e2 / (1 - cos(flipAngle) e1)` with `e1 = exp(-repetitionTime / t1)` and
 * `e2 = exp(-echoTime / t2star)`.
 */
export class SpoiledGRE extends SignalModel<[m0: Tensor, t1: Tensor, t2star: Tensor]> {
  readonly flipAngle: Tensor
  readonly echoTime: Tensor
  readonly repetitionTime: Tensor

  /** `flipAngle` is in radians. All three broadcast from the left with the signal `(1, ...)`. */
  constructor(flipAngle: TensorLike, echoTime: TensorLike, repetitionTime: TensorLike) {
    super()
    this.flipAngle = tensor(flipAngle)
    this.echoTime = tensor(echoTime)
    this.repetitionTime = tensor(repetitionTime)
  }

  /** Signal of shape `(1, ...)` for the equilibrium signal `m0` and the relaxation times `t1` and `t2star` of shape `(...)`. */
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
