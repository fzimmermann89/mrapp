import { sub, tensor } from '../../tensor/index.ts'
import type { Tensor, TensorLike } from '../../tensor/index.ts'
import { unsqueezeRight } from '../../utils/reshape.ts'
import { GYROMAGNETIC_RATIO_PROTON } from '../../utils/unitConversion.ts'
import { SignalModel } from '../SignalModel.ts'

/** WASABITI signal model for simultaneous mapping of B0, B1 and T1 (Schuenke et al., ISMRM 2023). */
export class WASABITI extends SignalModel<[b0Shift: Tensor, relativeB1: Tensor, t1: Tensor]> {
  readonly offsets: Tensor
  readonly recoveryTime: Tensor
  readonly rfDuration: Tensor
  readonly b1Nominal: Tensor
  readonly gamma: number

  /**
   * `offsets` are the frequency offsets in Hz and `recoveryTime` the recovery times between offsets in s, both
   * with shape `(offsets, ...)`. `rfDuration` is the RF pulse duration in s, `b1Nominal` the nominal B1
   * amplitude in T and `gamma` the gyromagnetic ratio in Hz/T.
   */
  constructor(
    offsets: TensorLike,
    recoveryTime: TensorLike,
    options: { rfDuration?: TensorLike; b1Nominal?: TensorLike; gamma?: number } = {},
  ) {
    super()
    this.offsets = tensor(offsets)
    this.recoveryTime = tensor(recoveryTime)
    this.rfDuration = tensor(options.rfDuration ?? 0.005)
    this.b1Nominal = tensor(options.b1Nominal ?? 3.75e-6)
    this.gamma = options.gamma ?? GYROMAGNETIC_RATIO_PROTON
  }

  /**
   * Signal of shape `(offsets, ...)` for the off-resonance `b0Shift` in Hz, the B1 scaling `relativeB1`
   * (actual over nominal) and the relaxation time `t1` in s, all of shape `(...)`.
   */
  forward(b0Shift: Tensor, relativeB1: Tensor, t1: Tensor): Tensor {
    const ndim = Math.max(b0Shift.rank, relativeB1.rank, t1.rank)
    const offsets = unsqueezeRight(this.offsets, ndim - this.offsets.rank + 1)
    const recoveryTime = unsqueezeRight(this.recoveryTime, ndim - this.recoveryTime.rank + 1)
    const b1Nominal = unsqueezeRight(this.b1Nominal, ndim - this.b1Nominal.rank)
    const rfDuration = unsqueezeRight(this.rfDuration, ndim - this.rfDuration.rank)
    const b1 = b1Nominal.mul(relativeB1).mul(this.gamma)
    const offsetsShifted = offsets.sub(b0Shift)
    const mzInitial = sub(1, recoveryTime.neg().div(t1).exp())
    // clamped, as the gradient of the square root at zero is not finite
    const sinc = rfDuration.mul(b1.square().add(offsetsShifted.square()).clamp(1.2e-38).sqrt()).sinc()
    return mzInitial.mul(sub(1, b1.mul(rfDuration).mul(Math.PI).square().mul(2).mul(sinc.square())))
  }
}
