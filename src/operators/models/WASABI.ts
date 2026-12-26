import { sub, tensor } from '../../tensor/index.ts'
import type { Tensor, TensorLike } from '../../tensor/index.ts'
import { unsqueezeRight } from '../../utils/reshape.ts'
import { GYROMAGNETIC_RATIO_PROTON } from '../../utils/unitConversion.ts'
import { SignalModel } from '../SignalModel.ts'

/**
 * WASABI signal model for simultaneous mapping of B0 and B1 (Schuenke and Zaiss, MRM 2016).
 *
 * The parameter `a` is `d / c` of the published model.
 */
export class WASABI extends SignalModel<[b0Shift: Tensor, relativeB1: Tensor, c: Tensor, a: Tensor]> {
  readonly offsets: Tensor
  readonly rfDuration: Tensor
  readonly b1Nominal: Tensor
  readonly gamma: number

  /**
   * `offsets` are the frequency offsets in Hz with shape `(offsets, ...)`, `rfDuration` the RF pulse duration
   * in s, `b1Nominal` the nominal B1 amplitude in T and `gamma` the gyromagnetic ratio in Hz/T.
   */
  constructor(offsets: TensorLike, options: { rfDuration?: TensorLike; b1Nominal?: TensorLike; gamma?: number } = {}) {
    super()
    this.offsets = tensor(offsets)
    this.rfDuration = tensor(options.rfDuration ?? 0.005)
    this.b1Nominal = tensor(options.b1Nominal ?? 3.7e-6)
    this.gamma = options.gamma ?? GYROMAGNETIC_RATIO_PROTON
  }

  /**
   * Signal of shape `(offsets, ...)` for the off-resonance `b0Shift` in Hz, the B1 scaling `relativeB1`
   * (actual over nominal), the amplitude `c` and the modulation `a`, all of shape `(...)`.
   */
  forward(b0Shift: Tensor, relativeB1: Tensor, c: Tensor, a: Tensor): Tensor {
    const ndim = Math.max(b0Shift.rank, relativeB1.rank, c.rank, a.rank)
    const offsets = unsqueezeRight(this.offsets, ndim - this.offsets.rank + 1)
    const rfDuration = unsqueezeRight(this.rfDuration, ndim - this.rfDuration.rank)
    const b1Nominal = unsqueezeRight(this.b1Nominal, ndim - this.b1Nominal.rank)
    const offsetsShifted = offsets.sub(b0Shift)
    const b1 = b1Nominal.mul(relativeB1).mul(this.gamma)
    // clamped, as the gradient of the square root at zero is not finite
    const sinc = rfDuration.mul(b1.square().add(offsetsShifted.square()).clamp(1.2e-38).sqrt()).sinc()
    return c.mul(sub(1, a.mul(b1.mul(rfDuration).mul(Math.PI).square()).mul(sinc.square())))
  }
}
