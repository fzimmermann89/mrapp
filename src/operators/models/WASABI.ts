import { sub, tensor } from '../../tensor/index.ts'
import type { Tensor, TensorLike } from '../../tensor/index.ts'
import { unsqueezeRight } from '../../utils/reshape.ts'
import { GYROMAGNETIC_RATIO_PROTON } from '../../utils/unitConversion.ts'
import { SignalModel } from '../SignalModel.ts'

/**
 * WASABI signal model for simultaneous mapping of B0 and B1 [SCHU2016].
 *
 * The signal at the frequency offset `f` is `c (1 - a (pi b1 tp)^2 sinc^2(tp sqrt(b1^2 + (f - b0Shift)^2)))` with
 * `b1 = gamma * b1Nominal * relativeB1` in Hz, the pulse duration `tp` and `sinc(x) = sin(pi x) / (pi x)`. This is a
 * slight modification of the published model: the parameter `a` is `d / c` of the original.
 *
 * References:
 * - [SCHU2016] Schuenke P, Zaiss M (2016) Simultaneous mapping of water shift and B1 (WASABI) - Application to
 *   field-inhomogeneity correction of CEST MRI data. MRM 77(2). https://doi.org/10.1002/mrm.26133
 */
export class WASABI extends SignalModel<[b0Shift: Tensor, relativeB1: Tensor, c: Tensor, a: Tensor]> {
  /** Frequency offsets in Hz with shape `(offsets, ...)`. */
  readonly offsets: Tensor
  /** RF pulse duration in s. */
  readonly rfDuration: Tensor
  /** Nominal B1 amplitude in T. */
  readonly b1Nominal: Tensor
  /** Gyromagnetic ratio in Hz/T. */
  readonly gamma: number

  /**
   * @param offsets - Frequency offsets in Hz with shape `(offsets, ...)`.
   * @param options.rfDuration - RF pulse duration in s, 0.005 by default.
   * @param options.b1Nominal - Nominal B1 amplitude in T, `3.7e-6` by default.
   * @param options.gamma - Gyromagnetic ratio in Hz/T, by default that of the proton.
   */
  constructor(offsets: TensorLike, options: { rfDuration?: TensorLike; b1Nominal?: TensorLike; gamma?: number } = {}) {
    super()
    this.offsets = tensor(offsets)
    this.rfDuration = tensor(options.rfDuration ?? 0.005)
    this.b1Nominal = tensor(options.b1Nominal ?? 3.7e-6)
    this.gamma = options.gamma ?? GYROMAGNETIC_RATIO_PROTON
  }

  /**
   * Apply the WASABI (water shift and B1) signal model.
   *
   * @param b0Shift - B0 field inhomogeneity or off-resonance shift in Hz, with shape `(...)`, for example
   *   `(*other, coils, z, y, x)` or `(samples)`.
   * @param relativeB1 - Relative B1 amplitude scaling factor (actual B1 over nominal B1), with shape `(...)`.
   * @param c - Signal amplitude parameter (related to M0), with shape `(...)`.
   * @param a - Signal modulation scaling parameter, `d / c` of the original model, with shape `(...)`.
   * @returns The signal for each frequency offset, with shape `(offsets, ...)`, for example
   *   `(offsets, *other, coils, z, y, x)` or `(offsets, samples)`.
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
