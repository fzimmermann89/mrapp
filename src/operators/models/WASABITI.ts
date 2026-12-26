import { sub, tensor } from '../../tensor/index.ts'
import type { Tensor, TensorLike } from '../../tensor/index.ts'
import { unsqueezeRight } from '../../utils/reshape.ts'
import { GYROMAGNETIC_RATIO_PROTON } from '../../utils/unitConversion.ts'
import { SignalModel } from '../SignalModel.ts'

/**
 * WASABITI signal model for simultaneous mapping of B0, B1 and T1 [SCH2023].
 *
 * The signal at the frequency offset `f` after the recovery time `trec` is
 * `(1 - exp(-trec / t1)) (1 - 2 (pi b1 tp)^2 sinc^2(tp sqrt(b1^2 + (f - b0Shift)^2)))` with
 * `b1 = gamma * b1Nominal * relativeB1` in Hz, the pulse duration `tp` and `sinc(x) = sin(pi x) / (pi x)`.
 *
 * References:
 * - [SCH2023] Schuenke P, Zimmermann F, Kaspar K, Zaiss M, Kolbitsch C (2023) An Analytic Solution for the Modified
 *   WASABI Method: Application to Simultaneous B0, B1 and T1 Mapping and Correction of CEST MRI, Proceedings of the
 *   Annual Meeting of ISMRM
 */
export class WASABITI extends SignalModel<[b0Shift: Tensor, relativeB1: Tensor, t1: Tensor]> {
  /** Frequency offsets in Hz with shape `(offsets, ...)`. */
  readonly offsets: Tensor
  /** Recovery time between offsets in s with shape `(offsets, ...)`. */
  readonly recoveryTime: Tensor
  /** RF pulse duration in s. */
  readonly rfDuration: Tensor
  /** Nominal B1 amplitude in T. */
  readonly b1Nominal: Tensor
  /** Gyromagnetic ratio in Hz/T. */
  readonly gamma: number

  /**
   * @param offsets - Frequency offsets in Hz with shape `(offsets, ...)`.
   * @param recoveryTime - Recovery time between offsets in s with shape `(offsets, ...)`.
   * @param options.rfDuration - RF pulse duration in s, 0.005 by default.
   * @param options.b1Nominal - Nominal B1 amplitude in T, `3.75e-6` by default.
   * @param options.gamma - Gyromagnetic ratio in Hz/T, by default that of the proton.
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
   * Apply the WASABITI (water shift, B1 and T1) signal model.
   *
   * @param b0Shift - B0 field inhomogeneity or off-resonance shift in Hz, with shape `(...)`, for example
   *   `(*other, coils, z, y, x)` or `(samples)`.
   * @param relativeB1 - Relative B1 amplitude scaling factor (actual B1 over nominal B1), with shape `(...)`.
   * @param t1 - Longitudinal relaxation time T1 in s, with shape `(...)`.
   * @returns The signal for each frequency offset and recovery time, with shape `(offsets, ...)`, for example
   *   `(offsets, *other, coils, z, y, x)` or `(offsets, samples)`.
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
