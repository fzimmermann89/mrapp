import { Tensor, isComplex, polar, tensor } from '../tensor/index.ts'
import { EinsumOp } from './EinsumOp.ts'

/**
 * Slice dependent phases and summation of simultaneously acquired slices.
 *
 * Maps `(*other, slices, coils, k2, k1, k0)` to `(*other, coils, k2, k1, k0)` by
 * `y = sum_s exp(-2 pi i k shift_s) x_s`. The adjoint distributes measurements to all slices with conjugate
 * phases. For joint SMS encoding compose it with a Fourier operator, whose trajectory gets a singleton slice
 * dimension at -5, and a sensitivity operator; images and sensitivity maps hold the same ordered slices.
 */
export class MultiBandOp extends EinsumOp {
  /**
   * @param k - Real coordinates of the acquired samples along the direction of the shift, with shape
   *   `(*other, 1, k2, k1, k0)`. The product of `k` and a shift is dimensionless: for an in-plane coordinate in
   *   full-grid units, shifts are fractions of the full field of view.
   * @param shifts - One shift per simultaneously acquired slice, as numbers or as a one-dimensional tensor.
   * @throws If `k` is complex or has no singleton dimension at -4, or if `shifts` is empty or not one-dimensional.
   */
  constructor(k: Tensor, shifts: readonly number[] | Tensor) {
    if (k.rank < 4 || k.shape.at(-4) !== 1) throw new Error('k must have shape (... 1 k2 k1 k0).')
    if (isComplex(k.dtype)) throw new Error('k must be real.')
    const shiftTensor = shifts instanceof Tensor ? shifts.cast('float32') : tensor(Float32Array.from(shifts))
    if (shiftTensor.rank !== 1 || !shiftTensor.size) throw new Error('shifts must be a nonempty one-dimensional sequence.')
    const phase = polar(1, k.cast('float32').mul(shiftTensor.reshape([-1, 1, 1, 1])).mul(-2 * Math.PI))
    super(phase, '... s k2 k1 k0, ... s c k2 k1 k0 -> ... c k2 k1 k0')
  }

  /**
   * Create the operator for regular CAIPI shifts `(0, 1 / fovShiftFactor, 2 / fovShiftFactor, ...)` relative to the
   * full field of view.
   *
   * @param k - Acquired coordinates along the direction of the shift in full-grid units, with shape
   *   `(*other, 1, k2, k1, k0)`.
   * @param multibandFactor - Number of simultaneously acquired slices.
   * @param fovShiftFactor - Inverse of the shift between neighbouring slices as a fraction of the full field of view. 1
   *   means no shift. If a scanner states the shift relative to the field of view reduced by the in-plane acceleration,
   *   multiply its factor by that acceleration.
   * @returns The multi-band operator.
   * @throws If `multibandFactor` is not a positive integer or if `fovShiftFactor` is not finite or less than one.
   */
  static fromCaipi(k: Tensor, multibandFactor: number, fovShiftFactor: number): MultiBandOp {
    if (!Number.isInteger(multibandFactor) || multibandFactor < 1) throw new Error('multibandFactor must be a positive integer.')
    if (!Number.isFinite(fovShiftFactor) || fovShiftFactor < 1) throw new Error('fovShiftFactor must be finite and at least 1.')
    const shifts = Array.from({ length: multibandFactor }, (_, s) => (fovShiftFactor === 1 ? 0 : s / fovShiftFactor))
    return new this(k, shifts)
  }
}
