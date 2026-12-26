import type { EncodingLimitsType, IsmrmrdHeader, LimitType } from './ismrmrd/IsmrmrdHeader.ts'

/** Limits of an encoding counter with minimum, maximum and center. */
export class Limits {
  /** Lower boundary, the smallest value of the counter. */
  min: number
  /** Upper boundary, the largest value of the counter. */
  max: number
  /** Center, e.g. the index of the k-space center. */
  center: number

  /**
   * @param min - Lower boundary. Default 0.
   * @param max - Upper boundary. Default 0.
   * @param center - Center. Default 0.
   */
  constructor(min = 0, max = 0, center = 0) {
    this.min = min
    this.max = max
    this.center = center
  }

  /**
   * Create from the limit type of an ISMRMRD header.
   *
   * @param limitType - `minimum`, `maximum` and `center` of the header. Without it all three are zero.
   * @returns The limits.
   */
  static fromIsmrmrd(limitType?: LimitType): Limits {
    if (!limitType) return new Limits()
    return new Limits(limitType.minimum, limitType.maximum, limitType.center)
  }

  /** Convert to the limit type of an ISMRMRD header. */
  toIsmrmrd(): LimitType {
    return { minimum: this.min, maximum: this.max, center: this.center }
  }

  /** Number of values within the limits, `max - min + 1`. */
  get length(): number {
    return this.max - this.min + 1
  }
}

/** Names of the encoding counters. */
const NAMES = ['k0', 'k1', 'k2', 'average', 'slice', 'contrast', 'phase', 'repetition', 'set', 'segment'] as const
/** Names of the user defined counters. */
const USER = ['user0', 'user1', 'user2', 'user3', 'user4', 'user5', 'user6', 'user7'] as const
/** Name of a counter of `EncodingLimits`. */
export type EncodingLimitsName = (typeof NAMES)[number] | (typeof USER)[number]

/** The name used in ISMRMRD headers for a limit. */
const ismrmrdName = (name: EncodingLimitsName): keyof EncodingLimitsType =>
  name.replace(/^k(\d)$/, 'kspace_encoding_step_$1').replace(/^user(\d)$/, 'user_$1') as keyof EncodingLimitsType

/**
 * Limits of each encoding counter [INA2016]: `k0`, `k1`, `k2`, `average`, `slice`, ..., `user0` to `user7`.
 *
 * References:
 * - [INA2016] Inati S, Hansen M (2016) ISMRM Raw data format: A proposed standard for MRI raw datasets. MRM 77(1)
 *   https://doi.org/10.1002/mrm.26089
 */
export class EncodingLimits implements Record<EncodingLimitsName, Limits> {
  /** First k-space encoding. */
  k0!: Limits
  /** Second k-space encoding. */
  k1!: Limits
  /** Third k-space encoding. */
  k2!: Limits
  /** Signal average. */
  average!: Limits
  /** Slice number (multi-slice). */
  slice!: Limits
  /** Echo number in multi-echo. */
  contrast!: Limits
  /** Cardiac phase. */
  phase!: Limits
  /** Repeated or dynamic acquisition. */
  repetition!: Limits
  /** Sets of different preparation. */
  set!: Limits
  /** Segments of a segmented acquisition. */
  segment!: Limits
  /** User defined counter 0. */
  user0!: Limits
  /** User defined counter 1. */
  user1!: Limits
  /** User defined counter 2. */
  user2!: Limits
  /** User defined counter 3. */
  user3!: Limits
  /** User defined counter 4. */
  user4!: Limits
  /** User defined counter 5. */
  user5!: Limits
  /** User defined counter 6. */
  user6!: Limits
  /** User defined counter 7. */
  user7!: Limits

  /**
   * @param limits - Limits by the name of the counter. Counters that are not given get limits of zero.
   */
  constructor(limits: Partial<Record<EncodingLimitsName, Limits>> = {}) {
    for (const name of [...NAMES, ...USER]) this[name] = limits[name] ?? new Limits()
  }

  /**
   * Extract the encoding limits from an ISMRMRD header.
   *
   * @param header - ISMRMRD header.
   * @param encodingNumber - Index of the encoding of the header. Default 0.
   * @returns The limits of that encoding; limits of zero if the encoding has none.
   * @throws If the encoding number is out of range for the header.
   */
  static fromIsmrmrdHeader(header: IsmrmrdHeader, encodingNumber = 0): EncodingLimits {
    if (!(encodingNumber >= 0 && encodingNumber < header.encoding.length)) {
      throw new Error(`encodingNumber must be between 0 and ${header.encoding.length}`)
    }
    const limits = header.encoding[encodingNumber].encodingLimits
    return limits ? EncodingLimits.fromIsmrmrdEncodingLimitsType(limits) : new EncodingLimits()
  }

  /**
   * Create from the encoding limits of an ISMRMRD header.
   *
   * @param encodingLimits - Limits with the ISMRMRD names, e.g. `kspace_encoding_step_1` for `k1`.
   * @returns The encoding limits. Counters that are missing get limits of zero.
   */
  static fromIsmrmrdEncodingLimitsType(encodingLimits: EncodingLimitsType): EncodingLimits {
    return new EncodingLimits(Object.fromEntries([...NAMES, ...USER].map((name) => [name, Limits.fromIsmrmrd(encodingLimits[ismrmrdName(name)])])))
  }

  /**
   * Convert to the encoding limits of an ISMRMRD header.
   *
   * @returns The limits with ISMRMRD names. `k0` is not part of it.
   */
  toIsmrmrdEncodingLimitsType(): EncodingLimitsType {
    return Object.fromEntries([...NAMES, ...USER].filter((name) => name !== 'k0').map((name) => [ismrmrdName(name), this[name].toIsmrmrd()]))
  }
}
