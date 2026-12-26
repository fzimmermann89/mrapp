import type { EncodingLimitsType, IsmrmrdHeader, LimitType } from './ismrmrd/IsmrmrdHeader.ts'

/** Limits with minimum, maximum and center. */
export class Limits {
  /** Lower boundary. */
  min: number
  /** Upper boundary. */
  max: number
  center: number

  constructor(min = 0, max = 0, center = 0) {
    this.min = min
    this.max = max
    this.center = center
  }

  /** Create from the limit type of an ISMRMRD header. */
  static fromIsmrmrd(limitType?: LimitType): Limits {
    if (!limitType) return new Limits()
    return new Limits(limitType.minimum, limitType.maximum, limitType.center)
  }

  toIsmrmrd(): LimitType {
    return { minimum: this.min, maximum: this.max, center: this.center }
  }

  /** Number of values within the limits. */
  get length(): number {
    return this.max - this.min + 1
  }
}

const NAMES = ['k0', 'k1', 'k2', 'average', 'slice', 'contrast', 'phase', 'repetition', 'set', 'segment'] as const
const USER = ['user0', 'user1', 'user2', 'user3', 'user4', 'user5', 'user6', 'user7'] as const
export type EncodingLimitsName = (typeof NAMES)[number] | (typeof USER)[number]

/** The name used in ISMRMRD headers for a limit. */
const ismrmrdName = (name: EncodingLimitsName): keyof EncodingLimitsType =>
  name.replace(/^k(\d)$/, 'kspace_encoding_step_$1').replace(/^user(\d)$/, 'user_$1') as keyof EncodingLimitsType

/** Limits of the encoding counters: `k0`, `k1`, `k2`, `average`, `slice`, ..., `user0` to `user7`. */
export class EncodingLimits implements Record<EncodingLimitsName, Limits> {
  /** First k-space encoding. */
  k0!: Limits
  /** Second k-space encoding. */
  k1!: Limits
  /** Third k-space encoding. */
  k2!: Limits
  average!: Limits
  slice!: Limits
  /** Echo number in multi-echo. */
  contrast!: Limits
  /** Cardiac phase. */
  phase!: Limits
  repetition!: Limits
  /** Sets of different preparation. */
  set!: Limits
  segment!: Limits
  user0!: Limits
  user1!: Limits
  user2!: Limits
  user3!: Limits
  user4!: Limits
  user5!: Limits
  user6!: Limits
  user7!: Limits

  constructor(limits: Partial<Record<EncodingLimitsName, Limits>> = {}) {
    for (const name of [...NAMES, ...USER]) this[name] = limits[name] ?? new Limits()
  }

  /** The limits of encoding `encodingNumber` of an ISMRMRD header. */
  static fromIsmrmrdHeader(header: IsmrmrdHeader, encodingNumber = 0): EncodingLimits {
    if (!(encodingNumber >= 0 && encodingNumber < header.encoding.length)) {
      throw new Error(`encodingNumber must be between 0 and ${header.encoding.length}`)
    }
    const limits = header.encoding[encodingNumber].encodingLimits
    return limits ? EncodingLimits.fromIsmrmrdEncodingLimitsType(limits) : new EncodingLimits()
  }

  static fromIsmrmrdEncodingLimitsType(encodingLimits: EncodingLimitsType): EncodingLimits {
    return new EncodingLimits(Object.fromEntries([...NAMES, ...USER].map((name) => [name, Limits.fromIsmrmrd(encodingLimits[ismrmrdName(name)])])))
  }

  /** The limits with ISMRMRD names. `k0` is not part of it. */
  toIsmrmrdEncodingLimitsType(): EncodingLimitsType {
    return Object.fromEntries([...NAMES, ...USER].filter((name) => name !== 'k0').map((name) => [ismrmrdName(name), this[name].toIsmrmrd()]))
  }
}
