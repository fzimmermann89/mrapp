/** Conversion between different units. */
import { Tensor } from '../tensor/index.ts'

/** The gyromagnetic ratio `gamma / (2 pi)` of 1H in H2O in Hz/T. */
export const GYROMAGNETIC_RATIO_PROTON = 42.5764 * 1e6

/** What the conversions accept: a number, a tensor, or nested arrays of them. */
type Value = number | Tensor | readonly Value[]

/** `value` times `factor`, element by element for arrays. */
function scale<T extends Value>(value: T, factor: number): T {
  if (value instanceof Tensor) return value.mul(factor) as T
  if (typeof value === 'number') return (value * factor) as T
  return (value as readonly Value[]).map((v) => scale(v, factor)) as unknown as T
}

/**
 * Convert ms to s. Numbers, tensors and nested arrays of them are supported by all conversions, and the result has the
 * type of the argument.
 */
export const msToS = <T extends Value>(ms: T): T => scale(ms, 1 / 1000)

/** Convert s to ms. */
export const sToMs = <T extends Value>(s: T): T => scale(s, 1000)

/** Convert mm to m. */
export const mmToM = <T extends Value>(mm: T): T => scale(mm, 1 / 1000)

/** Convert m to mm. */
export const mToMm = <T extends Value>(m: T): T => scale(m, 1000)

/** Convert micrometer to m. */
export const micrometerToM = <T extends Value>(micrometer: T): T => scale(micrometer, 1e-6)

/** Convert m to micrometer. */
export const mToMicrometer = <T extends Value>(m: T): T => scale(m, 1e6)

/** Convert degree to radians. */
export const degToRad = <T extends Value>(deg: T): T => scale(deg, Math.PI / 180)

/** Convert radians to degree. */
export const radToDeg = <T extends Value>(rad: T): T => scale(rad, 180 / Math.PI)

/**
 * Convert the Lamor frequency in Hz to the magnetic field strength in T.
 *
 * @param lamorFrequency - Lamor frequency in Hz.
 * @param gyromagneticRatio - Gyromagnetic ratio in Hz/T, by default that of the 1H proton.
 * @returns Magnetic field strength in T.
 */
export const lamorFrequencyToMagneticField = <T extends Value>(lamorFrequency: T, gyromagneticRatio = GYROMAGNETIC_RATIO_PROTON): T =>
  scale(lamorFrequency, 1 / gyromagneticRatio)

/**
 * Convert the magnetic field strength in T to the Lamor frequency in Hz.
 *
 * @param magneticFieldStrength - Strength of the magnetic field in T.
 * @param gyromagneticRatio - Gyromagnetic ratio in Hz/T, by default that of the 1H proton.
 * @returns Lamor frequency in Hz.
 */
export const magneticFieldToLamorFrequency = <T extends Value>(
  magneticFieldStrength: T,
  gyromagneticRatio = GYROMAGNETIC_RATIO_PROTON,
): T => scale(magneticFieldStrength, gyromagneticRatio)
