/** Acquisition and data layout enumerations. */

/** Names of the flags with the bits 0 to 29, in the order of `ISMRMRD_AcquisitionFlags`. */
const ACQ_FLAG_NAMES = [
  'ACQ_FIRST_IN_ENCODE_STEP1',
  'ACQ_LAST_IN_ENCODE_STEP1',
  'ACQ_FIRST_IN_ENCODE_STEP2',
  'ACQ_LAST_IN_ENCODE_STEP2',
  'ACQ_FIRST_IN_AVERAGE',
  'ACQ_LAST_IN_AVERAGE',
  'ACQ_FIRST_IN_SLICE',
  'ACQ_LAST_IN_SLICE',
  'ACQ_FIRST_IN_CONTRAST',
  'ACQ_LAST_IN_CONTRAST',
  'ACQ_FIRST_IN_PHASE',
  'ACQ_LAST_IN_PHASE',
  'ACQ_FIRST_IN_REPETITION',
  'ACQ_LAST_IN_REPETITION',
  'ACQ_FIRST_IN_SET',
  'ACQ_LAST_IN_SET',
  'ACQ_FIRST_IN_SEGMENT',
  'ACQ_LAST_IN_SEGMENT',
  'ACQ_IS_NOISE_MEASUREMENT',
  'ACQ_IS_PARALLEL_CALIBRATION',
  'ACQ_IS_PARALLEL_CALIBRATION_AND_IMAGING',
  'ACQ_IS_REVERSE',
  'ACQ_IS_NAVIGATION_DATA',
  'ACQ_IS_PHASECORR_DATA',
  'ACQ_LAST_IN_MEASUREMENT',
  'ACQ_IS_HPFEEDBACK_DATA',
  'ACQ_IS_DUMMYSCAN_DATA',
  'ACQ_IS_RTFEEDBACK_DATA',
  'ACQ_IS_SURFACECOILCORRECTIONSCAN_DATA',
  'ACQ_IS_PHASE_STABILIZATION_REFERENCE',
] as const
/** Names of the flags with the bits 52 to 63. */
const ACQ_HIGH_FLAG_NAMES = [
  'ACQ_COMPRESSION1',
  'ACQ_COMPRESSION2',
  'ACQ_COMPRESSION3',
  'ACQ_COMPRESSION4',
  'ACQ_USER1',
  'ACQ_USER2',
  'ACQ_USER3',
  'ACQ_USER4',
  'ACQ_USER5',
  'ACQ_USER6',
  'ACQ_USER7',
  'ACQ_USER8',
] as const
/** Names of all acquisition flags. */
type AcqFlagName = 'ACQ_NO_FLAG' | 'ACQ_IS_PHASE_STABILIZATION' | (typeof ACQ_FLAG_NAMES)[number] | (typeof ACQ_HIGH_FLAG_NAMES)[number]

/**
 * Acquisition flags as bit masks of the 64 bit `flags` field of an ISMRMRD acquisition header.
 *
 * The values are `bigint`; combine them with `|` and test them with `&`. The values of the enum
 * `ISMRMRD_AcquisitionFlags` start at 1, and ISMRMRD uses `1 << (value - 1)` as bit mask [ISMb]; the masks here are
 * these shifted values. `ACQ_IS_PHASE_STABILIZATION` is bit 30.
 *
 * References:
 * - [ISMb] ISMRMRD https://github.com/ismrmrd/ismrmrd/blob/master/include/ismrmrd/ismrmrd.h
 */
export const AcqFlags = Object.fromEntries([
  ['ACQ_NO_FLAG', 0n],
  ...ACQ_FLAG_NAMES.map((name, bit) => [name, 1n << BigInt(bit)]),
  ['ACQ_IS_PHASE_STABILIZATION', 1n << 30n],
  ...ACQ_HIGH_FLAG_NAMES.map((name, k) => [name, 1n << BigInt(52 + k)]),
]) as Record<AcqFlagName, bigint>

/** Dimension along which the calibration data of a parallel imaging acquisition are interleaved (ISMRMRD header). */
export const InterleavingDimension = { PHASE: 'phase', REPETITION: 'repetition', CONTRAST: 'contrast', AVERAGE: 'average', OTHER: 'other' } as const
/** Value of `InterleavingDimension`. */
export type InterleavingDimension = (typeof InterleavingDimension)[keyof typeof InterleavingDimension]

/** Type of the calibration of a multiband acquisition (ISMRMRD header). */
export const MultibandCalibration = { SEPARABLE2_D: 'separable2D', FULL3_D: 'full3D', OTHER: 'other' } as const
/** Value of `MultibandCalibration`. */
export type MultibandCalibration = (typeof MultibandCalibration)[keyof typeof MultibandCalibration]

/**
 * Position of the patient in the scanner, as in DICOM: head (HF) or feet (FF) first, and prone (P), supine (S),
 * decubitus right (DR) or decubitus left (DL).
 */
export const PatientPosition = {
  HFP: 'HFP',
  HFS: 'HFS',
  HFDR: 'HFDR',
  HFDL: 'HFDL',
  FFP: 'FFP',
  FFS: 'FFS',
  FFDR: 'FFDR',
  FFDL: 'FFDL',
  OTHER: 'OTHER',
} as const
/** Value of `PatientPosition`. */
export type PatientPosition = (typeof PatientPosition)[keyof typeof PatientPosition]

/** Type of the trajectory as stated in the ISMRMRD header. */
export const TrajectoryType = { CARTESIAN: 'cartesian', EPI: 'epi', RADIAL: 'radial', GOLDENANGLE: 'goldenangle', SPIRAL: 'spiral', OTHER: 'other' } as const
/** Value of `TrajectoryType`. */
export type TrajectoryType = (typeof TrajectoryType)[keyof typeof TrajectoryType]

/** Kind of a waveform stored with an acquisition (ISMRMRD header). */
export const WaveformInformation = {
  ECG: 'ecg',
  PULSE: 'pulse',
  RESPIRATORY: 'respiratory',
  TRIGGER: 'trigger',
  GRADIENTWAVEFORM: 'gradientwaveform',
  OTHER: 'other',
} as const
/** Value of `WaveformInformation`. */
export type WaveformInformation = (typeof WaveformInformation)[keyof typeof WaveformInformation]

/** How the calibration data of a parallel imaging acquisition were obtained (ISMRMRD header). */
export const CalibrationMode = { EMBEDDED: 'embedded', INTERLEAVED: 'interleaved', SEPARATE: 'separate', EXTERNAL: 'external', OTHER: 'other' } as const
/** Value of `CalibrationMode`. */
export type CalibrationMode = (typeof CalibrationMode)[keyof typeof CalibrationMode]

/**
 * Special properties of a trajectory along one direction, as bit flags.
 *
 * `SINGLEVALUE`: all samples have the same position. `ONGRID`: all positions are integers, i.e. on a Cartesian
 * grid. A direction can have both; test with `&`.
 */
export const TrajType = { NONE: 0, SINGLEVALUE: 1, ONGRID: 2 } as const
/** A combination of the flags of `TrajType`. */
export type TrajType = number
