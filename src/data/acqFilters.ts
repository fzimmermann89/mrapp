/** Tests of ISMRMRD acquisitions based on their flags. */
import { AcqFlags } from './enums.ts'

/** The parts of an ISMRMRD acquisition header that the filters use. */
export interface AcquisitionHead {
  flags: bigint | number
  active_channels?: number
}

/** Flags of acquisitions that are not used for imaging. */
export const DEFAULT_IGNORE_FLAGS =
  AcqFlags.ACQ_IS_NOISE_MEASUREMENT |
  AcqFlags.ACQ_IS_DUMMYSCAN_DATA |
  AcqFlags.ACQ_IS_HPFEEDBACK_DATA |
  AcqFlags.ACQ_IS_RTFEEDBACK_DATA |
  AcqFlags.ACQ_IS_NAVIGATION_DATA |
  AcqFlags.ACQ_IS_PHASECORR_DATA |
  AcqFlags.ACQ_IS_PHASE_STABILIZATION |
  AcqFlags.ACQ_IS_PHASE_STABILIZATION_REFERENCE |
  AcqFlags.ACQ_IS_PARALLEL_CALIBRATION

const hasFlag = (acquisition: AcquisitionHead, flags: bigint): boolean => (BigInt(acquisition.flags) & flags) !== 0n

/** Whether the acquisition was obtained for imaging. */
export const isImageAcquisition = (acquisition: AcquisitionHead): boolean => !hasFlag(acquisition, DEFAULT_IGNORE_FLAGS)

/** Whether the acquisition contains noise measurements. */
export const isNoiseAcquisition = (acquisition: AcquisitionHead): boolean => hasFlag(acquisition, AcqFlags.ACQ_IS_NOISE_MEASUREMENT)

/** Whether the acquisition was obtained for coil calibration. */
export const isCoilCalibrationAcquisition = (acquisition: AcquisitionHead): boolean =>
  hasFlag(acquisition, AcqFlags.ACQ_IS_PARALLEL_CALIBRATION | AcqFlags.ACQ_IS_PARALLEL_CALIBRATION_AND_IMAGING)

/** Whether the acquisition was obtained with `nCoils` receiver coils. */
export const hasNCoils = (nCoils: number, acquisition: AcquisitionHead): boolean => acquisition.active_channels === nCoils
