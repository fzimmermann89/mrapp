/** Tests of ISMRMRD acquisitions based on their flags. */
import { AcqFlags } from './enums.ts'

/** The parts of an ISMRMRD acquisition header that the filters use. */
export interface AcquisitionHead {
  /** Bit field of the acquisition flags, see `AcqFlags`. */
  flags: bigint | number
  /** Number of receiver coils of the acquisition. */
  active_channels?: number
}

/**
 * Flags of acquisitions that are not used for imaging: noise, dummy scans, feedback, navigator, phase correction,
 * phase stabilization and parallel calibration data. Acquisitions flagged as calibration and imaging are kept.
 */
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

/** Whether any of `flags` is set in the acquisition. */
const hasFlag = (acquisition: AcquisitionHead, flags: bigint): boolean => (BigInt(acquisition.flags) & flags) !== 0n

/**
 * Test if an acquisition was obtained for imaging.
 *
 * @param acquisition - ISMRMRD acquisition header.
 * @returns `true` if none of the flags in `DEFAULT_IGNORE_FLAGS` is set.
 */
export const isImageAcquisition = (acquisition: AcquisitionHead): boolean => !hasFlag(acquisition, DEFAULT_IGNORE_FLAGS)

/**
 * Test if an acquisition contains noise measurements.
 *
 * @param acquisition - ISMRMRD acquisition header.
 * @returns `true` if the flag `ACQ_IS_NOISE_MEASUREMENT` is set.
 */
export const isNoiseAcquisition = (acquisition: AcquisitionHead): boolean => hasFlag(acquisition, AcqFlags.ACQ_IS_NOISE_MEASUREMENT)

/**
 * Test if an acquisition was obtained for coil calibration.
 *
 * @param acquisition - ISMRMRD acquisition header.
 * @returns `true` if `ACQ_IS_PARALLEL_CALIBRATION` or `ACQ_IS_PARALLEL_CALIBRATION_AND_IMAGING` is set.
 */
export const isCoilCalibrationAcquisition = (acquisition: AcquisitionHead): boolean =>
  hasFlag(acquisition, AcqFlags.ACQ_IS_PARALLEL_CALIBRATION | AcqFlags.ACQ_IS_PARALLEL_CALIBRATION_AND_IMAGING)

/**
 * Test if an acquisition was obtained with a certain number of receiver coils.
 *
 * @param nCoils - Number of receiver coils.
 * @param acquisition - ISMRMRD acquisition header.
 * @returns `true` if the acquisition has `nCoils` active channels.
 */
export const hasNCoils = (nCoils: number, acquisition: AcquisitionHead): boolean => acquisition.active_channels === nCoils
