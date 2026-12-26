/** Common ISMRMRD encoding metadata for scanner readers. */
import type { AcquisitionSystemInformationType, EncodingSpaceType, IsmrmrdHeader } from './ismrmrd/IsmrmrdHeader.ts'

/**
 * Build an ISMRMRD header with one encoding, for the readers of scanner files.
 *
 * @param options.system - Information on the acquisition system, e.g. vendor and model.
 * @param options.frequencyHz - Resonance frequency of hydrogen nuclei [Hz].
 * @param options.matrix - Reconstruction matrix as (x, y, z).
 * @param options.fovMm - Field of view of the reconstruction as (x, y, z) [mm].
 * @param options.encodingMatrix - Encoded matrix as (x, y, z).
 * @param options.encodingFovMm - Encoded field of view as (x, y, z) [mm].
 * @param options.encodingCounts - Numbers of encoding steps along the two phase encoding directions k1 and k2.
 * @param options.centers - Indices of the k-space center along k1 and k2.
 * @returns The header, with encoding limits from 0 to the counts minus one and the trajectory type `'other'`.
 * @throws If a matrix, a field of view or an encoding count is not positive, or a size does not have three values.
 */
export function makeHeader(options: {
  system: AcquisitionSystemInformationType
  frequencyHz: number
  matrix: readonly number[]
  fovMm: readonly number[]
  encodingMatrix: readonly number[]
  encodingFovMm: readonly number[]
  encodingCounts: readonly [number, number]
  centers: readonly [number, number]
}): IsmrmrdHeader {
  const { system, encodingCounts, centers } = options
  const space = (size: readonly number[], fov: readonly number[]): EncodingSpaceType => {
    if (size.length !== 3 || fov.length !== 3 || Math.min(...size) <= 0 || Math.min(...fov) <= 0) {
      throw new Error(`Invalid ${system.systemVendor} matrix [${size}] or field of view [${fov}].`)
    }
    return { matrixSize: { x: size[0], y: size[1], z: size[2] }, fieldOfView_mm: { x: fov[0], y: fov[1], z: fov[2] } }
  }
  if (Math.min(...encodingCounts) <= 0) throw new Error('Encoding counts must be positive.')
  return {
    experimentalConditions: { H1resonanceFrequency_Hz: options.frequencyHz },
    acquisitionSystemInformation: system,
    encoding: [
      {
        encodedSpace: space(options.encodingMatrix, options.encodingFovMm),
        reconSpace: space(options.matrix, options.fovMm),
        encodingLimits: {
          kspace_encoding_step_1: { minimum: 0, maximum: encodingCounts[0] - 1, center: centers[0] },
          kspace_encoding_step_2: { minimum: 0, maximum: encodingCounts[1] - 1, center: centers[1] },
        },
        trajectory: 'other',
      },
    ],
    waveformInformation: [],
  }
}
