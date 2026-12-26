import { parseXml } from './parseXml.ts'
import type { XmlElement } from './parseXml.ts'

/**
 * ISMRMRD header with the element names of the ISMRMRD XML schema.
 *
 * Elements that can repeat are arrays, also if empty or with one entry. Dates and times stay strings.
 */
export interface IsmrmrdHeader {
  /** Version of the ISMRMRD schema. */
  version?: number
  /** Information on the subject. */
  subjectInformation?: SubjectInformationType
  /** Information on the study. */
  studyInformation?: StudyInformationType
  /** Information on the measurement, e.g. patient position and protocol name. */
  measurementInformation?: MeasurementInformationType
  /** Information on the scanner, e.g. vendor, model and receiver channels. */
  acquisitionSystemInformation?: AcquisitionSystemInformationType
  /** Experimental conditions: the resonance frequency. */
  experimentalConditions: ExperimentalConditionsType
  /** The encodings of k-space. Most files have one. */
  encoding: EncodingType[]
  /** Sequence parameters, e.g. echo and repetition times. */
  sequenceParameters?: SequenceParametersType
  /** User defined parameters. */
  userParameters?: UserParametersType
  /** Descriptions of the stored waveforms. */
  waveformInformation: WaveformInformationType[]
}

/** Information on the subject. */
export interface SubjectInformationType {
  /** Name of the patient. */
  patientName?: string
  /** Weight of the patient [kg]. */
  patientWeight_kg?: number
  /** Height of the patient [m]. */
  patientHeight_m?: number
  /** ID of the patient. */
  patientID?: string
  /** Date of birth as `YYYY-MM-DD`. */
  patientBirthdate?: string
  /** Gender of the patient: `M`, `F` or `O`. */
  patientGender?: string
}

/** Information on the study. */
export interface StudyInformationType {
  /** Date of the study as `YYYY-MM-DD`. */
  studyDate?: string
  /** Time of the study as `hh:mm:ss`. */
  studyTime?: string
  /** ID of the study. */
  studyID?: string
  /** Accession number of the study. */
  accessionNumber?: number
  /** Name of the referring physician. */
  referringPhysicianName?: string
  /** Description of the study. */
  studyDescription?: string
  /** DICOM UID of the study. */
  studyInstanceUID?: string
  /** Examined body part. */
  bodyPartExamined?: string
}

/** Information on the measurement. */
export interface MeasurementInformationType {
  /** ID of the measurement. */
  measurementID?: string
  /** Date of the series as `YYYY-MM-DD`. */
  seriesDate?: string
  /** Time of the series as `hh:mm:ss`. */
  seriesTime?: string
  /** Position of the patient in the scanner, e.g. `HFS` for head first supine. */
  patientPosition: 'HFP' | 'HFS' | 'HFDR' | 'HFDL' | 'FFP' | 'FFS' | 'FFDR' | 'FFDL'
  /** Position of the patient table relative to its reference position. */
  relativeTablePosition?: ThreeDimensionalFloat
  /** Number of the first series of the measurement. */
  initialSeriesNumber?: number
  /** Name of the acquisition protocol. */
  protocolName?: string
  /** Name of the sequence. */
  sequenceName?: string
  /** Description of the series. */
  seriesDescription?: string
  /** Measurements this measurement depends on. */
  measurementDependency: MeasurementDependencyType[]
  /** Root of the DICOM UIDs of the series. */
  seriesInstanceUIDRoot?: string
  /** DICOM UID of the frame of reference. */
  frameOfReferenceUID?: string
  /** Images referenced by the measurement. */
  referencedImageSequence?: ReferencedImageSequenceType
}

/** Three numbers for the directions x, y and z. */
export interface ThreeDimensionalFloat {
  /** Value along x. */
  x: number
  /** Value along y. */
  y: number
  /** Value along z. */
  z: number
}

/** A measurement this measurement depends on, e.g. a noise or calibration scan. */
export interface MeasurementDependencyType {
  /** Kind of the dependency, e.g. `Noise`. */
  dependencyType: string
  /** ID of the measurement that is depended on. */
  measurementID: string
}

/** Images that are referenced by the measurement. */
export interface ReferencedImageSequenceType {
  /** DICOM UIDs of the referenced images. */
  referencedSOPInstanceUID: string[]
}

/** Information on the scanner. */
export interface AcquisitionSystemInformationType {
  /** Vendor of the scanner. */
  systemVendor?: string
  /** Model of the scanner. */
  systemModel?: string
  /** Field strength [T]. */
  systemFieldStrength_T?: number
  /** Noise bandwidth of the receiver relative to the sampling bandwidth. */
  relativeReceiverNoiseBandwidth?: number
  /** Number of receiver channels. */
  receiverChannels?: number
  /** Names of the receiver coil elements. */
  coilLabel: CoilLabelType[]
  /** Name of the institution. */
  institutionName?: string
  /** Name of the scanner station. */
  stationName?: string
  /** ID of the device. */
  deviceID?: string
  /** Serial number of the device. */
  deviceSerialNumber?: string
}

/** Name of a receiver coil element. */
export interface CoilLabelType {
  /** Number of the coil element. */
  coilNumber: number
  /** Name of the coil element. */
  coilName: string
}

/** Experimental conditions of the measurement. */
export interface ExperimentalConditionsType {
  /** Resonance frequency of hydrogen nuclei [Hz]. */
  H1resonanceFrequency_Hz: number
}

/** One encoding of k-space: encoded and reconstructed space, limits of the counters and the trajectory. */
export interface EncodingType {
  /** Matrix and field of view of the encoded k-space. */
  encodedSpace: EncodingSpaceType
  /** Matrix and field of view of the reconstructed image. */
  reconSpace: EncodingSpaceType
  /** Ranges of the encoding counters. */
  encodingLimits: EncodingLimitsType
  /** Kind of the trajectory. */
  trajectory: 'cartesian' | 'epi' | 'radial' | 'goldenangle' | 'spiral' | 'other'
  /** Parameters of the trajectory. */
  trajectoryDescription?: TrajectoryDescriptionType
  /** Parallel imaging parameters. */
  parallelImaging?: ParallelImagingType
  /** Number of echoes of an echo train. */
  echoTrainLength?: number
}

/** Matrix size and field of view of an encoded or reconstructed space. */
export interface EncodingSpaceType {
  /** Number of points along x, y and z. */
  matrixSize: MatrixSizeType
  /** Field of view along x, y and z [mm]. */
  fieldOfView_mm: FieldOfViewMm
}

/** Number of points along x, y and z. */
export type MatrixSizeType = ThreeDimensionalFloat

/** Field of view along x, y and z [mm]. */
export type FieldOfViewMm = ThreeDimensionalFloat

/** Limits of the encoding counters, for the counters that the header describes. */
export type EncodingLimitsType = Partial<Record<EncodingLimitName, LimitType>>

/** Name of an encoding counter in the encoding limits. */
export type EncodingLimitName =
  | 'kspace_encoding_step_0'
  | 'kspace_encoding_step_1'
  | 'kspace_encoding_step_2'
  | 'average'
  | 'slice'
  | 'contrast'
  | 'phase'
  | 'repetition'
  | 'set'
  | 'segment'
  | `user_${0 | 1 | 2 | 3 | 4 | 5 | 6 | 7}`

/** Range of an encoding counter. */
export interface LimitType {
  /** Smallest value of the counter. */
  minimum: number
  /** Largest value of the counter. */
  maximum: number
  /** Value of the counter at the k-space center. */
  center: number
}

/** Description of a trajectory by user defined parameters. */
export interface TrajectoryDescriptionType {
  /** Name of the trajectory. */
  identifier: string
  /** Integer parameters of the trajectory. */
  userParameterLong: UserParameterLongType[]
  /** Floating point parameters of the trajectory. */
  userParameterDouble: UserParameterDoubleType[]
  /** Text parameters of the trajectory. */
  userParameterString: UserParameterStringType[]
  /** Free text comment. */
  comment?: string
}

/** User defined integer parameter. */
export interface UserParameterLongType {
  /** Name of the parameter. */
  name: string
  /** Value of the parameter. */
  value: number
}

/** User defined floating point parameter. */
export interface UserParameterDoubleType {
  /** Name of the parameter. */
  name: string
  /** Value of the parameter. */
  value: number
}

/** User defined text parameter. */
export interface UserParameterStringType {
  /** Name of the parameter. */
  name: string
  /** Value of the parameter. */
  value: string
}

/** Parallel imaging parameters of an encoding. */
export interface ParallelImagingType {
  /** Acceleration factors along the phase encoding directions. */
  accelerationFactor: AccelerationFactorType
  /** How the calibration data were acquired. */
  calibrationMode?: 'embedded' | 'interleaved' | 'separate' | 'external' | 'other'
  /** Dimension along which the undersampling pattern is interleaved. */
  interleavingDimension?: 'phase' | 'repetition' | 'contrast' | 'average' | 'other'
  /** Parameters of a simultaneous multi-slice acquisition. */
  multiband?: MultibandType
}

/** Acceleration factors along the two phase encoding directions. */
export interface AccelerationFactorType {
  /** Acceleration along the first phase encoding direction. */
  kspace_encoding_step_1: number
  /** Acceleration along the second phase encoding direction. */
  kspace_encoding_step_2: number
}

/** Parameters of a simultaneous multi-slice (multiband) acquisition. */
export interface MultibandType {
  /** Distances between the simultaneously excited slices. */
  spacing: MultibandSpacingType[]
  /** Step of the slice encoding in k-space. */
  deltaKz: number
  /** Number of simultaneously excited slices. */
  multiband_factor: number
  /** Kind of the calibration. */
  calibration: 'separable2D' | 'full3D' | 'other'
  /** Number of the encoding that holds the calibration data. */
  calibration_encoding: number
}

/** Distances between the simultaneously excited slices. */
export interface MultibandSpacingType {
  /** Distances between the slices. */
  dZ: number[]
}

/** Sequence parameters. Times are in ms. */
export interface SequenceParametersType {
  /** Repetition times [ms]. */
  TR: number[]
  /** Echo times [ms]. */
  TE: number[]
  /** Inversion times [ms]. */
  TI: number[]
  /** Flip angles [degree]. */
  flipAngle_deg: number[]
  /** Type of the sequence, e.g. `Flash`. */
  sequence_type?: string
  /** Echo spacings [ms]. */
  echo_spacing: number[]
  /** Encoding counter that counts the diffusion weightings. */
  diffusionDimension?: Exclude<EncodingLimitName, `kspace${string}`>
  /** The diffusion weightings. */
  diffusion: DiffusionType[]
  /** Name of the diffusion scheme. */
  diffusionScheme?: string
}

/** A diffusion weighting. */
export interface DiffusionType {
  /** Direction of the diffusion gradient. */
  gradientDirection: GradientDirectionType
  /** b-value [s/mm^2]. */
  bvalue: number
}

/** Direction of a diffusion gradient in patient coordinates. */
export interface GradientDirectionType {
  /** Component in right-left direction. */
  rl: number
  /** Component in anterior-posterior direction. */
  ap: number
  /** Component in foot-head direction. */
  fh: number
}

/** User defined parameters. */
export interface UserParametersType {
  /** Integer parameters. */
  userParameterLong: UserParameterLongType[]
  /** Floating point parameters. */
  userParameterDouble: UserParameterDoubleType[]
  /** Text parameters. */
  userParameterString: UserParameterStringType[]
  /** Binary parameters. */
  userParameterBase64: UserParameterBase64Type[]
}

/** User defined binary parameter, which is base64 encoded in the XML. */
export interface UserParameterBase64Type {
  /** Name of the parameter. */
  name: string
  /** Decoded bytes of the parameter. */
  value: Uint8Array
}

/** Description of a waveform stored with the acquisitions. */
export interface WaveformInformationType {
  /** Name of the waveform. */
  waveformName: string
  /** Kind of the waveform. */
  waveformType: 'ecg' | 'pulse' | 'respiratory' | 'trigger' | 'gradientwaveform' | 'other'
  /** User defined parameters of the waveform. */
  userParameters: UserParametersType
}

/** Names of the encoding counters of the schema. */
const LIMITS = ['kspace_encoding_step_0', 'kspace_encoding_step_1', 'kspace_encoding_step_2', 'average', 'slice', 'contrast']
  .concat(['phase', 'repetition', 'set', 'segment'])
  .concat(Array.from({ length: 8 }, (_, i) => `user_${i}`))

/** Child elements of the complex types of the schema: 'number', 'string', 'base64' or a complex type; '[]' if repeated. */
const SCHEMA: Record<string, Record<string, string>> = {
  ismrmrdHeader: {
    version: 'number', subjectInformation: 'subjectInformationType', studyInformation: 'studyInformationType',
    measurementInformation: 'measurementInformationType',
    acquisitionSystemInformation: 'acquisitionSystemInformationType',
    experimentalConditions: 'experimentalConditionsType', encoding: 'encodingType[]',
    sequenceParameters: 'sequenceParametersType', userParameters: 'userParametersType',
    waveformInformation: 'waveformInformationType[]',
  },
  subjectInformationType: {
    patientName: 'string', patientWeight_kg: 'number', patientHeight_m: 'number', patientID: 'string',
    patientBirthdate: 'string', patientGender: 'string',
  },
  studyInformationType: {
    studyDate: 'string', studyTime: 'string', studyID: 'string', accessionNumber: 'number',
    referringPhysicianName: 'string', studyDescription: 'string', studyInstanceUID: 'string',
    bodyPartExamined: 'string',
  },
  measurementInformationType: {
    measurementID: 'string', seriesDate: 'string', seriesTime: 'string', patientPosition: 'string',
    relativeTablePosition: 'threeDimensionalFloat', initialSeriesNumber: 'number', protocolName: 'string',
    sequenceName: 'string', seriesDescription: 'string', measurementDependency: 'measurementDependencyType[]',
    seriesInstanceUIDRoot: 'string', frameOfReferenceUID: 'string',
    referencedImageSequence: 'referencedImageSequenceType',
  },
  threeDimensionalFloat: { x: 'number', y: 'number', z: 'number' },
  measurementDependencyType: { dependencyType: 'string', measurementID: 'string' },
  referencedImageSequenceType: { referencedSOPInstanceUID: 'string[]' },
  acquisitionSystemInformationType: {
    systemVendor: 'string', systemModel: 'string', systemFieldStrength_T: 'number',
    relativeReceiverNoiseBandwidth: 'number', receiverChannels: 'number', coilLabel: 'coilLabelType[]',
    institutionName: 'string', stationName: 'string', deviceID: 'string', deviceSerialNumber: 'string',
  },
  coilLabelType: { coilNumber: 'number', coilName: 'string' },
  experimentalConditionsType: { H1resonanceFrequency_Hz: 'number' },
  encodingType: {
    encodedSpace: 'encodingSpaceType', reconSpace: 'encodingSpaceType', encodingLimits: 'encodingLimitsType',
    trajectory: 'string', trajectoryDescription: 'trajectoryDescriptionType', parallelImaging: 'parallelImagingType',
    echoTrainLength: 'number',
  },
  encodingSpaceType: { matrixSize: 'matrixSizeType', fieldOfView_mm: 'fieldOfViewMm' },
  matrixSizeType: { x: 'number', y: 'number', z: 'number' },
  fieldOfViewMm: { x: 'number', y: 'number', z: 'number' },
  encodingLimitsType: Object.fromEntries(LIMITS.map((name) => [name, 'limitType'])),
  limitType: { minimum: 'number', maximum: 'number', center: 'number' },
  trajectoryDescriptionType: {
    identifier: 'string', userParameterLong: 'userParameterLongType[]',
    userParameterDouble: 'userParameterDoubleType[]', userParameterString: 'userParameterStringType[]',
    comment: 'string',
  },
  userParameterLongType: { name: 'string', value: 'number' },
  userParameterDoubleType: { name: 'string', value: 'number' },
  userParameterStringType: { name: 'string', value: 'string' },
  parallelImagingType: {
    accelerationFactor: 'accelerationFactorType', calibrationMode: 'string', interleavingDimension: 'string',
    multiband: 'multibandType',
  },
  accelerationFactorType: { kspace_encoding_step_1: 'number', kspace_encoding_step_2: 'number' },
  multibandType: {
    spacing: 'multibandSpacingType[]', deltaKz: 'number', multiband_factor: 'number', calibration: 'string',
    calibration_encoding: 'number',
  },
  multibandSpacingType: { dZ: 'number[]' },
  sequenceParametersType: {
    TR: 'number[]', TE: 'number[]', TI: 'number[]', flipAngle_deg: 'number[]', sequence_type: 'string',
    echo_spacing: 'number[]', diffusionDimension: 'string', diffusion: 'diffusionType[]', diffusionScheme: 'string',
  },
  diffusionType: { gradientDirection: 'gradientDirectionType', bvalue: 'number' },
  gradientDirectionType: { rl: 'number', ap: 'number', fh: 'number' },
  userParametersType: {
    userParameterLong: 'userParameterLongType[]', userParameterDouble: 'userParameterDoubleType[]',
    userParameterString: 'userParameterStringType[]', userParameterBase64: 'userParameterBase64Type[]',
  },
  userParameterBase64Type: { name: 'string', value: 'base64' },
  waveformInformationType: { waveformName: 'string', waveformType: 'string', userParameters: 'userParametersType' },
}

/** Convert an XML element to the value of the schema type `type`; elements outside of the schema by their content. */
function convert(element: XmlElement, type: string): unknown {
  const text = element.text.trim()
  // an empty tag has no value
  if (type === 'number') return text === '' ? undefined : Number(text)
  if (type === 'base64') return Uint8Array.from(atob(text), (c) => c.charCodeAt(0))
  if (type === 'string' || (!(type in SCHEMA) && !element.children.length)) return text
  const fields = SCHEMA[type] ?? {}
  const result: Record<string, unknown> = {}
  for (const [name, spec] of Object.entries(fields)) {
    if (spec.endsWith('[]')) result[name] = []
  }
  for (const child of element.children) {
    const spec = fields[child.name] ?? ''
    const value = convert(child, spec.replace('[]', ''))
    if (spec.endsWith('[]')) (result[child.name] as unknown[]).push(value)
    else if (!spec && child.name in result) result[child.name] = [result[child.name]].flat().concat([value])
    else result[child.name] = value
  }
  return result
}

/**
 * Parse the XML of an ISMRMRD header.
 *
 * Numbers of the schema become numbers, base64 values bytes, and all other values strings. Elements that are
 * not part of the schema are kept as strings or objects, and as arrays if they repeat. The header is not
 * validated against the schema.
 *
 * @param xml - XML text of the header.
 * @returns The header, with empty arrays for missing elements that can repeat.
 */
export function parseIsmrmrdHeader(xml: string): IsmrmrdHeader {
  return convert(parseXml(xml), 'ismrmrdHeader') as IsmrmrdHeader
}
