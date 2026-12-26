import { parseXml } from './parseXml.ts'
import type { XmlElement } from './parseXml.ts'

/**
 * ISMRMRD header with the element names of the ISMRMRD XML schema.
 *
 * Elements that can repeat are arrays, also if empty or with one entry. Dates and times stay strings.
 */
export interface IsmrmrdHeader {
  version?: number
  subjectInformation?: SubjectInformationType
  studyInformation?: StudyInformationType
  measurementInformation?: MeasurementInformationType
  acquisitionSystemInformation?: AcquisitionSystemInformationType
  experimentalConditions: ExperimentalConditionsType
  encoding: EncodingType[]
  sequenceParameters?: SequenceParametersType
  userParameters?: UserParametersType
  waveformInformation: WaveformInformationType[]
}

export interface SubjectInformationType {
  patientName?: string
  patientWeight_kg?: number
  patientHeight_m?: number
  patientID?: string
  patientBirthdate?: string
  patientGender?: string
}

export interface StudyInformationType {
  studyDate?: string
  studyTime?: string
  studyID?: string
  accessionNumber?: number
  referringPhysicianName?: string
  studyDescription?: string
  studyInstanceUID?: string
  bodyPartExamined?: string
}

export interface MeasurementInformationType {
  measurementID?: string
  seriesDate?: string
  seriesTime?: string
  patientPosition: 'HFP' | 'HFS' | 'HFDR' | 'HFDL' | 'FFP' | 'FFS' | 'FFDR' | 'FFDL'
  relativeTablePosition?: ThreeDimensionalFloat
  initialSeriesNumber?: number
  protocolName?: string
  sequenceName?: string
  seriesDescription?: string
  measurementDependency: MeasurementDependencyType[]
  seriesInstanceUIDRoot?: string
  frameOfReferenceUID?: string
  referencedImageSequence?: ReferencedImageSequenceType
}

export interface ThreeDimensionalFloat {
  x: number
  y: number
  z: number
}

export interface MeasurementDependencyType {
  dependencyType: string
  measurementID: string
}

export interface ReferencedImageSequenceType {
  referencedSOPInstanceUID: string[]
}

export interface AcquisitionSystemInformationType {
  systemVendor?: string
  systemModel?: string
  systemFieldStrength_T?: number
  relativeReceiverNoiseBandwidth?: number
  receiverChannels?: number
  coilLabel: CoilLabelType[]
  institutionName?: string
  stationName?: string
  deviceID?: string
  deviceSerialNumber?: string
}

export interface CoilLabelType {
  coilNumber: number
  coilName: string
}

export interface ExperimentalConditionsType {
  H1resonanceFrequency_Hz: number
}

export interface EncodingType {
  encodedSpace: EncodingSpaceType
  reconSpace: EncodingSpaceType
  encodingLimits: EncodingLimitsType
  trajectory: 'cartesian' | 'epi' | 'radial' | 'goldenangle' | 'spiral' | 'other'
  trajectoryDescription?: TrajectoryDescriptionType
  parallelImaging?: ParallelImagingType
  echoTrainLength?: number
}

export interface EncodingSpaceType {
  matrixSize: MatrixSizeType
  fieldOfView_mm: FieldOfViewMm
}

export type MatrixSizeType = ThreeDimensionalFloat

export type FieldOfViewMm = ThreeDimensionalFloat

export type EncodingLimitsType = Partial<Record<EncodingLimitName, LimitType>>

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

export interface LimitType {
  minimum: number
  maximum: number
  center: number
}

export interface TrajectoryDescriptionType {
  identifier: string
  userParameterLong: UserParameterLongType[]
  userParameterDouble: UserParameterDoubleType[]
  userParameterString: UserParameterStringType[]
  comment?: string
}

export interface UserParameterLongType {
  name: string
  value: number
}

export interface UserParameterDoubleType {
  name: string
  value: number
}

export interface UserParameterStringType {
  name: string
  value: string
}

export interface ParallelImagingType {
  accelerationFactor: AccelerationFactorType
  calibrationMode?: 'embedded' | 'interleaved' | 'separate' | 'external' | 'other'
  interleavingDimension?: 'phase' | 'repetition' | 'contrast' | 'average' | 'other'
  multiband?: MultibandType
}

export interface AccelerationFactorType {
  kspace_encoding_step_1: number
  kspace_encoding_step_2: number
}

export interface MultibandType {
  spacing: MultibandSpacingType[]
  deltaKz: number
  multiband_factor: number
  calibration: 'separable2D' | 'full3D' | 'other'
  calibration_encoding: number
}

export interface MultibandSpacingType {
  dZ: number[]
}

export interface SequenceParametersType {
  TR: number[]
  TE: number[]
  TI: number[]
  flipAngle_deg: number[]
  sequence_type?: string
  echo_spacing: number[]
  diffusionDimension?: Exclude<EncodingLimitName, `kspace${string}`>
  diffusion: DiffusionType[]
  diffusionScheme?: string
}

export interface DiffusionType {
  gradientDirection: GradientDirectionType
  bvalue: number
}

export interface GradientDirectionType {
  rl: number
  ap: number
  fh: number
}

export interface UserParametersType {
  userParameterLong: UserParameterLongType[]
  userParameterDouble: UserParameterDoubleType[]
  userParameterString: UserParameterStringType[]
  userParameterBase64: UserParameterBase64Type[]
}

export interface UserParameterBase64Type {
  name: string
  value: Uint8Array
}

export interface WaveformInformationType {
  waveformName: string
  waveformType: 'ecg' | 'pulse' | 'respiratory' | 'trigger' | 'gradientwaveform' | 'other'
  userParameters: UserParametersType
}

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
 * not part of the schema are kept as strings or objects, and as arrays if they repeat.
 */
export function parseIsmrmrdHeader(xml: string): IsmrmrdHeader {
  return convert(parseXml(xml), 'ismrmrdHeader') as IsmrmrdHeader
}
