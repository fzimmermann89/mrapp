import { Tensor, item } from '../tensor/index.ts'
import { degToRad, lamorFrequencyToMagneticField, mToMm, mmToM, msToS, radToDeg, sToMs } from '../utils/unitConversion.ts'
import { AcqInfo } from './AcqInfo.ts'
import { Dataclass, registerMr2 } from './Dataclass.ts'
import { EncodingLimits, Limits } from './EncodingLimits.ts'
import type { EncodingLimitsName } from './EncodingLimits.ts'
import type { KTrajectory } from './KTrajectory.ts'
import { SpatialDimension } from './SpatialDimension.ts'
import { PatientPosition, TrajectoryType } from './enums.ts'
import type { IsmrmrdHeader } from './ismrmrd/IsmrmrdHeader.ts'
import type { KTrajectoryCalculator } from './trajCalculators/KTrajectoryCalculator.ts'
import type { KTrajectoryIsmrmrd } from './trajCalculators/KTrajectoryIsmrmrd.ts'

/** Value of the text fields that are not known. */
const UNKNOWN = 'unknown'

/**
 * The fields of a `KHeader`, as taken by its constructor. Matrices and fields of view are required.
 *
 * The timing parameters are lists, or tensors of shape `(*other, coils=1, k2, k1, k0)` or broadcastable to it if
 * they differ between the acquisitions; an empty list means unknown.
 */
export interface KHeaderFields {
  /** Dimensions of the reconstruction matrix. */
  reconMatrix: SpatialDimension<number>
  /** Dimensions of the encoded k-space matrix. */
  encodingMatrix: SpatialDimension<number>
  /** Field of view of the reconstructed image [m]. */
  reconFov: SpatialDimension<number>
  /** Field of view of the image encoded by the k-space trajectory [m]. */
  encodingFov: SpatialDimension<number>
  /** Information of the acquisitions (i.e. readout lines). */
  acqInfo?: AcqInfo
  /** Trajectory or source used to construct the k-space coordinates. */
  trajectory?: KTrajectoryCalculator | KTrajectoryIsmrmrd | KTrajectory
  /** Lamor frequency of hydrogen nuclei [Hz]. */
  lamorFrequencyProton?: number
  /** Date and time of the acquisition. */
  datetime?: Date
  /** Echo time [s]. */
  te?: number[] | Tensor
  /** Inversion time [s]. */
  ti?: number[] | Tensor
  /** Flip angle [rad]. */
  fa?: number[] | Tensor
  /** Repetition time [s]. */
  tr?: number[] | Tensor
  /** Echo spacing [s]. */
  echoSpacing?: number[] | Tensor
  /** Number of echoes in a multi-echo acquisition. Default 1. */
  echoTrainLength?: number
  /** Type of sequence. Default `'unknown'`. */
  sequenceType?: string
  /** Scanner model. Default `'unknown'`. */
  model?: string
  /** Scanner vendor. Default `'unknown'`. */
  vendor?: string
  /** Name of the acquisition protocol. Default `'unknown'`. */
  protocolName?: string
  /** Type of trajectory. Default `'other'`. */
  trajectoryType?: TrajectoryType
  /** Measurement ID. Default `'unknown'`. */
  measurementId?: string
  /** Name of the patient. Default `'unknown'`. */
  patientName?: string
  /** Patient position. Default head first supine. */
  patientPosition?: PatientPosition
  /**
   * Miscellaneous parameters. They are for information only; reconstruction algorithms should not rely on them.
   */
  misc?: Record<string, unknown>
}

/** Date and time from an ISMRMRD date `YYYY-MM-DD` and time `hh:mm:ss`, as local time; midnight without a time. */
const parseDateTime = (date: string, time?: string): Date => new Date(`${date.slice(0, 10)}T${time?.match(/^\d{2}:\d{2}:\d{2}(\.\d+)?/)?.[0] ?? '00:00:00'}`)

/**
 * MR raw data header.
 *
 * All information that is not covered by the fields is stored in `misc`. The library does not rely on this
 * information, and it is neither guaranteed to be present nor to be correct.
 */
export class KHeader extends Dataclass implements KHeaderFields {
  /** Dimensions of the reconstruction matrix. */
  reconMatrix: SpatialDimension<number>
  /** Dimensions of the encoded k-space matrix. */
  encodingMatrix: SpatialDimension<number>
  /** Field of view of the reconstructed image [m]. */
  reconFov: SpatialDimension<number>
  /** Field of view of the image encoded by the k-space trajectory [m]. */
  encodingFov: SpatialDimension<number>
  /** Information of the acquisitions (i.e. readout lines). */
  acqInfo: AcqInfo
  /** Trajectory or source used to construct the k-space coordinates. */
  trajectory?: KTrajectoryCalculator | KTrajectoryIsmrmrd | KTrajectory
  /** Lamor frequency of hydrogen nuclei [Hz]. */
  lamorFrequencyProton?: number
  /** Date and time of the acquisition. */
  datetime?: Date
  /** Echo time [s]. */
  te: number[] | Tensor
  /** Inversion time [s]. */
  ti: number[] | Tensor
  /** Flip angle [rad]. */
  fa: number[] | Tensor
  /** Repetition time [s]. */
  tr: number[] | Tensor
  /** Echo spacing [s]. */
  echoSpacing: number[] | Tensor
  /** Number of echoes in a multi-echo acquisition. */
  echoTrainLength: number
  /** Type of sequence. */
  sequenceType: string
  /** Scanner model. */
  model: string
  /** Scanner vendor. */
  vendor: string
  /** Name of the acquisition protocol. */
  protocolName: string
  /** Type of trajectory. */
  trajectoryType: TrajectoryType
  /** Measurement ID. */
  measurementId: string
  /** Name of the patient. */
  patientName: string
  /** Patient position. */
  patientPosition: PatientPosition
  /** Miscellaneous parameters, for information only. */
  misc: Record<string, unknown>

  /**
   * @param fields - The fields of the header. Fields that are not given get their default.
   * @throws If a matrix or a field of view is missing.
   */
  constructor(fields: KHeaderFields) {
    super()
    const missing = (['reconMatrix', 'encodingMatrix', 'reconFov', 'encodingFov'] as const).filter((name) => !fields[name])
    if (missing.length) {
      throw new Error(`Could not create Header. Missing parameters: ${missing.join(', ')}\nConsider setting them via the defaults`)
    }
    this.reconMatrix = fields.reconMatrix
    this.encodingMatrix = fields.encodingMatrix
    this.reconFov = fields.reconFov
    this.encodingFov = fields.encodingFov
    this.acqInfo = fields.acqInfo ?? new AcqInfo()
    this.trajectory = fields.trajectory
    this.lamorFrequencyProton = fields.lamorFrequencyProton
    this.datetime = fields.datetime
    this.te = fields.te ?? []
    this.ti = fields.ti ?? []
    this.fa = fields.fa ?? []
    this.tr = fields.tr ?? []
    this.echoSpacing = fields.echoSpacing ?? []
    this.echoTrainLength = fields.echoTrainLength ?? 1
    this.sequenceType = fields.sequenceType ?? UNKNOWN
    this.model = fields.model ?? UNKNOWN
    this.vendor = fields.vendor ?? UNKNOWN
    this.protocolName = fields.protocolName ?? UNKNOWN
    this.trajectoryType = fields.trajectoryType ?? TrajectoryType.OTHER
    this.measurementId = fields.measurementId ?? UNKNOWN
    this.patientName = fields.patientName ?? UNKNOWN
    this.patientPosition = fields.patientPosition ?? PatientPosition.HFS
    this.misc = fields.misc ?? {}
  }

  /** Flip angle in degree. A warning is logged if the flip angle is not defined. */
  get faDegree(): number[] | Tensor {
    if (!(this.fa instanceof Tensor) && !this.fa.length) console.warn('Flip angle is not defined.')
    return radToDeg(this.fa)
  }

  /**
   * Create a header from an ISMRMRD header and the acquisition information.
   *
   * Times are converted from ms to s, the flip angle from degree to rad and fields of view from mm to m. The
   * parsed ISMRMRD header is kept in `misc`.
   *
   * @param header - ISMRMRD header.
   * @param acqInfo - Acquisition information.
   * @param options.defaults - Values that are used if the information is missing in the header.
   * @param options.overwrite - Values that are used independent of the header.
   * @param options.encodingNumber - Index of the encoding to consider, as an ISMRMRD header can contain several.
   *   Default 0.
   * @returns The header.
   * @throws If the encoding number is out of range, or a matrix or field of view is neither in the header nor in
   *   the defaults.
   */
  static fromIsmrmrd(
    header: IsmrmrdHeader,
    acqInfo: AcqInfo,
    options: { defaults?: Partial<KHeaderFields>; overwrite?: Partial<KHeaderFields>; encodingNumber?: number } = {},
  ): KHeader {
    const { defaults = {}, overwrite = {}, encodingNumber = 0 } = options
    if (!(encodingNumber >= 0 && encodingNumber < header.encoding.length)) {
      throw new Error(`encodingNumber must be between 0 and ${header.encoding.length}`)
    }
    const enc = header.encoding[encodingNumber]
    const parameters: Partial<KHeaderFields> = { ...defaults, lamorFrequencyProton: header.experimentalConditions.H1resonanceFrequency_Hz, acqInfo }
    const sequence = header.sequenceParameters
    if (sequence?.TR?.length) parameters.tr = msToS(sequence.TR)
    if (sequence?.TE?.length) parameters.te = msToS(sequence.TE)
    if (sequence?.TI?.length) parameters.ti = msToS(sequence.TI)
    if (sequence?.flipAngle_deg?.length) parameters.fa = degToRad(sequence.flipAngle_deg)
    if (sequence?.echo_spacing?.length) parameters.echoSpacing = msToS(sequence.echo_spacing)
    if (sequence?.sequence_type !== undefined) parameters.sequenceType = sequence.sequence_type
    if (enc.reconSpace) {
      parameters.reconFov = SpatialDimension.fromXYZ(enc.reconSpace.fieldOfView_mm).map(mmToM)
      parameters.reconMatrix = SpatialDimension.fromXYZ(enc.reconSpace.matrixSize)
    }
    if (enc.encodedSpace) {
      parameters.encodingFov = SpatialDimension.fromXYZ(enc.encodedSpace.fieldOfView_mm).map(mmToM)
      parameters.encodingMatrix = SpatialDimension.fromXYZ(enc.encodedSpace.matrixSize)
    }
    if (enc.echoTrainLength !== undefined) parameters.echoTrainLength = enc.echoTrainLength
    if (Object.values(TrajectoryType).includes(enc.trajectory)) parameters.trajectoryType = enc.trajectory
    const measurement = header.measurementInformation
    const study = header.studyInformation
    const time = measurement?.seriesTime ?? study?.studyTime
    if (measurement?.seriesDate !== undefined) parameters.datetime = parseDateTime(measurement.seriesDate, time)
    else if (study?.studyDate !== undefined) parameters.datetime = parseDateTime(study.studyDate, time)
    if (header.subjectInformation?.patientName !== undefined) parameters.patientName = header.subjectInformation.patientName
    if (measurement?.measurementID !== undefined) parameters.measurementId = measurement.measurementID
    if (measurement?.protocolName !== undefined) parameters.protocolName = measurement.protocolName
    if (measurement && Object.values(PatientPosition).includes(measurement.patientPosition)) parameters.patientPosition = measurement.patientPosition
    const system = header.acquisitionSystemInformation
    if (system?.systemVendor !== undefined) parameters.vendor = system.systemVendor
    if (system?.systemModel !== undefined) parameters.model = system.systemModel
    parameters.misc = structuredClone(header) as unknown as Record<string, unknown>
    return new KHeader({ ...parameters, ...overwrite } as KHeaderFields)
  }

  /**
   * Create an ISMRMRD header. Reads values back.
   *
   * The header is built from the fields only: unlike in the Python package, the ISMRMRD header kept in `misc` is
   * not used. The encoding limits are the smallest and largest acquisition indices, with a center of zero.
   *
   * @returns ISMRMRD header with a single encoding, in the units of ISMRMRD (ms, degree, mm).
   */
  async toIsmrmrd(): Promise<IsmrmrdHeader> {
    const values = async (value: number[] | Tensor): Promise<number[]> => (value instanceof Tensor ? Array.from(await value.data()) : value)
    const pad = (n: number): string => String(n).padStart(2, '0')
    const date = this.datetime
    const limits = await Promise.all(
      this.acqInfo.idx.items().map(async ([name, idx]): Promise<[string, Limits]> => {
        const [min, max] = await Promise.all([item(() => (idx as Tensor).min()), item(() => (idx as Tensor).max())])
        return [name, new Limits(min, max, 0)]
      }),
    )
    const xyz = (value: SpatialDimension<number>): { x: number; y: number; z: number } => ({ x: value.x, y: value.y, z: value.z })
    return {
      experimentalConditions: { H1resonanceFrequency_Hz: Math.trunc(this.lamorFrequencyProton ?? 0) },
      subjectInformation: { patientName: this.patientName },
      measurementInformation: {
        patientPosition: this.patientPosition as Exclude<PatientPosition, 'OTHER'>,
        protocolName: this.protocolName,
        measurementID: this.measurementId,
        seriesTime: date && `${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`,
        seriesDate: date && `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`,
        measurementDependency: [],
      },
      acquisitionSystemInformation: {
        systemModel: this.model,
        systemVendor: this.vendor,
        systemFieldStrength_T: this.lamorFrequencyProton ? lamorFrequencyToMagneticField(this.lamorFrequencyProton) : undefined,
        coilLabel: [],
      },
      sequenceParameters: {
        TR: sToMs(await values(this.tr)),
        TE: sToMs(await values(this.te)),
        TI: sToMs(await values(this.ti)),
        flipAngle_deg: radToDeg(await values(this.fa)),
        echo_spacing: sToMs(await values(this.echoSpacing)),
        sequence_type: this.sequenceType,
        diffusion: [],
      },
      encoding: [
        {
          encodedSpace: { matrixSize: xyz(this.encodingMatrix), fieldOfView_mm: xyz(this.encodingFov.map(mToMm)) },
          reconSpace: { matrixSize: xyz(this.reconMatrix), fieldOfView_mm: xyz(this.reconFov.map(mToMm)) },
          encodingLimits: new EncodingLimits(Object.fromEntries(limits) as Record<EncodingLimitsName, Limits>).toIsmrmrdEncodingLimitsType(),
          trajectory: this.trajectoryType,
        },
      ],
      waveformInformation: [],
    }
  }
}

registerMr2('KHeader', (fields) => new KHeader(fields as KHeaderFields))
