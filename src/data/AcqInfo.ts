import { Tensor, broadcastShapes, tensor, zeros } from '../tensor/index.ts'
import type { DType } from '../tensor/index.ts'
import { Dataclass, registerMr2 } from './Dataclass.ts'
import { Rotation } from './Rotation.ts'
import { SpatialDimension } from './SpatialDimension.ts'
import type { IsmrmrdAcquisitions } from './ismrmrd/readIsmrmrd.ts'

/** Name of a time stamp of an acquisition header. */
export type TimeStampName = 'acquisition_time_stamp' | 'physiology_time_stamp_1' | 'physiology_time_stamp_2' | 'physiology_time_stamp_3'
/** Converts vendor time stamps to seconds, on the host. */
export type ConvertTimeStamp = (timestamp: ArrayLike<number>, name: TimeStampName) => number[]

/** Convert Siemens time stamps (2.5 ms steps) to seconds. */
export const convertTimeStampFromSiemens: ConvertTimeStamp = (timestamp) => Array.from(timestamp, (t) => t * 2.5e-3)
/** Convert a time stamp in seconds to Siemens time steps (2.5 ms). */
export const convertTimeStampToSiemens = (timestamp: number): number => Math.round(timestamp / 2.5e-3)
/** Convert OSI2 time stamps (1 ms steps) to seconds. */
export const convertTimeStampFromOsi2: ConvertTimeStamp = (timestamp) => Array.from(timestamp, (t) => t * 1e-3)
/** Convert a time stamp in seconds to OSI2 time steps (1 ms). */
export const convertTimeStampToOsi2 = (timestamp: number): number => Math.round(timestamp * 1e3)

const SHAPE = [1, 1, 1, 1, 1]
const intFactory = (): Tensor => zeros(SHAPE, 'int32')
const floatFactory = (): Tensor => zeros(SHAPE, 'float32')
const positionFactory = (): SpatialDimension<Tensor> => new SpatialDimension(floatFactory(), floatFactory(), floatFactory())

const IDX = ['k1', 'k2', 'average', 'slice', 'contrast', 'phase', 'repetition', 'set', 'segment'] as const
const USER = [0, 1, 2, 3, 4, 5, 6, 7] as const
export type AcqIdxName = (typeof IDX)[number] | `user${(typeof USER)[number]}`

/** Acquisition indices of each readout. All tensors have shape `(*other, coils=1, k2, k1, k0=1)` or broadcast to it. */
export class AcqIdx extends Dataclass implements Record<AcqIdxName, Tensor> {
  /** First phase encoding. */
  k1!: Tensor
  /** Second phase encoding. */
  k2!: Tensor
  /** Signal average. */
  average!: Tensor
  /** Slice number (multi-slice 2D). */
  slice!: Tensor
  /** Echo number in multi-echo. */
  contrast!: Tensor
  /** Cardiac phase. */
  phase!: Tensor
  /** Counter in repeated/dynamic acquisitions. */
  repetition!: Tensor
  /** Sets of different preparation, e.g. flow encoding, diffusion weighting. */
  set!: Tensor
  /** Counter for segmented acquisitions. */
  segment!: Tensor
  user0!: Tensor
  user1!: Tensor
  user2!: Tensor
  user3!: Tensor
  user4!: Tensor
  user5!: Tensor
  user6!: Tensor
  user7!: Tensor

  constructor(fields: Partial<Record<AcqIdxName, Tensor>> = {}) {
    super()
    for (const name of [...IDX, ...USER.map((k) => `user${k}` as const)]) this[name] = fields[name] ?? intFactory()
    const values = this.tensors()
    try {
      broadcastShapes(...values.map((x) => x.shape))
    } catch {
      throw new Error('The acquisition index dimensions must be broadcastable.')
    }
    if (values.some((x) => x.rank < 5)) throw new Error('The acquisition index tensors should each have at least 5 dimensions.')
  }
}

export type UserValuesName = `float${(typeof USER)[number]}` | `int${(typeof USER)[number]}`

/** User defined values of each readout. */
export class UserValues extends Dataclass implements Record<UserValuesName, Tensor> {
  float0!: Tensor
  float1!: Tensor
  float2!: Tensor
  float3!: Tensor
  float4!: Tensor
  float5!: Tensor
  float6!: Tensor
  float7!: Tensor
  int0!: Tensor
  int1!: Tensor
  int2!: Tensor
  int3!: Tensor
  int4!: Tensor
  int5!: Tensor
  int6!: Tensor
  int7!: Tensor

  constructor(fields: Partial<Record<UserValuesName, Tensor>> = {}) {
    super()
    for (const k of USER) this[`float${k}`] = fields[`float${k}`] ?? floatFactory()
    for (const k of USER) this[`int${k}`] = fields[`int${k}`] ?? intFactory()
  }
}

/** Time stamps relative to physiological triggering, e.g. ECG, in seconds. */
export class PhysiologyTimestamps extends Dataclass {
  timestamp0: Tensor
  timestamp1: Tensor
  timestamp2: Tensor

  constructor(timestamp0: Tensor = floatFactory(), timestamp1: Tensor = floatFactory(), timestamp2: Tensor = floatFactory()) {
    super()
    this.timestamp0 = timestamp0
    this.timestamp1 = timestamp1
    this.timestamp2 = timestamp2
  }
}

export interface AcqInfoFields {
  idx: AcqIdx
  acquisitionTimeStamp: Tensor
  flags: Tensor
  orientation: Rotation
  patientTablePosition: SpatialDimension<Tensor>
  physiologyTimeStamps: PhysiologyTimestamps
  position: SpatialDimension<Tensor>
  sampleTimeUs: Tensor
  user: UserValues
}

/** The fields of ISMRMRD acquisition headers that `AcqInfo` is built from, each one array for all acquisitions. */
export type AcquisitionHeaders = Pick<
  IsmrmrdAcquisitions,
  | 'length'
  | 'flags'
  | 'acquisition_time_stamp'
  | 'physiology_time_stamp'
  | 'sample_time_us'
  | 'position'
  | 'read_dir'
  | 'phase_dir'
  | 'slice_dir'
  | 'patient_table_position'
  | 'idx'
  | 'user_int'
  | 'user_float'
> &
  Partial<Pick<IsmrmrdAcquisitions, 'center_sample' | 'discard_pre' | 'discard_post' | 'number_of_samples' | 'active_channels'>>

/** Header fields with one value per acquisition that can be requested in addition. */
export type AdditionalField = 'center_sample' | 'discard_pre' | 'discard_post' | 'number_of_samples' | 'active_channels'

const isConstant = (values: ArrayLike<number>, tol = 1e-6): boolean => {
  let [low, high] = [Infinity, -Infinity]
  for (let i = 0; i < values.length; i++) {
    low = Math.min(low, values[i])
    high = Math.max(high, values[i])
  }
  return high - low <= tol
}

/** Values of all acquisitions as a tensor `(acquisitions, 1, 1, 1, 1)`, or `(1, 1, 1, 1, 1)` if `reduce` and they are all equal. */
function tensor5d(values: ArrayLike<number>, dtype: DType, reduce = true): Tensor {
  const n = reduce && isConstant(values) ? 1 : values.length
  const data = dtype === 'int32' ? Int32Array.from({ length: n }, (_, i) => values[i]) : Float32Array.from({ length: n }, (_, i) => values[i])
  return tensor(data, { shape: [n, 1, 1, 1, 1], dtype })
}

/** Column `k` of a host array of shape `(acquisitions, count)`. */
const column = (values: ArrayLike<number>, count: number, k: number): number[] => Array.from({ length: values.length / count }, (_, i) => values[i * count + k])

/** A host array `(acquisitions, 3)` in the order (x, y, z) as a `SpatialDimension` of tensors `(acquisitions, 1, 1, 1, 1)`. */
function spatialDimension5d(values: ArrayLike<number>, scale = 1, reduce = true): SpatialDimension<Tensor> {
  const [x, y, z] = [0, 1, 2].map((k) =>
    tensor5d(
      column(values, 3, k).map((v) => v * scale),
      'float32',
      reduce,
    ),
  )
  return new SpatialDimension(z, y, x)
}

/**
 * Acquisition information of each readout.
 *
 * All tensors have shape `(*other, coils=1, k2, k1, k0=1)` or broadcast to it.
 */
export class AcqInfo extends Dataclass implements AcqInfoFields {
  /** Indices describing the acquisitions (i.e. readouts). */
  idx: AcqIdx
  /** Clock time stamp [s] (Siemens: seconds since midnight). */
  acquisitionTimeStamp: Tensor
  /** The lower 32 bits of the bit mask of attributes of the readouts, see `AcqFlags`. */
  flags: Tensor
  /** Rotation describing the orientation of the readout, phase and slice encoding direction. */
  orientation: Rotation
  /** Offset position of the patient table, in LPS coordinates [m]. */
  patientTablePosition: SpatialDimension<Tensor>
  /** Time stamps relative to physiological triggering, e.g. ECG [s]. */
  physiologyTimeStamps: PhysiologyTimestamps
  /** Center of the excited volume, in LPS coordinates relative to isocenter [m]. */
  position: SpatialDimension<Tensor>
  /** Readout bandwidth, as time between samples [us]. */
  sampleTimeUs: Tensor
  /** User defined float or int values. */
  user: UserValues

  constructor(fields: Partial<AcqInfoFields> = {}) {
    super()
    this.idx = fields.idx ?? new AcqIdx()
    this.acquisitionTimeStamp = fields.acquisitionTimeStamp ?? floatFactory()
    this.flags = fields.flags ?? intFactory()
    this.orientation = fields.orientation ?? Rotation.identity(SHAPE)
    this.patientTablePosition = fields.patientTablePosition ?? positionFactory()
    this.physiologyTimeStamps = fields.physiologyTimeStamps ?? new PhysiologyTimestamps()
    this.position = fields.position ?? positionFactory()
    this.sampleTimeUs = fields.sampleTimeUs ?? floatFactory()
    this.user = fields.user ?? new UserValues()
  }

  /**
   * Create from the headers of ISMRMRD acquisitions, given as one host array per header field.
   *
   * Fields have shape `(acquisitions, 1, 1, 1, 1)`, or `(1, 1, 1, 1, 1)` if the value is the same for all
   * acquisitions. Positions are converted to meters and time stamps to seconds by `convertTimeStamp`. The
   * values of `additionalFields` are returned as tensors `(acquisitions, 1, 1, 1, 1)` as well.
   */
  static fromIsmrmrdAcquisitions(acquisitions: AcquisitionHeaders, options?: { convertTimeStamp?: ConvertTimeStamp }): AcqInfo
  static fromIsmrmrdAcquisitions(
    acquisitions: AcquisitionHeaders,
    options: { additionalFields: readonly AdditionalField[]; convertTimeStamp?: ConvertTimeStamp },
  ): [AcqInfo, Tensor[]]
  static fromIsmrmrdAcquisitions(
    acquisitions: AcquisitionHeaders,
    options: { additionalFields?: readonly AdditionalField[]; convertTimeStamp?: ConvertTimeStamp } = {},
  ): AcqInfo | [AcqInfo, Tensor[]] {
    if (acquisitions.length === 0) throw new Error('Acquisition list must not be empty.')
    const convertTimeStamp = options.convertTimeStamp ?? convertTimeStampFromSiemens
    const idx = acquisitions.idx
    const acqIdx = new AcqIdx({
      k1: tensor5d(idx.kspace_encode_step_1, 'int32'),
      k2: tensor5d(idx.kspace_encode_step_2, 'int32'),
      ...Object.fromEntries(IDX.slice(2).map((name) => [name, tensor5d(idx[name as 'average'], 'int32')])),
      ...Object.fromEntries(USER.map((k) => [`user${k}`, tensor5d(column(idx.user, 8, k), 'int32')])),
    })
    const user = new UserValues({
      ...Object.fromEntries(USER.map((k) => [`float${k}`, tensor5d(column(acquisitions.user_float, 8, k), 'float32')])),
      ...Object.fromEntries(USER.map((k) => [`int${k}`, tensor5d(column(acquisitions.user_int, 8, k), 'int32')])),
    })
    const [physiology0, physiology1, physiology2] = [0, 1, 2].map((k) =>
      tensor5d(convertTimeStamp(column(acquisitions.physiology_time_stamp, 3, k), `physiology_time_stamp_${k + 1}` as TimeStampName), 'float32'),
    )
    const directions = [acquisitions.slice_dir, acquisitions.phase_dir, acquisitions.read_dir]
    const sameOrientation = directions.every((direction) => [0, 1, 2].every((k) => isConstant(column(direction, 3, k))))
    const [sliceDir, phaseDir, readDir] = directions.map((direction) =>
      spatialDimension5d(sameOrientation ? Array.from({ length: 3 }, (_, k) => direction[k]) : direction, 1, false),
    )
    const acqInfo = new AcqInfo({
      idx: acqIdx,
      acquisitionTimeStamp: tensor5d(convertTimeStamp(acquisitions.acquisition_time_stamp, 'acquisition_time_stamp'), 'float32'),
      flags: tensor5d(
        Array.from(acquisitions.flags, (flag) => Number(BigInt.asIntN(32, BigInt(flag)))),
        'int32',
      ),
      orientation: Rotation.fromDirections(sliceDir, phaseDir, readDir),
      patientTablePosition: spatialDimension5d(acquisitions.patient_table_position, 1e-6),
      physiologyTimeStamps: new PhysiologyTimestamps(physiology0, physiology1, physiology2),
      position: spatialDimension5d(acquisitions.position, 1e-3),
      sampleTimeUs: tensor5d(acquisitions.sample_time_us, 'float32'),
      user,
    })
    if (!options.additionalFields) return acqInfo
    const additional = options.additionalFields.map((name) => {
      const values = acquisitions[name]
      if (!values) throw new Error(`The acquisitions have no field ${name}`)
      return tensor5d(values, 'int32', false)
    })
    return [acqInfo, additional]
  }
}

registerMr2('AcqIdx', (fields) => new AcqIdx(fields))
registerMr2('UserValues', (fields) => new UserValues(fields))
registerMr2('PhysiologyTimestamps', (fields) => new PhysiologyTimestamps(fields.timestamp0, fields.timestamp1, fields.timestamp2))
registerMr2('AcqInfo', (fields) => new AcqInfo(fields))
