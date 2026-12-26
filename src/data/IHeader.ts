import { Tensor, tidy, zeros } from '../tensor/index.ts'
import { reduceRepeat } from '../utils/reduceRepeat.ts'
import { PhysiologyTimestamps } from './AcqInfo.ts'
import type { AcqIdx } from './AcqInfo.ts'
import { Dataclass, registerMr2 } from './Dataclass.ts'
import type { KHeader } from './KHeader.ts'
import { Rotation } from './Rotation.ts'
import { SpatialDimension } from './SpatialDimension.ts'

/** Shape of the default values of the header fields. */
const SHAPE = [1, 1, 1, 1, 1]
/** A zero index. */
const intFactory = (): Tensor => zeros(SHAPE, 'int32')
/** A position at the origin. */
const positionFactory = (): SpatialDimension<Tensor> => new SpatialDimension(zeros(SHAPE), zeros(SHAPE), zeros(SHAPE))
/** Number of elements of a shape. */
const numel = (shape: readonly number[]): number => shape.reduce((a, b) => a * b, 1)

/**
 * Replace dimensions along which the values repeat by singletons, for a value of an image header. Reads values
 * back.
 *
 * @param value - Value with the shape `(*other, coils, k2, k1, k0)` of the acquisitions. A list is copied.
 * @returns The value with singletons along repeated dimensions, i.e. of shape `(*other, 1, 1, 1, 1)`.
 * @throws If the values still vary along the coil dimension or one of the last three dimensions.
 */
export async function tryReduceRepeat<T extends Tensor | Rotation | SpatialDimension<Tensor> | number[]>(value: T): Promise<T> {
  if (Array.isArray(value)) return [...value] as T
  if (value instanceof Tensor) {
    const reduced = await reduceRepeat(value, 1e-6)
    if (numel(reduced.shape.slice(-4)) === 1) return reduced as T
  } else if (value instanceof Rotation) {
    const matrix = tidy(() => value.asMatrix())
    const reduced = await reduceRepeat(
      matrix,
      1e-4,
      matrix.shape.slice(0, -1).map((_, d) => d),
    )
    const rotation = tidy(() => Rotation.fromMatrix(reduced))
    matrix.dispose()
    reduced.dispose()
    if (numel(reduced.shape.slice(-5, -2)) === 1) return rotation as T
  } else {
    const reduced = await value.reduceRepeats(1e-6)
    if (numel(reduced.shape.slice(-4)) === 1) return reduced as T
  }
  throw new Error('Dimension mismatch. A value of the header, such as the slice orientation or position, differs between the readouts of one image.')
}

/** Names of the image counters. */
const IDX = ['average', 'slice', 'contrast', 'phase', 'repetition', 'set', 'user0', 'user1', 'user2', 'user3', 'user4', 'user5', 'user6', 'user7'] as const
/** Name of a counter of `ImageIdx`. */
export type ImageIdxName = (typeof IDX)[number]

/**
 * Indices of each slice or volume.
 *
 * The counters describe the use of each slice or volume in the image data; see the MRD image specification [1]
 * for more information. All tensors are int32 with shape `(*other, coils=1, z=1, y=1, x=1)`.
 *
 * References:
 * - [1] MRD Image Specification https://ismrmrd.readthedocs.io/en/latest/mrd_image_data.html
 */
export class ImageIdx extends Dataclass implements Record<ImageIdxName, Tensor> {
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
  /** User index 0. */
  user0!: Tensor
  /** User index 1. */
  user1!: Tensor
  /** User index 2. */
  user2!: Tensor
  /** User index 3. */
  user3!: Tensor
  /** User index 4. */
  user4!: Tensor
  /** User index 5. */
  user5!: Tensor
  /** User index 6. */
  user6!: Tensor
  /** User index 7. */
  user7!: Tensor

  /**
   * @param fields - Counters by name. Counters that are not given are zero.
   */
  constructor(fields: Partial<Record<ImageIdxName, Tensor>> = {}) {
    super()
    for (const name of IDX) this[name] = fields[name] ?? intFactory()
  }

  /**
   * Create from acquisition indices. Reads values back.
   *
   * This copies the indices except `k1`, `k2` and `segment`, which are not used in the image header.
   *
   * @param idx - Acquisition indices.
   * @returns The image indices.
   * @throws If an index differs between the readouts of one image.
   */
  static async fromAcqidx(idx: AcqIdx): Promise<ImageIdx> {
    const reduced = await Promise.all(IDX.map(async (name) => [name, await tryReduceRepeat(idx[name])]))
    return new ImageIdx(Object.fromEntries(reduced))
  }
}

/** The fields of an `IHeader`, as taken by its constructor. Only the resolution is required. */
export interface IHeaderFields {
  /** Pixel spacing [m/px]. */
  resolution: SpatialDimension<number>
  /** Echo time [s]. */
  te?: number[] | Tensor
  /** Inversion time [s]. */
  ti?: number[] | Tensor
  /** Flip angle [rad]. */
  fa?: number[] | Tensor
  /** Repetition time [s]. */
  tr?: number[] | Tensor
  /** Miscellaneous parameters. */
  misc?: Record<string, unknown>
  /** Center of the image or volume, in LPS coordinates relative to the isocenter [m]. Default: the origin. */
  position?: SpatialDimension<Tensor>
  /** Orientation of the image or volume: the slice, phase and readout directions. Default: the identity. */
  orientation?: Rotation
  /** Offset position of the patient table, in LPS coordinates [m]. Default: zero. */
  patientTablePosition?: SpatialDimension<Tensor>
  /** Clock time stamp of the slice or volume [s]. */
  acquisitionTimeStamp?: Tensor
  /** Time stamps relative to physiological triggering, e.g. ECG [s]. */
  physiologyTimeStamps?: PhysiologyTimestamps
  /** Image counters that describe the use of each slice or volume. */
  idx?: ImageIdx
  /** Date and time of the image. */
  datetime?: Date
}

/**
 * MR image data header.
 *
 * Tensors have shape `(*other, coils=1, z=1, y=1, x=1)`: one value per image or volume. The timing parameters are
 * tensors of that shape, or lists if they are not assigned to images; an empty list means unknown. Reading the
 * header from DICOM files is not available.
 */
export class IHeader extends Dataclass implements IHeaderFields {
  /** Pixel spacing [m/px]. */
  resolution: SpatialDimension<number>
  /** Echo time [s]. */
  te: number[] | Tensor
  /** Inversion time [s]. */
  ti: number[] | Tensor
  /** Flip angle [rad]. */
  fa: number[] | Tensor
  /** Repetition time [s]. */
  tr: number[] | Tensor
  /** Miscellaneous parameters. */
  misc: Record<string, unknown>
  /** Center of the image or volume, in LPS coordinates relative to the isocenter [m]. */
  position: SpatialDimension<Tensor>
  /** Orientation of the image or volume: the slice, phase and readout directions. */
  orientation: Rotation
  /** Offset position of the patient table, in LPS coordinates [m]. */
  patientTablePosition: SpatialDimension<Tensor>
  /** Clock time stamp of the slice or volume [s]. */
  acquisitionTimeStamp: Tensor
  /** Time stamps relative to physiological triggering, e.g. ECG [s]. */
  physiologyTimeStamps: PhysiologyTimestamps
  /** Image counters that describe the use of each slice or volume. */
  idx: ImageIdx
  /** Date and time of the image. */
  datetime?: Date

  /**
   * @param fields - The fields of the header. Fields that are not given get their default.
   */
  constructor(fields: IHeaderFields) {
    super()
    this.resolution = fields.resolution
    this.te = fields.te ?? []
    this.ti = fields.ti ?? []
    this.fa = fields.fa ?? []
    this.tr = fields.tr ?? []
    this.misc = fields.misc ?? {}
    this.position = fields.position ?? positionFactory()
    this.orientation = fields.orientation ?? Rotation.identity(SHAPE)
    this.patientTablePosition = fields.patientTablePosition ?? positionFactory()
    this.acquisitionTimeStamp = fields.acquisitionTimeStamp ?? zeros(SHAPE)
    this.physiologyTimeStamps = fields.physiologyTimeStamps ?? new PhysiologyTimestamps()
    this.idx = fields.idx ?? new ImageIdx()
    this.datetime = fields.datetime
  }

  /**
   * Create an image header from the header of the k-space data the image was reconstructed from. Reads values
   * back.
   *
   * The resolution is the field of view of the reconstruction divided by its matrix. Time stamps are averaged
   * over the readouts of an image. Orientation, position, timing parameters and indices have to be the same for
   * all readouts of an image.
   *
   * @param header - Header of the k-space data, which holds the required meta data.
   * @returns The image header.
   * @throws If a value differs between the readouts of one image.
   */
  static async fromKHeader(header: KHeader): Promise<IHeader> {
    const info = header.acqInfo
    const meanTime = async (time: Tensor): Promise<Tensor> => {
      const mean = tidy(() => time.mean([-1, -2, -3], true))
      const reduced = await tryReduceRepeat(mean)
      mean.dispose()
      return reduced
    }
    const physiology = info.physiologyTimeStamps
    const [te, ti, fa, tr, orientation, position, patientTablePosition, acquisitionTimeStamp, time0, time1, time2, idx] = await Promise.all([
      tryReduceRepeat(header.te),
      tryReduceRepeat(header.ti),
      tryReduceRepeat(header.fa),
      tryReduceRepeat(header.tr),
      tryReduceRepeat(info.orientation),
      tryReduceRepeat(info.position),
      tryReduceRepeat(info.patientTablePosition),
      meanTime(info.acquisitionTimeStamp),
      meanTime(physiology.timestamp0),
      meanTime(physiology.timestamp1),
      meanTime(physiology.timestamp2),
      ImageIdx.fromAcqidx(info.idx),
    ])
    return new IHeader({
      resolution: header.reconFov.div(header.reconMatrix),
      te,
      ti,
      fa,
      tr,
      orientation,
      position,
      patientTablePosition,
      acquisitionTimeStamp,
      physiologyTimeStamps: new PhysiologyTimestamps(time0, time1, time2),
      idx,
      datetime: header.datetime,
    })
  }
}

registerMr2('ImageIdx', (fields) => new ImageIdx(fields))
registerMr2('IHeader', (fields) => new IHeader(fields as IHeaderFields))
