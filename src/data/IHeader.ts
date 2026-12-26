import { Tensor, tidy, zeros } from '../tensor/index.ts'
import { reduceRepeat } from '../utils/reduceRepeat.ts'
import { PhysiologyTimestamps } from './AcqInfo.ts'
import type { AcqIdx } from './AcqInfo.ts'
import { Dataclass, registerMr2 } from './Dataclass.ts'
import type { KHeader } from './KHeader.ts'
import { Rotation } from './Rotation.ts'
import { SpatialDimension } from './SpatialDimension.ts'

const SHAPE = [1, 1, 1, 1, 1]
const intFactory = (): Tensor => zeros(SHAPE, 'int32')
const positionFactory = (): SpatialDimension<Tensor> => new SpatialDimension(zeros(SHAPE), zeros(SHAPE), zeros(SHAPE))
const numel = (shape: readonly number[]): number => shape.reduce((a, b) => a * b, 1)

/**
 * Replace dimensions along which the values repeat by singletons.
 *
 * Throws if the values still vary along the coil or a spatial dimension.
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

const IDX = ['average', 'slice', 'contrast', 'phase', 'repetition', 'set', 'user0', 'user1', 'user2', 'user3', 'user4', 'user5', 'user6', 'user7'] as const
export type ImageIdxName = (typeof IDX)[number]

/** Indices of each slice or volume. All tensors have shape `(*other, coils=1, z=1, y=1, x=1)`. */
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
  user0!: Tensor
  user1!: Tensor
  user2!: Tensor
  user3!: Tensor
  user4!: Tensor
  user5!: Tensor
  user6!: Tensor
  user7!: Tensor

  constructor(fields: Partial<Record<ImageIdxName, Tensor>> = {}) {
    super()
    for (const name of IDX) this[name] = fields[name] ?? intFactory()
  }

  /** Create from acquisition indices, which have to be the same for all readouts of an image. Reads values back. */
  static async fromAcqidx(idx: AcqIdx): Promise<ImageIdx> {
    const reduced = await Promise.all(IDX.map(async (name) => [name, await tryReduceRepeat(idx[name])]))
    return new ImageIdx(Object.fromEntries(reduced))
  }
}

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
  /** Center of the image or volume [m]. */
  position?: SpatialDimension<Tensor>
  /** Orientation of the image or volume. */
  orientation?: Rotation
  /** Offset position of the patient table [m]. */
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

/** MR image data header. Tensors have shape `(*other, coils=1, z=1, y=1, x=1)`. */
export class IHeader extends Dataclass implements IHeaderFields {
  resolution: SpatialDimension<number>
  te: number[] | Tensor
  ti: number[] | Tensor
  fa: number[] | Tensor
  tr: number[] | Tensor
  misc: Record<string, unknown>
  position: SpatialDimension<Tensor>
  orientation: Rotation
  patientTablePosition: SpatialDimension<Tensor>
  acquisitionTimeStamp: Tensor
  physiologyTimeStamps: PhysiologyTimestamps
  idx: ImageIdx
  datetime?: Date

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
   * Create an image header from the header of the k-space data the image was reconstructed from.
   *
   * Time stamps are averaged over the readouts of an image. Other values have to be the same for all
   * readouts of an image. Reads values back.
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
