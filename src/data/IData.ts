import { Tensor, arange, tidyAsync } from '../tensor/index.ts'
import { mToMm, radToDeg, sToMs } from '../utils/unitConversion.ts'
import { Dataclass, registerMr2 } from './Dataclass.ts'
import { IHeader } from './IHeader.ts'
import type { KHeader } from './KHeader.ts'
import type { SpatialDimension } from './SpatialDimension.ts'
import { encodeDicom, generateUid } from './dicom.ts'
import type { Dataset } from './dicom.ts'

/** Options of `IData.toDicom` and `IData.toDicomFolder`. */
export interface DicomOptions {
  /** Saved as series description and protocol name in the DICOM files. */
  seriesDescription?: string
  /**
   * If given, the image position is calculated relative to this table position [m]. This ensures that the image
   * position is consistent across different scans even if the patient table has moved.
   */
  referencePatientTablePosition?: SpatialDimension<Tensor>
  /**
   * Slope of the linear scaling of the data. The data are saved as `(data - intercept) / slope`. Default 1. With
   * `'frame'`, each frame has the slope that scales its largest value to 65535 and the files give the values of the
   * image, e.g. relaxation times, also for frames of different magnitude.
   */
  rescaleSlope?: number | 'frame'
  /** Intercept of the linear scaling of the data. Default 0. */
  rescaleIntercept?: number
  /**
   * Scale the data to the range of the stored 16 bit values before the scaling is applied. The largest magnitude of
   * all files becomes 65535, which keeps the contrast between the files. Default `true`, and not used with a slope
   * for each frame.
   */
  normalizeData?: boolean
}

/**
 * MR image data.
 *
 * Images can be created from a tensor and the header of the k-space data they were reconstructed from, loaded
 * from MR2 files and written to DICOM files. Reading of DICOM, NIFTI and BART files is not available.
 */
export class IData extends Dataclass {
  /** Image data with shape `(*other, coils, z, y, x)`, usually complex, in arbitrary units. */
  data: Tensor
  /** Header of the image data, with one entry per image or volume. */
  header: IHeader

  /**
   * @param data - Image data, shape `(*other, coils, z, y, x)`.
   * @param header - Header of the image data.
   */
  constructor(data: Tensor, header: IHeader) {
    super()
    this.data = data
    this.header = header
  }

  /**
   * Root-sum-of-squares of the image data over the coils.
   *
   * @param keepdim - If `true`, the coil dimension is kept as a singleton. If `false` (default), it is removed.
   * @returns Real image of shape `(*other, 1, z, y, x)` if `keepdim` is `true`, otherwise `(*other, z, y, x)`.
   */
  rss(keepdim = false): Tensor {
    return this.data.abs().square().sum(-4, keepdim).sqrt()
  }

  /**
   * Create image data from a tensor and the header of k-space data. Reads values back.
   *
   * @param data - Image data with dimensions (broadcastable to) `(*other, coils, z, y, x)`.
   * @param header - Header of the k-space data, which holds the meta data needed for the image header.
   * @returns The image data, with a header as created by `IHeader.fromKHeader`.
   * @throws If a value of the header differs between the readouts of one image.
   */
  static async fromTensorAndKHeader(data: Tensor, header: KHeader): Promise<IData> {
    return new this(data, await IHeader.fromKHeader(header))
  }

  /**
   * Encode the image data as multi-frame DICOM files. Reads values back.
   *
   * A file holds the magnitude of a 3D volume, of the slices of a multi-slice image, or of 2D images along one
   * other dimension, e.g. cardiac phases: the frames are the last dimension before `y` and `x` that is not a
   * singleton. There is one file for each index of the dimensions before, in C order. Python names them
   * `im_mr2_<index>.dcm`.
   *
   * The magnitude is stored as unsigned 16 bit integers; values outside of their range are clipped with a
   * warning. Position and orientation of each frame, echo time, inversion time, flip angle and repetition time
   * are taken from the header and converted to mm, ms and degree. If a time or the flip angle is a list with
   * several values, the smallest is used with a warning. Patient name and ID are `Unknown`.
   *
   * @param options - See {@link DicomOptions}.
   * @returns The content of the files.
   * @throws If the header varies along the last two dimensions.
   */
  toDicom(options: DicomOptions = {}): Promise<Uint8Array[]> {
    const { seriesDescription, referencePatientTablePosition, rescaleSlope = 1, rescaleIntercept = 0, normalizeData = true } = options
    const shape = this.data.shape
    const mrAcquisitionType = shape.at(-3)! > 1 ? '3D' : '2D'
    const frameDimension = shape.slice(2).map((_, d) => -3 - d).find((d) => shape.at(d)! > 1) ?? -3
    const data = this.data.transpose(frameDimension, -3)
    const { header } = this.swapdims(frameDimension, -3)
    const [numberOfFrames, ny, nx] = data.shape.slice(-3)
    const frames = [...data.shape.slice(0, -3), numberOfFrames, 1, 1]
    const nFiles = frames.reduce((a, b) => a * b) / numberOfFrames
    if (header.shape.slice(-2).some((n) => n !== 1)) throw new Error('Only single image can be saved as a frame.')

    return tidyAsync(async (own) => {
      const host = (value: Tensor): Promise<Float32Array | Int32Array> => own(() => value.expand(frames)).data()
      const xyz = async (value: SpatialDimension<Tensor>): Promise<number[][]> => {
        const [x, y, z] = await Promise.all(value.xyz.map(host))
        return Array.from(x, (_, frame) => [x[frame], y[frame], z[frame]])
      }
      /** Value of a parameter for each frame. A list has to hold a single value. */
      const singleton = async (name: 'te' | 'ti' | 'fa' | 'tr'): Promise<ArrayLike<number> | undefined> => {
        const parameter = header[name]
        if (parameter instanceof Tensor) return host(parameter)
        if (new Set(parameter).size > 1) {
          console.warn(`${name} is not singleton. Using first value. To ensure all values are saved, split data into correct subsets first.`)
        }
        return parameter.length ? new Float32Array(nFiles * numberOfFrames).fill(Math.min(...parameter)) : undefined
      }

      const [sliceDirection, phaseDirection, readoutDirection] = own(() => header.orientation.asDirections())
      const position = own(() => {
        const { resolution } = header
        let center = header.position.sub(readoutDirection.mul((resolution.x * nx) / 2)).sub(phaseDirection.mul((resolution.y * ny) / 2))
        if (mrAcquisitionType === '3D') {
          const offset = arange(numberOfFrames).sub(numberOfFrames / 2).mul(resolution.z).reshape([-1, 1, 1])
          center = center.add(sliceDirection.mul(offset))
        }
        return referencePatientTablePosition ? center.add(header.patientTablePosition.sub(referencePatientTablePosition)) : center
      })
      const [imagePositionPatient, phase, readout, te, ti, fa, tr, pixels] = await Promise.all([
        xyz(position),
        xyz(phaseDirection),
        xyz(readoutDirection),
        singleton('te'),
        singleton('ti'),
        singleton('fa'),
        singleton('tr'),
        own(() => data.abs().transpose()).data() as Promise<Float32Array>,
      ])

      // local time, as the header has it
      const local = header.datetime ?? new Date()
      const timestamp = new Date(local.getTime() - local.getTimezoneOffset() * 60e3)
      const [seriesDate, seriesTime] = timestamp.toISOString().replace(/[-:Z]/g, '').split('T')
      const dataset: Dataset = {
        PatientName: 'Unknown',
        PatientID: 'Unknown',
        PatientSex: 'O',
        Modality: 'MR',
        StudyDescription: 'MRtwo',
        SeriesDate: seriesDate,
        SeriesTime: `${seriesTime}000`,
        ...(seriesDescription ? { SeriesDescription: seriesDescription, ProtocolName: seriesDescription } : {}),
        SeriesInstanceUID: generateUid(),
        PatientPosition: 'HFS',
        MRAcquisitionType: mrAcquisitionType,
        SamplesPerPixel: 1,
        PhotometricInterpretation: 'MONOCHROME2',
        NumberOfFrames: numberOfFrames,
        Rows: nx,
        Columns: ny,
        BitsAllocated: 16,
        BitsStored: 16,
        HighBit: 15,
        PixelRepresentation: 0,
      }
      const optional = (keyword: keyof Dataset, value: number | undefined): Dataset => (value === undefined ? {} : { [keyword]: value })
      // the same for all files to keep the contrast
      const largest = (values: Float32Array): number => values.reduce((a, b) => Math.max(a, b)) || 1
      const frameSize = ny * nx
      const slopes = Array.from({ length: nFiles * numberOfFrames }, (_, frame) =>
        rescaleSlope === 'frame' ? largest(pixels.subarray(frame * frameSize, (frame + 1) * frameSize)) / 65535 : rescaleSlope,
      )
      let factor = 1
      if (normalizeData && rescaleSlope !== 'frame') factor = 65535 / largest(pixels)

      return Array.from({ length: nFiles }, (_, file) => {
        // The directions are swapped compared to the DICOM standard, as in Python.
        const frameInfo = (frame: number): Dataset => ({
          PlanePositionSequence: [{ ImagePositionPatient: mToMm(imagePositionPatient[frame]) }],
          PlaneOrientationSequence: [{ ImageOrientationPatient: [...phase[frame], ...readout[frame]] }],
          MREchoSequence: [optional('EchoTime', te && sToMs(te[frame]))],
          PixelMeasuresSequence: [{ SliceThickness: mToMm(header.resolution.z), PixelSpacing: mToMm([header.resolution.x, header.resolution.y]) }],
          MRTimingAndRelatedParametersSequence: [
            { ...optional('FlipAngle', fa && radToDeg(fa[frame])), ...optional('InversionTime', ti && sToMs(ti[frame])), ...optional('RepetitionTime', tr && sToMs(tr[frame])) },
          ],
          PixelValueTransformationSequence: [{ RescaleSlope: slopes[frame], RescaleIntercept: rescaleIntercept, RescaleType: 'US' }],
        })

        // (frames, rows, columns)
        const first = file * numberOfFrames
        const magnitude = pixels.subarray(first * frameSize, (first + numberOfFrames) * frameSize)
        const pixelData = magnitude.map((v, i) => (v * factor - rescaleIntercept) / slopes[first + Math.floor(i / frameSize)])
        if (pixelData.some((v) => v < 0 || v > 65535)) console.warn('Values outside of the uint16 range will be clipped.')

        return encodeDicom({
          ...dataset,
          SOPInstanceUID: generateUid(),
          PerFrameFunctionalGroupsSequence: Array.from({ length: numberOfFrames }, (_, frame) => frameInfo(file * numberOfFrames + frame)),
          PixelData: Uint16Array.from(pixelData, (v) => Math.min(Math.max(v, 0), 65535)),
        })
      })
    })
  }

  /**
   * Write the image data to DICOM files in a folder. Needs Node.
   *
   * The data are always saved as multi-frame DICOM files `im_mr2_<index>.dcm`, see `toDicom`.
   *
   * @param foldername - Path of the folder for the DICOM files, which must not exist.
   * @param options - See {@link DicomOptions}.
   * @throws If the folder exists.
   */
  async toDicomFolder(foldername: string, options: DicomOptions = {}): Promise<void> {
    const { mkdir, writeFile } = await import('node:fs/promises')
    const files = await this.toDicom(options)
    if ((await mkdir(foldername, { recursive: true })) === undefined) throw new Error(`The folder ${foldername} exists.`)
    await Promise.all(files.map((file, index) => writeFile(`${foldername}/im_mr2_${index}.dcm`, file)))
  }

  /** Class name and shape, the data tensor and the header. */
  override toString(): string {
    return [super.toString().split('\n')[0], `  data: ${this.data}`, `  header: ${this.header.toString().split('\n').join('\n   ')}`].join('\n')
  }
}

registerMr2('IData', (fields) => new IData(fields.data, fields.header))
