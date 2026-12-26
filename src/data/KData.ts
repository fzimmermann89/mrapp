import { homodyne } from '../algorithms/partialFourier/homodyne.ts'
import { pocs } from '../algorithms/partialFourier/pocs.ts'
import { prepareAcs } from '../algorithms/prepareAcs.ts'
import { prewhitenKspace } from '../algorithms/prewhitenKspace.ts'
import { CartesianSamplingOp } from '../operators/CartesianSamplingOp.ts'
import { CasoratiOp } from '../operators/CasoratiOp.ts'
import { FastFourierOp } from '../operators/FastFourierOp.ts'
import type { LinearOperator } from '../operators/LinearOperator.ts'
import { PCACompressionOp } from '../operators/PCACompressionOp.ts'
import { Tensor, arange, broadcastShapes, full, ones, tensor, tidyAsync } from '../tensor/index.ts'
import { gaussianWindow, hannWindow, radialHannWindow } from '../utils/filters.ts'
import { normalizeIndex, normalizeIndices } from '../utils/reshape.ts'
import { AcqInfo, convertTimeStampFromOsi2, convertTimeStampFromSiemens } from './AcqInfo.ts'
import type { AcqIdxName } from './AcqInfo.ts'
import { Dataclass, registerMr2 } from './Dataclass.ts'
import { EncodingLimits } from './EncodingLimits.ts'
import { KHeader } from './KHeader.ts'
import type { KHeaderFields } from './KHeader.ts'
import { KNoise } from './KNoise.ts'
import { KTrajectory } from './KTrajectory.ts'
import { Rotation } from './Rotation.ts'
import { SpatialDimension } from './SpatialDimension.ts'
import { isImageAcquisition } from './acqFilters.ts'
import type { AcquisitionHead } from './acqFilters.ts'
import { AcqFlags, TrajectoryType } from './enums.ts'
import { parseIsmrmrdHeader } from './ismrmrd/IsmrmrdHeader.ts'
import type { IsmrmrdHeader } from './ismrmrd/IsmrmrdHeader.ts'
import { readIsmrmrd } from './ismrmrd/readIsmrmrd.ts'
import type { IsmrmrdAcquisitions, IsmrmrdSource } from './ismrmrd/readIsmrmrd.ts'
import { isTwixFile, readTwix } from './twix.ts'
import { KTrajectoryCalculator } from './trajCalculators/KTrajectoryCalculator.ts'
import { KTrajectoryIsmrmrd } from './trajCalculators/KTrajectoryIsmrmrd.ts'

/** Acquisition indices that make up the other dimensions, the last one being the most significant. */
const OTHER_LABELS = ['average', 'slice', 'contrast', 'phase', 'repetition', 'set', 'user0', 'user1', 'user2', 'user3', 'user4', 'user7'] as const
/** Acquisition indices by which the readouts are sorted, the last one being the most significant. */
const KDIM_SORT_LABELS = ['k1', 'k2', ...OTHER_LABELS] as const

/** Decides from the header of an acquisition whether it is used. */
export type AcquisitionFilter = (acquisition: AcquisitionHead) => boolean

/** The acquisitions `keep` of a set of acquisitions. */
function selectAcquisitions(acquisitions: IsmrmrdAcquisitions, keep: readonly number[]): IsmrmrdAcquisitions {
  const select = (value: unknown): unknown => {
    if (Array.isArray(value)) return keep.map((i) => value[i])
    if (ArrayBuffer.isView(value)) {
      const values = value as unknown as Float32Array
      const count = values.length / acquisitions.length
      const selected = new (values.constructor as Float32ArrayConstructor)(keep.length * count)
      keep.forEach((i, k) => selected.set(values.subarray(i * count, (i + 1) * count), k * count))
      return selected
    }
    if (typeof value === 'object' && value !== null) return Object.fromEntries(Object.entries(value).map(([name, v]) => [name, select(v)]))
    return value
  }
  return { ...(select(acquisitions) as IsmrmrdAcquisitions), length: keep.length }
}

/** Number of occurrences of each distinct column of `rows`, as the distinct counts in ascending order. */
function distinctCounts(rows: ArrayLike<number>[], n: number): number[] {
  const counts = new Map<string, number>()
  for (let i = 0; i < n; i++) {
    const key = rows.map((row) => row[i]).join(',')
    counts.set(key, (counts.get(key) ?? 0) + 1)
  }
  return [...new Set(counts.values())].sort((a, b) => a - b)
}

/** The first bytes of an HDF5 file. */
const HDF5_SIGNATURE = [0x89, 0x48, 0x44, 0x46, 0x0d, 0x0a, 0x1a, 0x0a]

/** The first `length` bytes of a file of the host file system, by default all of it. Only under Node. */
async function readPath(path: string, length = Infinity): Promise<Uint8Array> {
  const { open } = await import('node:fs/promises')
  const file = await open(path)
  try {
    const bytes = new Uint8Array(Math.min(length, (await file.stat()).size))
    for (let at = 0; at < bytes.length; ) at += (await file.read(bytes, at, Math.min(bytes.length - at, 2 ** 30), at)).bytesRead
    return bytes
  } finally {
    await file.close()
  }
}

/**
 * MR raw data / k-space data.
 *
 * Holds the complex k-space samples together with the trajectory at which they were acquired and the header.
 * The data are loaded from MR2, ISMRMRD or Siemens Twix files with `KData.fromFile`. Writing ISMRMRD files and
 * reading Bruker data are not available.
 */
export class KData extends Dataclass {
  /** Header information of the k-space data. */
  header: KHeader
  /** K-space data with shape `(*other, coils, k2, k1, k0)`, complex, in arbitrary units. */
  data: Tensor
  /** K-space trajectory along kz, ky and kx with shape `(*other, 1, k2, k1, k0)` or broadcastable to it. */
  traj: KTrajectory

  /**
   * @param header - Header of the k-space data.
   * @param data - K-space data of shape `(*other, coils, k2, k1, k0)`.
   * @param traj - K-space trajectory, broadcastable to `(*other, 1, k2, k1, k0)`. The shapes are not checked.
   */
  constructor(header: KHeader, data: Tensor, traj: KTrajectory) {
    super()
    this.header = header
    this.data = data
    this.traj = traj
  }

  /**
   * Load k-space data from MR2, ISMRMRD HDF5 or Siemens Twix.
   *
   * `source` is the content of the file, a browser `File` or `Blob`, or under Node the path of the file. The
   * format is detected from the content; `fileFormat` overrides the detection. MR2 files restore the saved
   * `KData` and need no `trajectory`. ISMRMRD and Twix require one, and Twix a calculator or a `KTrajectory`.
   * `datasetIdx` selects the ISMRMRD dataset group among the sorted names or the Twix measurement (RAID entry),
   * by default the last one. `trajectory` and the other options are those of `fromIsmrmrd`.
   *
   * @param source - Content of the file, a `File` or `Blob`, or under Node the path of the file.
   * @param trajectory - The trajectory, a trajectory calculator, or `KTrajectoryIsmrmrd` to use the trajectory
   *   stored in an ISMRMRD file.
   * @param options.headerOverwrites - Header values that are used instead of those of the file.
   * @param options.datasetIdx - Index of the dataset or measurement. Default -1, the last one.
   * @param options.acquisitionFilterCriterion - Selects the acquisitions that are used. Default: imaging
   *   acquisitions. `null` keeps all.
   * @param options.fileFormat - Format of the file. Default: detected from the content.
   * @returns The k-space data.
   * @throws If the format is unknown, the trajectory is missing or unsuited for the format, or see `fromIsmrmrd`.
   */
  static override async fromFile<T extends Dataclass>(
    this: abstract new (...args: never[]) => T,
    source: IsmrmrdSource,
    trajectory?: KTrajectoryCalculator | KTrajectory | KTrajectoryIsmrmrd,
    options: {
      headerOverwrites?: Partial<KHeaderFields>
      datasetIdx?: number
      acquisitionFilterCriterion?: AcquisitionFilter | null
      fileFormat?: 'mr2' | 'ismrmrd-hdf5' | 'twix'
    } = {},
  ): Promise<T> {
    const { datasetIdx = -1, fileFormat, ...rest } = options
    if (source instanceof Blob) source = await source.arrayBuffer()
    if (source instanceof ArrayBuffer) source = new Uint8Array(source)
    let format = fileFormat
    if (!format) {
      const head = typeof source === 'string' ? await readPath(source, 8) : source
      if (HDF5_SIGNATURE.every((byte, i) => head[i] === byte)) format = (await KData.isMr2File(source)) ? 'mr2' : 'ismrmrd-hdf5'
    }
    if (format === 'mr2') return super.fromFile<T>(source)
    let header: IsmrmrdHeader
    let acquisitions: IsmrmrdAcquisitions
    if (format === 'ismrmrd-hdf5') {
      if (!trajectory) throw new Error('A trajectory source is required for ISMRMRD input.')
      ;({ header, acquisitions } = await readIsmrmrd(source, { dataset: datasetIdx }))
    } else {
      const bytes = typeof source === 'string' ? await readPath(source) : source
      if (!format && !isTwixFile(bytes)) throw new Error('Unknown file format. Expected MR2, ISMRMRD HDF5 or Siemens Twix.')
      if (!trajectory || trajectory instanceof KTrajectoryIsmrmrd) throw new Error('Twix input requires a trajectory calculator or a KTrajectory.')
      ;[header, acquisitions] = readTwix(bytes, datasetIdx)
    }
    return (await KData.fromIsmrmrd(header, acquisitions, trajectory, rest)) as Dataclass as T
  }

  /**
   * Create k-space data from an ISMRMRD header and acquisitions.
   *
   * `trajectory` is the trajectory, a calculator, or `KTrajectoryIsmrmrd` to use the trajectory stored with the
   * acquisitions. Only acquisitions accepted by `acquisitionFilterCriterion` are used, by default those for
   * imaging; `null` keeps all. The data are sorted and reshaped to `(other, coils, k2, k1, k0)` by the
   * acquisition indices, see `reshapeByIdx`.
   *
   * If the acquisitions differ in the number of coils, those with the number of receiver channels of the header
   * are used; if they differ in the number of samples after discarding `discard_pre` and `discard_post`, those
   * with the most samples. Both log a warning. Data of the vendor Siemens are complex conjugated. Time stamps are
   * converted as Siemens time stamps unless the vendor is OSI2.
   *
   * @param ismrmrdHeader - ISMRMRD header, parsed or as XML text.
   * @param acquisitions - The acquisitions, as one host array per header field and the samples per acquisition.
   * @param trajectory - The trajectory, a trajectory calculator, or `KTrajectoryIsmrmrd`.
   * @param options.headerOverwrites - Header values that are used instead of those of the ISMRMRD header.
   * @param options.acquisitionFilterCriterion - Selects the acquisitions that are used.
   * @param options.headerDefaults - Header values that are used if the ISMRMRD header does not provide them.
   * @returns The k-space data.
   * @throws If no acquisition passes the filter, the trajectory does not match the shape of the data, or the
   *   header lacks required values.
   */
  static async fromIsmrmrd(
    ismrmrdHeader: IsmrmrdHeader | string,
    acquisitions: IsmrmrdAcquisitions,
    trajectory: KTrajectoryCalculator | KTrajectory | KTrajectoryIsmrmrd,
    options: {
      headerOverwrites?: Partial<KHeaderFields>
      acquisitionFilterCriterion?: AcquisitionFilter | null
      headerDefaults?: Partial<KHeaderFields>
    } = {},
  ): Promise<KData> {
    const header = typeof ismrmrdHeader === 'string' ? parseIsmrmrdHeader(ismrmrdHeader) : ismrmrdHeader
    const criterion = options.acquisitionFilterCriterion === undefined ? isImageAcquisition : options.acquisitionFilterCriterion
    const head = (i: number): AcquisitionHead => ({ flags: acquisitions.flags[i], active_channels: acquisitions.active_channels[i] })
    let keep = Array.from({ length: acquisitions.length }, (_, i) => i).filter((i) => !criterion || criterion(head(i)))
    const nCoilsAvailable = [...new Set(keep.map((i) => acquisitions.active_channels[i]))]
    if (nCoilsAvailable.length > 1) {
      const nCoils = Math.trunc(header.acquisitionSystemInformation?.receiverChannels ?? Math.max(...nCoilsAvailable))
      console.warn(
        `Acquisitions with different number {${nCoilsAvailable}} of receiver coil elements detected. Data with ${nCoils} receiver coil elements will be used.`,
      )
      keep = keep.filter((i) => acquisitions.active_channels[i] === nCoils)
    }
    if (!keep.length) throw new Error('No acquisitions meeting the given filter criteria were found.')
    const samples = (i: number): number => acquisitions.number_of_samples[i] - acquisitions.discard_pre[i] - acquisitions.discard_post[i]
    const shapes = [...new Set(keep.map(samples))].sort((a, b) => a - b)
    const nK0 = shapes.at(-1)!
    let traj = trajectory
    if (shapes.length > 1) {
      console.warn(
        `Acquisitions have different shape. Got [${shapes}]. Keeping only acquisitions with ${nK0} data samples after applying discard_pre and discard_post.`,
      )
      const kept = keep.flatMap((i, k) => (samples(i) === nK0 ? [k] : []))
      if (traj instanceof KTrajectory && traj.shape[0] === keep.length) traj = traj.index(Int32Array.from(kept))
      keep = kept.map((k) => keep[k])
    }
    // everything created here is freed unless the result holds it; a trajectory of the caller is never owned
    return tidyAsync(async (own) => {
      const selected = selectAcquisitions(acquisitions, keep)
      const vendor = header.acquisitionSystemInformation?.systemVendor?.toLowerCase() ?? ''
      const [acqInfo, [centerSample, discardPre]] = own(() =>
        AcqInfo.fromIsmrmrdAcquisitions(selected, {
          additionalFields: ['center_sample', 'discard_pre'],
          convertTimeStamp: vendor === 'osi2' ? convertTimeStampFromOsi2 : convertTimeStampFromSiemens,
        }),
      )
      if (vendor !== 'siemens' && vendor !== 'osi2') {
        const hasTime = [selected.acquisition_time_stamp, selected.physiology_time_stamp].some((stamps) => stamps.some((t) => t !== 0))
        if (hasTime) console.warn(`${vendor ? `Unknown vendor ${vendor}` : 'No vendor information found'}. Assuming Siemens time stamp format.`)
      }
      for (const [index, dimension] of [
        [5, 'line'],
        [6, 'partition'],
      ] as const) {
        if (keep.some((_, k) => selected.idx.user[k * 8 + index] !== selected.idx.user[index])) {
          console.warn(`The Siemens converter stores the k-space center ${dimension} in user ${index}. User ${index} indices will be ignored.`)
        }
      }
      const nCoils = selected.active_channels[0]
      const values = new Float32Array(keep.length * nCoils * nK0 * 2)
      selected.data.forEach((samplesOfAcquisition, a) => {
        const total = selected.number_of_samples[a]
        for (let coil = 0; coil < nCoils; coil++) {
          const start = 2 * (coil * total + selected.discard_pre[a])
          values.set(samplesOfAcquisition.subarray(start, start + 2 * nK0), 2 * (a * nCoils + coil) * nK0)
        }
      })
      const [kheader, data] = own(() => {
        const data = tensor(values, { shape: [keep.length, nCoils, 1, 1, nK0], dtype: 'complex64' })
        const kheader = KHeader.fromIsmrmrd(header, acqInfo, {
          defaults: { trajectory: traj, ...options.headerDefaults },
          overwrite: options.headerOverwrites,
        })
        if (kheader.vendor.toLowerCase() === 'siemens') return [kheader, data.conj()] as const
        return [kheader, data] as const
      })
      let ktrajectory: KTrajectory
      if (traj instanceof KTrajectoryIsmrmrd) ktrajectory = own(await own(() => traj.calculate(selected, kheader.encodingMatrix)))
      else if (traj instanceof KTrajectoryCalculator) {
        const reverse = Number(AcqFlags.ACQ_IS_REVERSE)
        const reversed = Array.from(selected.flags, (flag) => (Number(BigInt.asIntN(32, BigInt(flag))) & reverse) !== 0)
        const encodingLimits = EncodingLimits.fromIsmrmrdHeader(header)
        // also owns what the calculator creates before it awaits
        const calculated = own(() =>
          traj.calculate({
            nK0,
            k0Center: centerSample.sub(discardPre),
            k1Idx: kheader.acqInfo.idx.k1,
            k1Center: encodingLimits.k1.center,
            k2Idx: kheader.acqInfo.idx.k2,
            k2Center: encodingLimits.k2.center,
            reversedReadoutMask: tensor(reversed, { shape: [keep.length, 1, 1, 1], dtype: 'bool' }),
            encodingMatrix: kheader.encodingMatrix,
          }),
        )
        ktrajectory = own(await calculated)
      } else if (traj instanceof KTrajectory) ktrajectory = traj
      else throw new Error('trajectory must be KTrajectoryIsmrmrd, KTrajectory or KTrajectoryCalculator')
      const expected = [data.shape[0], 1, ...data.shape.slice(-3)]
      const mismatch = new Error(`Trajectory shape [${ktrajectory.shape}] does not match data shape [${data.shape}].`)
      let trajectoryShape: number[]
      try {
        trajectoryShape = broadcastShapes(ktrajectory.shape, expected)
      } catch {
        throw mismatch
      }
      if (trajectoryShape.length !== expected.length || trajectoryShape.some((n, d) => n !== expected[d])) throw mismatch
      const kdata = new KData(kheader, data, ktrajectory)
      return data.shape[0] > 1 ? kdata.reshapeByIdx() : kdata
    })
  }

  /**
   * Sort and reshape the data, trajectory and header to `(other, coils, k2, k1, k0)` by the acquisition indices.
   *
   * Readouts are sorted by the indices k1, k2, average, slice, contrast, phase, repetition, set and the user
   * indices 0 to 4 and 7, the last one being the most significant. All combinations of the indices other than
   * k1 and k2 need the same number of readouts, otherwise the result has shape `(acquisitions, coils, 1, 1, k0)`
   * and a warning is logged. If in addition all combinations with k2 have the same number of readouts, that is
   * the size of k1; otherwise all readouts of a combination are along k2. Reads values back.
   *
   * @returns The sorted and reshaped k-space data, with repeated dimensions of header and trajectory reduced.
   */
  async reshapeByIdx(): Promise<this> {
    const shape = this.shape
    const [nK2Old, nK1Old] = [shape.at(-3)!, shape.at(-2)!]
    const nAcquisitions = shape.slice(0, -4).reduce((a, b) => a * b, 1) * nK2Old * nK1Old
    const lead = (x: { shape: readonly number[] }): number[] => [...shape.slice(0, -4), x.shape.at(-4)!, nK2Old, nK1Old, x.shape.at(-1)!]
    const idx = this.header.acqInfo.idx
    const labels: AcqIdxName[] = [...KDIM_SORT_LABELS]
    const columns = await Promise.all(
      labels.map((label) =>
        tidyAsync((own) =>
          own(() =>
            idx[label]
              .expand(lead(idx[label]))
              .moveaxis(-4, -1)
              .reshape([nAcquisitions, -1])
              .select(1, 0),
          ).data(),
        ),
      ),
    )
    const indices = Object.fromEntries(labels.map((label, k) => [label, columns[k]])) as unknown as Record<AcqIdxName, ArrayLike<number>>
    const other = OTHER_LABELS.map((label) => indices[label])
    const nAcqsPerOther = distinctCounts(other, nAcquisitions)
    const nAcqsPerOtherAndK2 = distinctCounts([...other, indices.k2], nAcquisitions)
    let [nK1, nK2] = [1, 1]
    if (nAcqsPerOtherAndK2.length === 1 && nAcqsPerOther.length === 1) {
      nK1 = nAcqsPerOtherAndK2[0]
      nK2 = Math.floor(nAcqsPerOther[0] / nK1)
    } else if (nAcqsPerOther.length === 1) nK2 = nAcqsPerOther[0]
    else {
      console.warn(
        `There are different numbers of acquisitions for combinations of labels ${OTHER_LABELS.join('/')}.\n` +
          `Found [${nAcqsPerOther}].\nThe data will be reshaped to (acquisitions, coils, 1, 1, k0).\n` +
          'For reconstruction, subset the data or fix the indices so it can be reshaped to (other, coils, k2, k1, k0).',
      )
    }
    const keys = [...KDIM_SORT_LABELS].reverse().map((label) => indices[label])
    const sortIdx = Int32Array.from({ length: nAcquisitions }, (_, i) => i).sort((a, b) => {
      for (const key of keys) if (key[a] !== key[b]) return key[a] - key[b]
      return a - b
    })
    const sorted = [nAcquisitions / (nK1 * nK2), nK2, nK1]
    const sortTensor = (x: Tensor): Tensor => {
      const collapsed = [...x.shape.slice(0, -4), ...x.shape.slice(-3, -1)].every((n) => n === 1)
      if (collapsed) return x.reshape([1, ...x.shape.slice(-4)])
      const [coils, k0] = [x.shape.at(-4)!, x.shape.at(-1)!]
      const flat = x.expand(lead(x)).moveaxis(-4, -2).reshape([nAcquisitions, coils, k0])
      return flat.indexSelect(0, sortIdx).reshape([...sorted, coils, k0]).moveaxis(-2, 1)
    }
    const sort = (field: unknown): unknown => {
      if (field instanceof Tensor) return sortTensor(field)
      if (field instanceof Rotation) return field.applyBatch(sortTensor)
      return field
    }
    // the sorted tensors are freed where their repeats were reduced to a copy
    return tidyAsync(async (own) => {
      const result = this.shallowCopy()
      result.header = own(await own(() => this.header.apply(sort)).reduceRepeats())
      result.data = own(() => sortTensor(this.data))
      const [kz, ky, kx] = own(() => [this.traj.kz, this.traj.ky, this.traj.kx].map(sortTensor))
      result.traj = own(await KTrajectory.create(kz, ky, kx, this.traj))
      return result
    })
  }

  /**
   * Remove singleton dimensions. Warns if one of the dimensions (coils, k2, k1, k0) is removed.
   *
   * @param dims - Dimensions to remove, by default all singleton dimensions.
   * @returns The squeezed k-space data.
   */
  override squeeze(dims?: number | readonly number[]): this {
    const shape = this.shape
    const removed = dims === undefined ? shape.flatMap((n, d) => (n === 1 ? [d] : [])) : normalizeIndices(shape.length, dims)
    if (removed.length && shape.length - removed.length < 5) console.warn('Squeezing leaves fewer dimensions than the usual (*other, coil, k2, k1, k0).')
    for (const d of removed) {
      if (d < shape.length - 4) continue
      console.warn(
        `Squeezing removes the assumed ${['coil', 'k2', 'k1', 'k0'][d - (shape.length - 4)]} dimension. ` +
          'This can cause misalignment of other dimensions with the assumed (*other, coil, k2, k1, k0) alignment.',
      )
    }
    return super.squeeze(dims)
  }

  /** Class name and shape, the data tensor, the trajectory and the header. */
  override toString(): string {
    const indent = (text: string): string => text.split('\n').join('\n   ')
    return [super.toString().split('\n')[0], `  data: ${this.data}`, `  traj: ${indent(this.traj.toString())}`, `  header:  ${indent(this.header.toString())}`].join('\n')
  }

  /**
   * Reduce the number of coils by a PCA compression.
   *
   * By default one compression is computed from all data. `batchDims` are dimensions along which separate
   * compressions are computed; alternatively `jointDims` are the dimensions that share a compression. With
   * `rotate` a varimax rotation distributes the signal more equally across the compressed coils.
   *
   * @param nCompressedCoils - Number of compressed coils.
   * @param options.batchDims - Dimensions which are treated as batch dimensions: a separate compression is
   *   computed for each of their elements. Default: none.
   * @param options.jointDims - Dimensions over which the compression is computed jointly; all others except the
   *   coils are batch dimensions. Only one of `batchDims` and `jointDims` can be given.
   * @param options.rotate - Apply a varimax rotation to the compression. Default `false`.
   * @returns A copy with the data of shape `(*other, nCompressedCoils, k2, k1, k0)`.
   * @throws If there are fewer coils than `nCompressedCoils`, both `batchDims` and `jointDims` are given, or the
   *   coil dimension is one of them.
   */
  compressCoils(nCompressedCoils: number, options: { batchDims?: readonly number[]; jointDims?: readonly number[]; rotate?: boolean } = {}): this {
    return this.compressCoilsWithOp(nCompressedCoils, options)[0]
  }

  /**
   * As `compressCoils`, and return the compression operator as well.
   *
   * @param nCompressedCoils - Number of compressed coils.
   * @param options - As for `compressCoils`.
   * @returns The compressed data and the operator that maps data of shape `(*other, coils, k2, k1, k0)` to the
   *   compressed coils, e.g. to compress other data in the same way.
   */
  compressCoilsWithOp(
    nCompressedCoils: number,
    options: { batchDims?: readonly number[]; jointDims?: readonly number[]; rotate?: boolean } = {},
  ): [this, LinearOperator] {
    const rank = this.data.rank
    const coilDim = normalizeIndex(rank, -4)
    if (nCompressedCoils > this.data.shape[coilDim]) {
      throw new Error(`Number of compressed coils (${nCompressedCoils}) cannot be greater than the number of current coils (${this.data.shape[coilDim]}).`)
    }
    if (options.batchDims && options.jointDims) throw new Error('Either batchDims or jointDims can be defined not both.')
    let jointDims: number[]
    if (options.jointDims) {
      jointDims = normalizeIndices(rank, options.jointDims)
      if (jointDims.includes(coilDim)) throw new Error('Coil dimension must not be in jointDims')
    } else {
      const batchDims = normalizeIndices(rank, options.batchDims)
      if (batchDims.includes(coilDim)) throw new Error('Coil dimension must not be in batchDims')
      jointDims = this.data.shape.map((_, d) => d).filter((d) => !batchDims.includes(d) && d !== coilDim)
    }
    const toPcaLayout = new CasoratiOp(
      -4,
      jointDims.map((d) => this.data.shape[d]),
      jointDims.map((d) => d - rank),
    )
    const flattened = toPcaLayout.forward(this.data)
    const pcaCompressionOp = new PCACompressionOp(flattened, nCompressedCoils, { rotate: options.rotate ?? false })
    const compressionOp = toPcaLayout.H.compose(pcaCompressionOp).compose(toPcaLayout)
    const result = this.shallowCopy()
    result.header = this.header.clone()
    result.data = compressionOp.forward(this.data)
    result.traj = this.traj.clone()
    return [result, compressionOp]
  }

  /**
   * Centered Cartesian calibration k-space `(..., coils, kz, ky, kx)` in the original coil basis and encoding FOV.
   *
   * `size` are the calibration widths; a number gives a square in 2D or a cube in 3D. Without `size` the largest
   * adequately covered centered square or cube shared by all batches is used. Cartesian samples are extracted
   * exactly, non-Cartesian samples are gridded approximately. See `prepareAcs`. Reads values back.
   *
   * @param size - Width of the calibration region along each direction.
   * @returns The calibration k-space.
   */
  acs(size?: number | SpatialDimension<number>): Promise<Tensor> {
    return prepareAcs(this, size)
  }

  /**
   * A copy with the coils decorrelated by the noise prewhitening matrix, see `prewhitenKspace`.
   *
   * `knoise` are noise measurements, as `KNoise` or as a tensor of shape `(coils, k0)` or `(..., coils, k0)`.
   *
   * @param knoise - Noise measurements.
   * @param scaleFactor - Scales the noise covariance, e.g. to account for different receiver bandwidths of
   *   noise and data. Default 1.
   * @returns The prewhitened k-space data.
   */
  prewhiten(knoise: KNoise | Tensor, scaleFactor: number | Tensor = 1.0): this {
    let noise = knoise
    if (noise instanceof Tensor) noise = new KNoise(noise.rank === 2 ? noise.reshape([1, noise.shape[0], 1, 1, noise.shape[1]]) : noise.unsqueeze(-2).unsqueeze(-2))
    const whitened = prewhitenKspace(this, noise, scaleFactor)
    const result = this.shallowCopy()
    result.header = whitened.header
    result.data = whitened.data
    result.traj = whitened.traj
    return result
  }

  /**
   * A copy with a centered k-space window applied at the trajectory coordinates.
   *
   * `width` is the full support of the Hann window or the full width at half maximum of the Gaussian window,
   * by default the encoding matrix. With `radial` the Hann window acts on the radius instead of separately on
   * each direction.
   *
   * @param options.width - Width of the window in k-space samples along (z, y, x); a number is used for all
   *   directions.
   * @param options.window - Kind of window. Default `'hann'`.
   * @param options.radial - Use a radial Hann window. Has no effect on the Gaussian window. Default `false`.
   * @returns The apodized k-space data.
   * @throws If the window is unknown.
   */
  apodize(options: { width?: number | SpatialDimension<number>; window?: 'hann' | 'gaussian'; radial?: boolean } = {}): this {
    const { width, window = 'hann', radial = false } = options
    let widths = this.header.encodingMatrix.zyx
    if (width instanceof SpatialDimension) widths = width.zyx
    else if (width !== undefined) widths = [width, width, width]
    const coordinates = [this.traj.kz, this.traj.ky, this.traj.kx]
    let weight: Tensor
    if (window === 'hann' && radial) weight = radialHannWindow(coordinates, widths)
    else if (window === 'hann' || window === 'gaussian') {
      const windowFunction = window === 'hann' ? hannWindow : gaussianWindow
      weight = coordinates.reduce((product, k, d) => product.mul(windowFunction(k, widths[d])), full([], 1, 'float32'))
    } else throw new Error("window must be 'hann' or 'gaussian'.")
    const result = this.shallowCopy()
    result.header = this.header.clone()
    result.data = this.data.mul(weight)
    result.traj = this.traj.clone()
    return result
  }

  /**
   * Remove oversampling along the readout direction.
   *
   * The data are transformed along k0 to image space, cropped to the size of the reconstruction matrix and
   * transformed back. The trajectory is cropped accordingly, which is valid for Cartesian readouts. The encoding
   * matrix and the encoding field of view along x are set to those of the reconstruction.
   *
   * @returns A copy without oversampling, or this object if there is no oversampling.
   * @throws If the reconstruction matrix is larger along x than the encoding matrix.
   */
  removeReadoutOs(): this {
    const { reconMatrix, encodingMatrix } = this.header
    if (reconMatrix.x === encodingMatrix.x) return this
    if (reconMatrix.x > encodingMatrix.x) throw new Error('Recon matrix along x should be equal or larger than encoding matrix along x.')
    const start = Math.floor(encodingMatrix.x / 2) - Math.floor(reconMatrix.x / 2)
    const cropReadout = (x: Tensor): Tensor => x.index('...', [start, start + reconMatrix.x])
    const fourierK0Op = new FastFourierOp({ dims: [-1] })
    const croppedData = fourierK0Op.forward(cropReadout(fourierK0Op.H.forward(this.data)))
    const [kz, ky, kx] = [this.traj.kz, this.traj.ky, this.traj.kx].map((k) => (k.shape.at(-1)! > 1 ? cropReadout(k) : k))
    const header = this.header.clone()
    header.encodingMatrix = new SpatialDimension(encodingMatrix.z, encodingMatrix.y, croppedData.shape.at(-1)!)
    header.encodingFov = new SpatialDimension(header.encodingFov.z, header.encodingFov.y, header.reconFov.x)
    const result = this.shallowCopy()
    result.header = header
    result.data = croppedData
    result.traj = new KTrajectory(kz, ky, kx)
    return result
  }

  /**
   * Complete one Cartesian partial Fourier direction, with the acquired samples taken from the trajectory.
   *
   * The trajectory has to be separable and Cartesian with the same sampling for all batches, and the acquired
   * interval along `dim`, one of (k2, k1, k0), has to be contiguous and touch an edge. `'pocs'` keeps the
   * acquired values, `'homodyne'` uses ramp weighting; `nIterations` is the number of POCS iterations.
   *
   * Returns data with the completed k-space, a full Cartesian trajectory and updated k1 and k2 indices. The
   * other metadata of a synthesized line are those of the next acquired line towards higher k, or of the last
   * acquired line. Reads values back.
   *
   * @param dim - The partial Fourier dimension, one of the last three. Default -2 (k1).
   * @param method - `'pocs'` (default) or `'homodyne'`, see `pocs` and `homodyne`.
   * @param options.nIterations - Number of POCS iterations.
   * @returns K-space data of shape `(*other, coils, z, y, x)` of the encoding matrix.
   * @throws If `dim` is not one of the last three dimensions, the method is unknown, the trajectory is not
   *   separable, not on the integer grid, outside of the encoding matrix or has repeated positions, or a
   *   direction other than `dim` is not fully sampled.
   */
  async partialFourier(dim = -2, method: 'pocs' | 'homodyne' = 'pocs', options: { nIterations?: number } = {}): Promise<this> {
    const data = this.data.expand(broadcastShapes(this.data.shape, this.traj.shape))
    const rank = data.rank
    const axis = normalizeIndex(rank, dim) - rank
    if (axis < -3) throw new Error('dim must select one of the last three KData dimensions.')
    if (method !== 'pocs' && method !== 'homodyne') throw new Error("method must be 'pocs' or 'homodyne'.")
    const along = (d: number, size: number): number[] => data.shape.map((_, k) => (k === rank + d ? size : 1))
    const coords = [this.traj.kz, this.traj.ky, this.traj.kx]
    const matrix = this.header.encodingMatrix.zyx
    coords.forEach((coord, k) => {
      if (coord.size !== coord.shape.at(k - 3) || coord.size !== data.shape.at(k - 3)) throw new Error('Trajectory must be separable and aligned with the Cartesian data axes.')
    })
    const positions = await Promise.all(coords.map((coord) => coord.reshape([-1]).data()))
    // for each point of the sorted grid the acquired line that provides its metadata: its own or the nearest one
    const indices = positions.map((values, k) => {
      if (values.some((value) => Math.abs(value - Math.round(value)) > this.traj.gridDetectionTolerance)) throw new Error('Trajectory must lie on the integer Cartesian grid.')
      const rounded = Array.from(values, Math.round)
      const first = -Math.floor(matrix[k] / 2)
      if (Math.min(...rounded) < first || Math.max(...rounded) > first + matrix[k] - 1) throw new Error('Trajectory lies outside the encoding matrix.')
      const order = Array.from(rounded.keys()).sort((a, b) => rounded[a] - rounded[b])
      if (order.some((i, n) => n > 0 && rounded[i] === rounded[order[n - 1]])) throw new Error('Repeated Cartesian coordinates are unsupported.')
      return Int32Array.from({ length: matrix[k] }, (_, g) => {
        const source = order.findIndex((i) => rounded[i] >= first + g)
        return order.at(source)!
      })
    })
    const sampling = await CartesianSamplingOp.create(this.header.encodingMatrix, this.traj)
    // the gridded data and the mask are freed unless the result holds them
    return tidyAsync(async (own) => {
      const [gridData, mask] = own(() => [
        sampling.adjoint(data),
        sampling.adjoint(ones([...data.shape.slice(0, -4), 1, ...data.shape.slice(-3)], 'complex64')).abs().gt(0),
      ])
      let completed: Tensor
      if (method === 'pocs') completed = own(await pocs(gridData, mask, [-3, -2, -1], axis, options))
      else completed = own(await homodyne(gridData, mask, [-3, -2, -1], axis))
      if (completed.shape.slice(-3).some((n, k) => n !== matrix[k])) throw new Error('Trajectory must cover every non-partial encoded Cartesian axis.')
      const extend = (x: Tensor): Tensor => indices.reduce((field, index, k) => (field.shape.at(k - 3)! > 1 ? field.indexSelect(k - 3 + field.rank, index) : field), x)
      const header = this.header.clone()
      header.acqInfo = header.acqInfo.apply((field) => {
        if (field instanceof Tensor) return extend(field)
        if (field instanceof Rotation) return field.applyBatch(extend)
        return field
      })
      header.trajectoryType = TrajectoryType.CARTESIAN
      header.acqInfo.idx.k2 = arange(0, matrix[0], 1, 'int32').reshape(along(-3, matrix[0]))
      header.acqInfo.idx.k1 = arange(0, matrix[1], 1, 'int32').reshape(along(-2, matrix[1]))
      const [kz, ky, kx] = matrix.map((size, k) => arange(-Math.floor(size / 2), size - Math.floor(size / 2)).reshape(along(k - 3, size)))
      const result = this.shallowCopy()
      result.header = header
      result.data = completed
      result.traj = new KTrajectory(kz, ky, kx)
      return result
    })
  }

  /**
   * Select the elements of the other dimensions whose index `subsetLabel` is one of `subsetIdx`.
   *
   * The other dimensions are flattened to one dimension. The elements are ordered as `subsetIdx`. Reads values
   * back.
   *
   * @param subsetIdx - Values of the index that are selected.
   * @param subsetLabel - Name of the index.
   * @returns K-space data of shape `(selected, coils, k2, k1, k0)`.
   * @throws If one of `subsetIdx` does not occur in the index.
   */
  async selectOtherSubset(subsetIdx: readonly number[], subsetLabel: 'average' | 'slice' | 'contrast' | 'phase' | 'repetition' | 'set'): Promise<this> {
    const nOther = this.data.shape.slice(0, -4)
    const flatten = (x: Tensor): Tensor => x.expand([...nOther, ...x.shape.slice(-4)]).reshape([-1, ...x.shape.slice(-4)])
    const flattenField = (field: unknown): unknown => {
      if (field instanceof Tensor) return flatten(field)
      if (field instanceof Rotation) return field.applyBatch(flatten)
      return field
    }
    // the flattened and selected tensors are freed unless the result holds them
    return tidyAsync(async (own) => {
      const header = own(() => this.header.apply(flattenField))
      const labelIdx = await own(() => header.acqInfo.idx[subsetLabel].index(null, 0, 0, 0, 0)).data()
      if (!subsetIdx.every((el) => labelIdx.includes(el))) throw new Error('Subset indices are outside of the available index range')
      const otherIdx = Int32Array.from(subsetIdx.flatMap((el) => Array.from(labelIdx).flatMap((label, i) => (label === el ? [i] : []))))
      const select = (x: Tensor): Tensor => x.indexSelect(0, otherIdx)
      const result = this.shallowCopy()
      const [kz, ky, kx] = own(() => {
        header.acqInfo = header.acqInfo.apply((field) => {
          if (field instanceof Tensor) return select(field)
          if (field instanceof Rotation) return field.applyBatch(select)
          return field
        })
        result.data = select(this.data.reshape([-1, ...this.data.shape.slice(-4)]))
        return [this.traj.kz, this.traj.ky, this.traj.kx].map((k) => select(flatten(k)))
      })
      result.header = header
      result.traj = own(await KTrajectory.create(kz, ky, kx, { repeatDetectionTolerance: 1e-6 }))
      return result
    })
  }
}

registerMr2('KData', (fields) => new KData(fields.header, fields.data, fields.traj))
