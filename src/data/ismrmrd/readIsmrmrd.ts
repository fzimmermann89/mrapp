/** Reading of ISMRMRD raw data files (HDF5). */
import type { Dataset, File as H5File, Metadata, ready } from 'h5wasm'
import { parseIsmrmrdHeader } from './IsmrmrdHeader.ts'
import type { IsmrmrdHeader } from './IsmrmrdHeader.ts'

type H5Module = Awaited<typeof ready>
type HeadArray = Uint8Array | Uint16Array | Uint32Array | Int32Array | BigUint64Array | Float32Array | Float64Array

/** Encoding counters of all acquisitions, one entry per acquisition; `user` has 8 entries per acquisition. */
export interface IsmrmrdEncodingCounters {
  kspace_encode_step_1: Uint16Array
  kspace_encode_step_2: Uint16Array
  average: Uint16Array
  slice: Uint16Array
  contrast: Uint16Array
  phase: Uint16Array
  repetition: Uint16Array
  set: Uint16Array
  segment: Uint16Array
  user: Uint16Array
}

/**
 * Acquisitions of an ISMRMRD dataset with the field names of the ISMRMRD acquisition header.
 *
 * A header field is one array for all acquisitions, with one entry per acquisition or, for the fields with a
 * fixed number of values, `length * count` entries in acquisition order. `data` and `traj` are one array per
 * acquisition, because the number of samples and channels can differ between acquisitions.
 */
export interface IsmrmrdAcquisitions {
  /** Number of acquisitions. */
  length: number
  version: Uint16Array
  flags: BigUint64Array
  measurement_uid: Uint32Array
  scan_counter: Uint32Array
  acquisition_time_stamp: Uint32Array
  /** Shape `(length, 3)`. */
  physiology_time_stamp: Uint32Array
  number_of_samples: Uint16Array
  available_channels: Uint16Array
  active_channels: Uint16Array
  /** Shape `(length, 16)`. */
  channel_mask: BigUint64Array
  discard_pre: Uint16Array
  discard_post: Uint16Array
  center_sample: Uint16Array
  encoding_space_ref: Uint16Array
  trajectory_dimensions: Uint16Array
  sample_time_us: Float32Array
  /** Shape `(length, 3)`, as `read_dir`, `phase_dir`, `slice_dir` and `patient_table_position`. */
  position: Float32Array
  read_dir: Float32Array
  phase_dir: Float32Array
  slice_dir: Float32Array
  patient_table_position: Float32Array
  idx: IsmrmrdEncodingCounters
  /** Shape `(length, 8)`. */
  user_int: Int32Array
  /** Shape `(length, 8)`. */
  user_float: Float32Array
  /** Complex data of each acquisition with shape `(active_channels, number_of_samples)`, real and imaginary part interleaved. */
  data: Float32Array[]
  /** Trajectory of each acquisition with shape `(number_of_samples, trajectory_dimensions)`. */
  traj: Float32Array[]
}

/** Content of one dataset group of an ISMRMRD file. */
export interface IsmrmrdFile {
  /** Names of all dataset groups of the file. */
  datasets: string[]
  /** Name of the dataset group that was read. */
  dataset: string
  /** The header as stored. */
  xml: string
  header: IsmrmrdHeader
  acquisitions: IsmrmrdAcquisitions
}

export interface ReadIsmrmrdOptions {
  /** Name of the dataset group, or its index in the sorted names (negative from the end). Default `'dataset'`. */
  dataset?: string | number
}

/** File content, a browser `File` or `Blob`, or under Node a path. */
export type IsmrmrdSource = ArrayBuffer | Uint8Array | Blob | string

/** An open HDF5 file with the module of the HDF5 library; `close` releases it. */
export interface OpenFile {
  module: H5Module
  file: H5File
  close: () => void
}

let fileCounter = 0

/** Open a file of the host file system. Only under Node. */
async function openPath(path: string): Promise<OpenFile> {
  const h5 = await import('h5wasm/node')
  const module = await h5.ready
  const file = new h5.File(path, 'r')
  if (file.file_id < 0n) throw new Error(`${path} cannot be opened as HDF5 file`)
  return { module, file, close: () => file.close() }
}

/** Open file content through the in-memory file system of the HDF5 library, without copying it. */
async function openBytes(source: ArrayBuffer | Uint8Array | Blob): Promise<OpenFile> {
  const h5 = await import('h5wasm')
  const module = await h5.ready
  let bytes = source as ArrayBuffer | Uint8Array
  if (source instanceof Blob) bytes = await source.arrayBuffer()
  if (bytes instanceof ArrayBuffer) bytes = new Uint8Array(bytes)
  const name = `/ismrmrd-${fileCounter++}.h5`
  module.FS.writeFile(name, bytes, { canOwn: true } as object)
  const file = new h5.File(name, 'r')
  const close = (): void => {
    file.close()
    module.FS.unlink(name)
  }
  if (file.file_id < 0n) {
    module.FS.unlink(name)
    throw new Error('The content is not an HDF5 file')
  }
  return { module, file, close }
}

/** Open an HDF5 file given as content, as browser `File` or `Blob`, or under Node as path. */
export const openHdf5 = (source: IsmrmrdSource): Promise<OpenFile> => (typeof source === 'string' ? openPath(source) : openBytes(source))

/** Typed arrays by kind (unsigned, signed, float) and size in bytes of an HDF5 number. */
export const ARRAYS = {
  u1: Uint8Array,
  u2: Uint16Array,
  u4: Uint32Array,
  u8: BigUint64Array,
  i1: Int8Array,
  i2: Int16Array,
  i4: Int32Array,
  i8: BigInt64Array,
  f4: Float32Array,
  f8: Float64Array,
}

/** A numeric header field: where its bytes are in a record and the bytes of the array that takes them. */
interface Column {
  offset: number
  width: number
  bytes: Uint8Array
}

type Head = { [name: string]: HeadArray | Head }

/**
 * Arrays for the numeric members of a compound type for `length` records, and the columns that fill them.
 *
 * Records are little endian in memory, as typed arrays are on all platforms with WebGPU.
 */
function allocate(module: H5Module, type: Metadata, length: number, offset: number, columns: Column[]): Head {
  const classes = module.H5T_class_t
  const head: Head = {}
  for (const member of type.compound_type!.members) {
    const base = member.array_type ?? member
    if (member.type === classes.H5T_COMPOUND.value) {
      head[member.name] = allocate(module, member, length, offset + member.offset, columns)
    } else if (base.type === classes.H5T_INTEGER.value || base.type === classes.H5T_FLOAT.value) {
      let kind = 'f'
      if (base.type === classes.H5T_INTEGER.value) kind = base.signed ? 'i' : 'u'
      const values = new ARRAYS[`${kind}${base.size}` as keyof typeof ARRAYS](length * (member.size / base.size))
      head[member.name] = values as HeadArray
      columns.push({ offset: offset + member.offset, width: member.size, bytes: new Uint8Array(values.buffer) })
    }
  }
  return head
}

/** Copy `count` values of a variable-length member out of the memory of the HDF5 library as 32 bit floats. */
function floats(module: H5Module, pointer: number, count: number, type: Metadata): Float32Array {
  const bytes = module.HEAPU8.slice(pointer, pointer + count * type.size).buffer
  if ((type.compound_type?.members[0] ?? type).size === 8) return Float32Array.from(new Float64Array(bytes))
  return new Float32Array(bytes)
}

/** Bytes of data and trajectory that are read from the file in one go. */
const BATCH_BYTES = 2 ** 26
/** Largest number of acquisitions that are read in one go. The HDF5 library needs memory for each of them. */
const BATCH_ROWS = 1024

function readAcquisitions({ module, file }: OpenFile, path: string): IsmrmrdAcquisitions {
  const type = (file.get(path) as Dataset).metadata
  const length = type.total_size
  const members = Object.fromEntries(type.compound_type!.members.map((member) => [member.name, member]))
  const columns: Column[] = []
  const head = allocate(module, members.head, length, members.head.offset, columns)
  const variable = [members.data, members.traj]
  for (const { vlen_type } of variable) {
    const base = vlen_type?.compound_type?.members[0] ?? vlen_type
    if (base?.type !== module.H5T_class_t.H5T_FLOAT.value || (base.size !== 4 && base.size !== 8)) {
      throw new Error('Data and trajectory of ISMRMRD acquisitions must be sequences of floating point numbers')
    }
  }
  const arrays = variable.map(() => new Array<Float32Array>(length))
  const word = members.data.size / 2
  let batch = 64
  for (let start = 0; start < length; ) {
    const rows = Math.min(batch, length - start)
    const count = [BigInt(rows)]
    const pointer = module._malloc(rows * type.size)
    let copied = 0
    try {
      module.get_dataset_data(file.file_id, path, count, [BigInt(start)], [1n], BigInt(pointer))
      const memory = module.HEAPU8
      const view = new DataView(memory.buffer, pointer, rows * type.size)
      for (const { offset, width, bytes } of columns) {
        for (let row = 0, i = start * width; row < rows; row++) {
          const first = pointer + row * type.size + offset
          for (let k = 0; k < width; k++, i++) bytes[i] = memory[first + k]
        }
      }
      const address = (offset: number): number => (word === 4 ? view.getUint32(offset, true) : Number(view.getBigUint64(offset, true)))
      variable.forEach((member, m) => {
        for (let row = 0; row < rows; row++) {
          const at = row * type.size + member.offset
          arrays[m][start + row] = floats(module, address(at + word), address(at), member.vlen_type!)
          copied += arrays[m][start + row].byteLength
        }
      })
      module.reclaim_vlen_memory_count(file.file_id, path, '', BigInt(pointer), count)
    } finally {
      module._free(pointer)
    }
    start += rows
    batch = Math.max(1, Math.min(BATCH_ROWS, Math.floor((BATCH_BYTES * rows) / Math.max(copied, 1))))
  }
  return { length, ...head, data: arrays[0], traj: arrays[1] } as unknown as IsmrmrdAcquisitions
}

/** The header is a string of bytes that the file may declare as ASCII although it is UTF-8. */
function readXml(file: H5File, path: string): string {
  const dataset = file.get(path) as Dataset
  const text = [dataset.value].flat()[0] as string
  if (dataset.metadata.cset === 1) return text
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(Uint8Array.from(text, (c) => c.charCodeAt(0)))
  } catch {
    return text
  }
}

/**
 * Read the header and the acquisitions of one dataset group of an ISMRMRD file.
 *
 * `source` is the content of the file, a browser `File` or `Blob`, or under Node the path of the file. File
 * content is read in place and must not change until the result is there.
 */
export async function readIsmrmrd(source: IsmrmrdSource, options: ReadIsmrmrdOptions = {}): Promise<IsmrmrdFile> {
  const opened = await openHdf5(source)
  try {
    const datasets = opened.file.keys().sort()
    const choice = options.dataset ?? 'dataset'
    const dataset = typeof choice === 'number' ? datasets.at(choice) : choice
    if (dataset === undefined || !datasets.includes(dataset)) {
      throw new Error(`ISMRMRD dataset ${choice} not found. The file has the datasets ${datasets.join(', ')}`)
    }
    const xml = readXml(opened.file, `${dataset}/xml`)
    const acquisitions = readAcquisitions(opened, `${dataset}/data`)
    return { datasets, dataset, xml, header: parseIsmrmrdHeader(xml), acquisitions }
  } finally {
    opened.close()
  }
}
