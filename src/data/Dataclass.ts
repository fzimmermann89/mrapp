import type { Dataset, Group } from 'h5wasm'
import { Tensor, broadcastShapes, item, tensor } from '../tensor/index.ts'
import type { DType, Index, Shape } from '../tensor/index.ts'
import { Indexer } from '../utils/indexing.ts'
import type { HasIndex, IndexerSpec } from '../utils/indexing.ts'
import { reduceRepeat } from '../utils/reduceRepeat.ts'
import { broadcastShapesExcept, broadcastedConcatenate, broadcastedRearrange, normalizeIndex, normalizeIndices } from '../utils/reshape.ts'
import { ARRAYS, openHdf5 } from './ismrmrd/readIsmrmrd.ts'
import type { IsmrmrdSource, OpenFile } from './ismrmrd/readIsmrmrd.ts'

/** Thrown if the shapes of the fields of a container cannot be broadcast. */
export class InconsistentShapeError extends Error {
  constructor(shapes: Shape[]) {
    super(`The shapes of the fields are not broadcastable. Found shapes: ${shapes.map((s) => `[${s}]`).join(', ')}.`)
  }
}

/** Field values other than tensors and containers that take part in the operations of a container, e.g. `Rotation`. */
export interface DataclassLike extends HasIndex {
  readonly shape: Shape
  reduceRepeats(tol?: number, dims?: readonly number[]): Promise<this>
  broadcastedRearrange(pattern: string, broadcastedShape: Shape, sizes?: Record<string, number>): this
  concatenate(others: this[], dim: number): this
  expand(shape: Shape): this
  equals?(other: unknown): Promise<boolean>
}

const isLike = (value: unknown): value is DataclassLike =>
  typeof value === 'object' && value !== null && !(value instanceof Tensor) && !(value instanceof Dataclass) && 'indexWith' in value

const hasShape = (value: unknown): value is { shape: Shape } =>
  typeof value === 'object' && value !== null && 'shape' in value && Array.isArray((value as { shape: unknown }).shape)

/** The fields of a container as stored in an MR2 file, with camelCase names. */
type Mr2Fields = Record<string, any>

const MR2_VERSION = 1
const MR2_CLASSES = new Map<string, (fields: Mr2Fields) => unknown>()

/**
 * Make a class loadable from MR2 files.
 *
 * `className` is the name of the Python class, `create` builds the object from the stored fields.
 */
export function registerMr2(className: string, create: (fields: Mr2Fields) => unknown): void {
  MR2_CLASSES.set(className, create)
}

/** A dataset of numbers as tensor: floats as `float32`, complex numbers as `complex64`, integers as `int32`. */
function mr2Tensor(module: OpenFile['module'], dataset: Dataset): Tensor {
  const metadata = dataset.metadata
  const classes = module.H5T_class_t
  const base = metadata.compound_type?.members[0] ?? metadata
  const size = metadata.size * metadata.total_size
  const pointer = module._malloc(size)
  let bytes: Uint8Array
  try {
    module.get_dataset_data(dataset.file_id, dataset.path, null, null, null, BigInt(pointer))
    bytes = module.HEAPU8.slice(pointer, pointer + size)
  } finally {
    module._free(pointer)
  }
  const float = base.type === classes.H5T_FLOAT.value
  let values = new ARRAYS[`${float ? 'f' : base.signed ? 'i' : 'u'}${base.size}` as keyof typeof ARRAYS](bytes.buffer as ArrayBuffer)
  if (typeof values[0] === 'bigint') values = Int32Array.from(values as BigInt64Array, Number)
  let dtype: DType = float ? 'float32' : 'int32'
  if (metadata.compound_type) dtype = 'complex64'
  else if (metadata.type === classes.H5T_ENUM.value) dtype = 'bool'
  return tensor(values as Float32Array, { shape: metadata.shape!, dtype })
}

/** Restore the object stored in a group of an MR2 file. */
function mr2LoadFromGroup(module: OpenFile['module'], group: Group): unknown {
  const fields: Mr2Fields = {}
  for (const name of group.keys()) {
    const item = group.get(name) as Group | Dataset
    const pyType = item.attrs.py_type?.value
    // `None`, which pull request 179 of the Python package stores as an empty dataset, is a missing field
    if (pyType === 'None') continue
    let value: unknown
    if (item.type === 'Group') value = mr2LoadFromGroup(module, item as Group)
    else if (pyType === 'torch.Tensor') value = mr2Tensor(module, item as Dataset)
    else {
      value = (item as Dataset).value
      if (typeof value === 'bigint') value = Number(value)
      if (pyType === 'list' || pyType === 'tuple') value = Array.from(value as ArrayLike<number>, Number)
      else if (pyType === 'bool') value = Boolean(value)
      else if (pyType === 'timestamp') value = new Date((value as number) * 1000)
      else if (!['enum', 'str', 'int', 'float'].includes(pyType as string)) throw new Error(`Unknown type '${pyType}' for dataset '${name}'`)
    }
    fields[name.replace(/_(\w)/g, (_, letter: string) => letter.toUpperCase())] = value
  }
  const className = group.attrs.class_name?.value as string
  const create = MR2_CLASSES.get(className)
  if (!create) throw new Error(`Unsupported MR2 class '${className}'`)
  return create(fields)
}

/**
 * Base class of the data containers.
 *
 * The fields of a container are its own enumerable properties: tensors, other containers, rotations, and plain
 * values. Tensors are immutable, so copies of a container share them. Fields store dimensions along which their
 * values repeat as singletons; the shape of a container is the shape its fields broadcast to.
 *
 * Collapsing repeated dimensions needs the values on the host. `await X.create(...)` therefore takes the place
 * of the Python constructors, which collapse them; `new X(...)` keeps the fields as they are.
 */
export abstract class Dataclass {
  /** Create a container and reduce the dimensions along which the values of a field repeat to singletons. Reads values back. */
  static create<T extends Dataclass, A extends unknown[]>(this: new (...args: A) => T, ...args: A): Promise<T> {
    return new this(...args).reduceRepeats(undefined, undefined, false)
  }

  /**
   * Load a container from an MR2 file.
   *
   * MR2 is a file format of the Python package based on HDF5, written by `save_as_mr2`. `source` is the content
   * of the file, a browser `File` or `Blob`, or under Node the path of the file. The file has to hold an object
   * of exactly this class, not of a subclass.
   */
  static async fromFile<T extends Dataclass>(this: abstract new (...args: never[]) => T, source: IsmrmrdSource): Promise<T> {
    const { module, file, close } = await openHdf5(source)
    try {
      const version = Number(file.attrs.version?.value)
      if (version !== MR2_VERSION) console.warn(`Unsupported MR2 version ${version}. Only version ${MR2_VERSION} is supported.`)
      const instance = mr2LoadFromGroup(module, file)
      if ((instance as object).constructor !== this) throw new Error(`Loaded class '${file.attrs.class_name?.value}' does not match requested type ${this.name}`)
      return instance as T
    } finally {
      close()
    }
  }

  /** Identify MR2 storage in an HDF5 file. */
  static async isMr2File(source: IsmrmrdSource): Promise<boolean> {
    const { file, close } = await openHdf5(source)
    try {
      return 'class_name' in file.attrs && 'py_module' in file.attrs
    } finally {
      close()
    }
  }

  /** The fields as `[name, value]` pairs. */
  items(): [string, unknown][] {
    return Object.entries(this)
  }

  /** A copy of the container without copying its fields. */
  protected shallowCopy(): this {
    return Object.assign(Object.create(Object.getPrototypeOf(this)), this)
  }

  /**
   * A new container with `fn` applied to all fields.
   *
   * With `recurse`, `fn` is applied to the fields of nested containers instead of to the containers.
   */
  apply(fn: (value: unknown, name: string) => unknown, options: { recurse?: boolean } = {}): this {
    return this.applyMemo(fn, options.recurse ?? true, new Map())
  }

  private applyMemo(fn: (value: unknown, name: string) => unknown, recurse: boolean, memo: Map<unknown, unknown>): this {
    const result = this.shallowCopy()
    for (const [name, data] of this.items()) {
      const isObject = typeof data === 'object' && data !== null
      let applied: unknown
      if (isObject && memo.has(data)) applied = memo.get(data)
      else if (recurse && data instanceof Dataclass) applied = data.applyMemo(fn, recurse, memo)
      else applied = fn(data, name)
      if (isObject) memo.set(data, applied)
      ;(result as Record<string, unknown>)[name] = applied
    }
    return result
  }

  /** A new container with `fn` applied to all tensors, also those of nested containers. Other fields are kept. */
  applyTensors(fn: (value: Tensor, name: string) => Tensor): this {
    return this.apply((value, name) => (value instanceof Tensor ? fn(value, name) : value))
  }

  /** All tensors of the container and of nested containers. */
  tensors(): Tensor[] {
    return this.items().flatMap(([, value]) => {
      if (value instanceof Tensor) return [value]
      if (value instanceof Dataclass) return value.tensors()
      return []
    })
  }

  /** A copy of the container and its nested containers and lists. Tensors are immutable and shared. */
  clone(): this {
    return this.apply((value) => (Array.isArray(value) ? [...value] : value))
  }

  /** The same values, cut off from the autograd graph. */
  detach(): this {
    return this.applyTensors((value) => value.detach())
  }

  /**
   * Reduce dimensions of all fields along which the values repeat to singletons. Reads values back.
   *
   * Values that differ by at most `tol` count as equal; complex tensors are always compared exactly.
   * Only the dimensions `dims` are considered, by default all. With `recurse` the fields of nested containers
   * are reduced as well. Returns a new container.
   */
  async reduceRepeats(tol = 1e-6, dims?: readonly number[], recurse = true): Promise<this> {
    const result = this.shallowCopy()
    const reduce = async ([name, data]: [string, unknown]): Promise<void> => {
      let reduced = data
      // complex fields are measured data of arbitrary scale: only exact repeats are reduced
      if (data instanceof Tensor) reduced = await reduceRepeat(data, data.dtype === 'complex64' ? 0 : tol, dims)
      else if (data instanceof Dataclass && recurse) reduced = await data.reduceRepeats(tol, dims)
      else if (isLike(data)) reduced = await data.reduceRepeats(tol, dims)
      ;(result as Record<string, unknown>)[name] = reduced
    }
    await Promise.all(this.items().map(reduce))
    return result
  }

  /** The smallest shape all fields can be broadcast to. No field needs to have this shape. */
  get shape(): number[] {
    const shapes = this.items().flatMap(([, data]) => (hasShape(data) ? [data.shape] : []))
    try {
      return broadcastShapes(...shapes)
    } catch {
      throw new InconsistentShapeError(shapes)
    }
  }

  get ndim(): number {
    return this.shape.length
  }

  toString(): string {
    let shape = 'with inconsistent shape'
    try {
      shape = `with (broadcasted) shape [${this.shape}]`
    } catch {
      // keep the note about the inconsistent shape
    }
    const fields = this.items()
      .filter(([name, value]) => !name.startsWith('_') && value !== undefined && value !== null)
      .map(([name, value]) => `  ${name}: ${value instanceof Dataclass ? value.shortString() : String(value)}`)
    return [`${this.constructor.name} ${shape}.`, ...fields].join('\n')
  }

  /** The class name with the shape. */
  shortString(): string {
    const shape = this.shape
    return shape.length ? `${this.constructor.name}<${shape.join(', ')}>` : this.constructor.name
  }

  /**
   * Index all fields consistently, see `Indexer` for the rules.
   *
   * `data.index(0, null, [0, 4])` is `data[0, :, 0:4]` in Python. Indexing never removes dimensions.
   */
  index(...index: IndexerSpec[]): this {
    return this.indexWith(new Indexer(this.shape, index))
  }

  /** Index all fields with an existing indexer. */
  indexWith(indexer: Indexer): this {
    const memo = new Map<unknown, unknown>()
    const applyIndex = (data: unknown): unknown => {
      if (data instanceof Tensor) return indexer.apply(data)
      if (data instanceof Dataclass) return data.applyMemo(applyIndex, false, memo)
      if (isLike(data)) return data.indexWith(indexer)
      return data
    }
    return this.applyMemo(applyIndex, false, memo)
  }

  /**
   * Rearrange the dimensions of all fields with an einops pattern, e.g. `'... k2 k1 k0 -> (... k2 k1) k0'`.
   *
   * The pattern describes the broadcast shape of the container. `sizes` gives sizes of axes that are split.
   */
  rearrange(pattern: string, sizes: Record<string, number> = {}): this {
    const memo = new Map<unknown, unknown>()
    const shape = this.shape
    const applyRearrange = (data: unknown): unknown => {
      if (data instanceof Tensor) return broadcastedRearrange(data, pattern, { broadcastedShape: shape, reduceViews: true, sizes })
      if (data instanceof Dataclass) return data.applyMemo(applyRearrange, false, memo)
      if (isLike(data)) return data.broadcastedRearrange(pattern, shape, sizes)
      return data
    }
    return this.applyMemo(applyRearrange, false, memo)
  }

  /** Remove singleton dimensions of the container, all of them or those in `dims`. */
  squeeze(dims?: number | readonly number[]): this {
    const shape = this.shape
    const removed = dims === undefined ? shape.flatMap((n, d) => (n === 1 ? [d] : [])) : normalizeIndices(shape.length, dims)
    if (!removed.length) return this
    const input = shape.map((_, d) => (removed.includes(d) ? '1' : `dim${d}`))
    return this.rearrange(`${input.join(' ')} -> ${input.filter((axis) => axis !== '1').join(' ')}`)
  }

  /** Insert `n` singleton dimensions at `dim`. */
  unsqueeze(dim: number, n = 1): this {
    if (n < 0) throw new Error('n must be non-negative')
    if (n === 0) return this
    const axes = this.shape.map((_, d) => `dim${d}`)
    const d = normalizeIndex(axes.length + 1, dim)
    return this.rearrange(`${axes.join(' ')} -> ${axes.toSpliced(d, 0, ...new Array<string>(n).fill('1')).join(' ')}`)
  }

  /** Swap two dimensions. */
  swapdims(dim0: number, dim1: number): this {
    const axes = this.shape.map((_, d) => `dim${d}`)
    const swapped = [...axes]
    ;[swapped[normalizeIndex(axes.length, dim0)], swapped[normalizeIndex(axes.length, dim1)]] = [axes.at(dim1)!, axes.at(dim0)!]
    return this.rearrange(`${axes.join(' ')} -> ${swapped.join(' ')}`)
  }

  /**
   * Split along `dim` into blocks of `size` elements.
   *
   * Consecutive blocks share `overlap` elements; a negative overlap leaves gaps. Within a block, elements are
   * `dilation` apart.
   */
  split(dim: number, size = 1, overlap = 0, dilation = 1): this[] {
    const shape = this.shape
    const d = normalizeIndex(shape.length, dim)
    if (size < 1) throw new Error('Size must be larger than 0')
    if (dilation < 1) throw new Error('Dilation must be larger than 0')
    if (overlap >= size) throw new Error('Overlap must be smaller than size')
    const span = (size - 1) * dilation + 1
    const result: this[] = []
    for (let start = 0; start < shape[d] - span + 1; start += span - overlap) {
      result.push(this.index(...new Array<Index>(d).fill(null), [start, start + span, dilation]))
    }
    return result
  }

  /**
   * Concatenate with other containers along `dim`.
   *
   * All dimensions but `dim` are broadcast. Lists are joined. Dimensions along which the values of a field repeat
   * are singletons in the result, which reads values back.
   */
  concatenate(others: this[], dim: number): Promise<this> {
    const objects = [this, ...others]
    const shapes = objects.map((obj) => obj.shape)
    let targetShapes: number[][]
    let d = 0
    if (shapes.every((shape) => shape.length === 0) && (dim === 0 || dim === -1)) targetShapes = objects.map(() => [1])
    else {
      targetShapes = broadcastShapesExcept(shapes, dim)
      d = normalizeIndex(targetShapes[0].length, dim)
    }
    const concatenateFields = <T extends Dataclass>(parts: T[]): T => {
      const result = parts[0].shallowCopy()
      for (const [name] of parts[0].items()) {
        const values = parts.map((obj) => (obj as Record<string, unknown>)[name])
        const [head, ...tail] = values
        let joined = head
        if (values.every((v) => Array.isArray(v))) joined = (values as unknown[][]).flat()
        else if (values.every((v) => v instanceof Tensor)) {
          joined = broadcastedConcatenate(
            (values as Tensor[]).map((v, k) => v.expand(targetShapes[k])),
            d,
          )
        } else if (values.every((v) => v instanceof Dataclass)) joined = concatenateFields(values as Dataclass[])
        else if (values.every(isLike)) {
          const padded = values.map((v) => [...new Array<number>(targetShapes[0].length - v.shape.length).fill(1), ...v.shape])
          const fieldShapes = broadcastShapesExcept(padded, d)
          const expanded = values.map((v, k) => v.expand(fieldShapes[k].with(d, targetShapes[k][d])))
          joined = expanded[0].concatenate(expanded.slice(1), d)
        } else if (hasConcatenate(head)) joined = head.concatenate(tail, d)
        ;(result as Record<string, unknown>)[name] = joined
      }
      return result
    }
    return concatenateFields(objects).reduceRepeats()
  }

  /** Stack with other containers along a new first dimension. */
  stack(others: this[]): Promise<this> {
    return this.index('new').concatenate(
      others.map((o) => o.index('new')),
      0,
    )
  }

  /**
   * Whether `other` is a container of the same class with equal fields.
   *
   * Tensors are compared after broadcasting. Reads values back.
   */
  async equals(other: unknown): Promise<boolean> {
    if (!(other instanceof Dataclass) || other.constructor !== this.constructor) return false
    if (this === other) return true
    for (const [name, a] of this.items()) {
      const b = (other as unknown as Record<string, unknown>)[name]
      if (a instanceof Tensor) {
        if (!(b instanceof Tensor)) return false
        // tensors whose shapes do not broadcast differ
        if (!(await item(() => a.eq(b).all()).catch(() => 0))) return false
      } else if (a instanceof Dataclass || hasEquals(a)) {
        if (!(await a.equals(b))) return false
      } else if (Array.isArray(a)) {
        if (!Array.isArray(b) || a.length !== b.length || a.some((v, k) => v !== b[k])) return false
      } else if (a instanceof Date) {
        if (!(b instanceof Date) || a.getTime() !== b.getTime()) return false
      } else if (a !== b && !(typeof a === 'object' && a !== null && typeof b === 'object' && b !== null)) return false
    }
    return true
  }

  /** Size of the first dimension. */
  get length(): number {
    return this.shape[0]
  }

  /** Iterate over the first dimension. The elements keep it as a singleton. */
  *[Symbol.iterator](): Iterator<this> {
    for (let i = 0; i < this.length; i++) yield this.index(i)
  }
}

const hasConcatenate = (value: unknown): value is { concatenate(others: unknown[], dim: number): unknown } =>
  typeof value === 'object' && value !== null && 'concatenate' in value

const hasEquals = (value: unknown): value is { equals(other: unknown): Promise<boolean> } =>
  typeof value === 'object' && value !== null && 'equals' in value
