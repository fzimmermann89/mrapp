import type { Dataset, Group } from 'h5wasm'
import { Tensor, broadcastShapes, cat, item, normalizeDim, normalizeDims, reduceRepeat, reduceView, tensor } from '../tensor/index.ts'
import type { DType, Index, Shape } from '../tensor/index.ts'
import { Indexer } from './Indexer.ts'
import type { HasIndex } from './Indexer.ts'
import { ARRAYS, openHdf5 } from './ismrmrd/readIsmrmrd.ts'
import type { IsmrmrdSource, OpenFile } from './ismrmrd/readIsmrmrd.ts'

/** Thrown if the fields of a container cannot be broadcast to a common shape. */
export class InconsistentShapeError extends Error {
  /**
   * @param shapes - The shapes of the fields.
   */
  constructor(shapes: Shape[]) {
    super(`The shapes of the fields are not broadcastable. Found shapes: ${shapes.map((s) => `[${s}]`).join(', ')}.`)
  }
}

/**
 * Field values other than tensors and containers that take part in the operations of a container, e.g.
 * `Rotation` and `SpatialDimension`.
 */
export interface DataclassLike extends HasIndex {
  /** Batch shape of the object. */
  readonly shape: Shape
  /** Reduce dimensions along which the values repeat within `tol` to singletons; only `dims` if given. */
  reduceRepeats(tol?: number, dims?: readonly number[]): Promise<this>
  /** Rearrange with an einops pattern that describes `broadcastedShape`, the shape of the surrounding container. */
  broadcastedRearrange(pattern: string, broadcastedShape: Shape, sizes?: Record<string, number>): this
  /** Concatenate with other instances along `dim`. */
  concatenate(others: this[], dim: number): this
  /** A view broadcast to `shape`. */
  expand(shape: Shape): this
  /** Whether `other` holds the same values. */
  equals?(other: unknown): Promise<boolean>
}

/** Whether `value` is a field value that implements `DataclassLike`. */
const isLike = (value: unknown): value is DataclassLike =>
  typeof value === 'object' && value !== null && !(value instanceof Tensor) && !(value instanceof Dataclass) && 'indexWith' in value

/** Whether `value` has a shape that enters the shape of the container. */
const hasShape = (value: unknown): value is { shape: Shape } =>
  typeof value === 'object' && value !== null && 'shape' in value && Array.isArray((value as { shape: unknown }).shape)

/** The fields of a container as stored in an MR2 file, with camelCase names. */
type Mr2Fields = Record<string, any>

/** Version of the MR2 format that is read. */
const MR2_VERSION = 1
/** Functions that create the objects of the registered classes, by the name of the Python class. */
const MR2_CLASSES = new Map<string, (fields: Mr2Fields) => unknown>()

/**
 * Make a class loadable from MR2 files.
 *
 * @param className - Name of the Python class, as stored in the attribute `class_name` of the file.
 * @param create - Builds the object from the stored fields. The names of the fields are converted to camelCase and
 *   fields stored as `None` are missing.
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
 * The base class adds to the fields:
 * - `apply` and `applyTensors`, which apply a function to all fields,
 * - `clone` and `detach`,
 * - indexing, rearranging, splitting and concatenating of all fields at once,
 * - loading from MR2 files.
 *
 * Collapsing repeated dimensions needs the values on the host. `await X.create(...)` therefore takes the place
 * of the Python constructors, which collapse them; `new X(...)` keeps the fields as they are. There are no
 * devices and no conversion of the precision: tensors are float32 or complex64.
 */
export abstract class Dataclass {
  /**
   * Create a container and reduce the dimensions along which the values of a field repeat to singletons. Reads
   * values back.
   *
   * @param args - Arguments of the constructor of the class.
   * @returns The container. Nested containers are kept as they are.
   */
  static create<T extends Dataclass, A extends unknown[]>(this: new (...args: A) => T, ...args: A): Promise<T> {
    return new this(...args).reduceRepeats(undefined, undefined, false)
  }

  /**
   * Load a container from an MR2 file.
   *
   * MR2 is a file format of the Python package based on HDF5, a simple serialization of its dataclasses that is
   * written by `save_as_mr2`. Floating point numbers are read as float32, complex numbers as complex64 and
   * integers as int32. A warning is logged if the version of the file is not 1. There is no writing of MR2 files.
   *
   * @param source - Content of the file, a browser `File` or `Blob`, or under Node the path of the file.
   * @returns The container. The file has to hold an object of exactly this class, not of a subclass.
   * @throws If the file holds another class or a class or type that is not supported.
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

  /**
   * Identify MR2 storage in an HDF5 file.
   *
   * @param source - Content of an HDF5 file, a browser `File` or `Blob`, or under Node the path of the file.
   * @returns Whether the root of the file has the attributes `class_name` and `py_module`.
   */
  static async isMr2File(source: IsmrmrdSource): Promise<boolean> {
    const { file, close } = await openHdf5(source)
    try {
      return 'class_name' in file.attrs && 'py_module' in file.attrs
    } finally {
      close()
    }
  }

  /**
   * Names and values of the fields.
   *
   * @returns One `[name, value]` pair per own enumerable property.
   */
  items(): [string, unknown][] {
    return Object.entries(this)
  }

  /** A copy of the container without copying its fields. */
  protected shallowCopy(): this {
    return Object.assign(Object.create(Object.getPrototypeOf(this)), this)
  }

  /**
   * Apply a function to all fields. Returns a new container.
   *
   * A value that is the field of several containers is passed to the function once and the result is shared.
   *
   * @param fn - Function applied to each field; its result is the field of the new container.
   * @param options.recurse - If `true` (default), the function is applied to the fields of nested containers
   *   instead of to the containers.
   * @returns The new container.
   */
  apply(fn: (value: unknown, name: string) => unknown, options: { recurse?: boolean } = {}): this {
    return this.applyMemo(fn, options.recurse ?? true, new Map())
  }

  /** `apply` with the map of the values that the function has already been applied to. */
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

  /**
   * Apply a function to all tensors, also those of nested containers. Returns a new container.
   *
   * @param fn - Function applied to each tensor field.
   * @returns The new container. Fields that are not tensors are kept.
   */
  applyTensors(fn: (value: Tensor, name: string) => Tensor): this {
    return this.apply((value, name) => (value instanceof Tensor ? fn(value, name) : value))
  }

  /**
   * All tensors of the container and of nested containers.
   *
   * @returns The tensors in the order of the fields. Tensors inside of other objects, e.g. rotations, are not
   *   included.
   */
  tensors(): Tensor[] {
    return this.items().flatMap(([, value]) => {
      if (value instanceof Tensor) return [value]
      if (value instanceof Dataclass) return value.tensors()
      return []
    })
  }

  /**
   * Copy the container.
   *
   * @returns A copy of the container, its nested containers and its lists. Tensors are immutable and shared with
   *   the original, as are other objects.
   */
  clone(): this {
    return this.apply((value) => (Array.isArray(value) ? [...value] : value))
  }

  /**
   * Detach the data from the autograd graph.
   *
   * @returns A new container with all tensors detached.
   */
  detach(): this {
    return this.applyTensors((value) => value.detach())
  }

  /**
   * Reduce dimensions of all fields along which the values repeat to singletons. Reads values back.
   *
   * @param tol - Values that differ by at most this count as equal. Complex tensors are always compared exactly,
   *   as they are measured data of arbitrary scale.
   * @param dims - Dimensions that are considered, by default all.
   * @param recurse - Whether the fields of nested containers are reduced as well.
   * @returns A new container.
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

  /**
   * The broadcasted shape of all fields with a shape.
   *
   * Each field is broadcastable to this shape; no field needs to have it.
   *
   * @throws InconsistentShapeError if the shapes cannot be broadcast.
   */
  get shape(): number[] {
    const shapes = this.items().flatMap(([, data]) => (hasShape(data) ? [data.shape] : []))
    try {
      return broadcastShapes(...shapes)
    } catch {
      throw new InconsistentShapeError(shapes)
    }
  }

  /** Number of dimensions of the broadcasted shape of all fields. */
  get ndim(): number {
    return this.shape.length
  }

  /** Class name, broadcasted shape and one line per field that is set. */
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

  /** The class name with the shape, e.g. `KData<1, 8, 1, 256, 256>`. */
  shortString(): string {
    const shape = this.shape
    return shape.length ? `${this.constructor.name}<${shape.join(', ')}>` : this.constructor.name
  }

  /**
   * Index all fields consistently, see `Indexer` for the rules.
   *
   * The index refers to the broadcasted shape of the container. `data.index(0, null, [0, 4])` is `data[0, :, 0:4]`
   * in Python. Indexing never removes dimensions: an integer keeps a singleton.
   *
   * @param index - One entry per dimension: an integer, `null` for all elements, a slice `[start, stop, step]`,
   *   `'...'`, `'new'` for a new dimension, integer positions as `Int32Array` or int32 tensor, or a boolean mask.
   * @returns The indexed container.
   */
  index(...index: Index[]): this {
    return this.indexWith(new Indexer(this.shape, index))
  }

  /**
   * Index all fields with an existing indexer.
   *
   * @param indexer - Indexer created for the broadcasted shape of this container.
   * @returns The indexed container.
   */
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
   * Rearrange the dimensions of all fields with an einops pattern.
   *
   * Similar to `einops.rearrange`. The pattern describes the broadcasted shape of the container.
   *
   * ```ts
   * // split the phase encode lines into 8 cardiac phases
   * data.rearrange('batch coils k2 (phase k1) k0 -> batch phase coils k2 k1 k0', { phase: 8 })
   * // split the k-space samples into 64 k1 and 64 k2 lines
   * data.rearrange('... 1 1 (k2 k1 k0) -> ... k2 k1 k0', { k2: 64, k1: 64, k0: 128 })
   * ```
   *
   * @param pattern - Pattern of the rearrangement, see `einops.rearrange`.
   * @param sizes - Lengths of axes that the pattern does not determine, by name.
   * @returns The rearranged container.
   */
  rearrange(pattern: string, sizes: Record<string, number> = {}): this {
    const memo = new Map<unknown, unknown>()
    const shape = this.shape
    const applyRearrange = (data: unknown): unknown => {
      if (data instanceof Tensor) return reduceView(data.expand(shape).rearrange(pattern, sizes))
      if (data instanceof Dataclass) return data.applyMemo(applyRearrange, false, memo)
      if (isLike(data)) return data.broadcastedRearrange(pattern, shape, sizes)
      return data
    }
    return this.applyMemo(applyRearrange, false, memo)
  }

  /**
   * Remove singleton dimensions.
   *
   * @param dims - Dimensions to remove, which have to be singletons of the broadcasted shape. By default all
   *   singleton dimensions.
   * @returns The squeezed container; the container itself if nothing is removed.
   */
  squeeze(dims?: number | readonly number[]): this {
    const shape = this.shape
    const removed = dims === undefined ? shape.flatMap((n, d) => (n === 1 ? [d] : [])) : normalizeDims(dims, shape.length)
    if (!removed.length) return this
    const input = shape.map((_, d) => (removed.includes(d) ? '1' : `dim${d}`))
    return this.rearrange(`${input.join(' ')} -> ${input.filter((axis) => axis !== '1').join(' ')}`)
  }

  /**
   * Insert singleton dimensions.
   *
   * @param dim - Dimension at which the singleton dimensions are inserted.
   * @param n - Number of singleton dimensions to insert.
   * @returns The container with the new dimensions.
   * @throws If `n` is negative.
   */
  unsqueeze(dim: number, n = 1): this {
    if (n < 0) throw new Error('n must be non-negative')
    if (n === 0) return this
    const axes = this.shape.map((_, d) => `dim${d}`)
    const d = normalizeDim(dim, axes.length + 1)
    return this.rearrange(`${axes.join(' ')} -> ${axes.toSpliced(d, 0, ...new Array<string>(n).fill('1')).join(' ')}`)
  }

  /**
   * Swap two dimensions.
   *
   * @param dim0 - First dimension to swap.
   * @param dim1 - Second dimension to swap.
   * @returns The container with the dimensions swapped.
   */
  swapdims(dim0: number, dim1: number): this {
    const axes = this.shape.map((_, d) => `dim${d}`)
    const swapped = [...axes]
    ;[swapped[normalizeDim(dim0, axes.length)], swapped[normalizeDim(dim1, axes.length)]] = [axes.at(dim1)!, axes.at(dim0)!]
    return this.rearrange(`${axes.join(' ')} -> ${swapped.join(' ')}`)
  }

  /**
   * Split into full windows along a dimension.
   *
   * Incomplete trailing windows are omitted. Each window contains `size` elements and spans
   * `(size - 1) * dilation + 1` input positions. If the dimension has 6 elements:
   * - size 2, overlap 0, dilation 1 gives the elements (0, 1), (2, 3) and (4, 5),
   * - size 2, overlap 1, dilation 1 gives (0, 1), (1, 2), (2, 3), (3, 4) and (4, 5),
   * - size 2, overlap 0, dilation 2 gives (0, 2) and (3, 5),
   * - size 2, overlap -1, dilation 1 gives (0, 1) and (3, 4).
   *
   * @param dim - Dimension to split along.
   * @param size - Number of elements in each split.
   * @param overlap - Number of input positions by which the spans of consecutive windows overlap. Has to be smaller
   *   than `size`. The stride is `(size - 1) * dilation + 1 - overlap`. A negative overlap leaves gaps.
   * @param dilation - Spacing between the elements of a split.
   * @returns The splits.
   * @throws If `size` or `dilation` is below 1, or `overlap` is not smaller than `size`.
   */
  split(dim: number, size = 1, overlap = 0, dilation = 1): this[] {
    const shape = this.shape
    const d = normalizeDim(dim, shape.length)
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
   * Concatenate other instances to this instance.
   *
   * Tensor fields are broadcast against each other in all dimensions but `dim` and concatenated along `dim`.
   * Nested containers use the broadcasted shapes of their parents for all their fields. Other objects that can be
   * concatenated and expanded, e.g. `Rotation`, use the extent of the parent along `dim` and keep shared singleton
   * dimensions elsewhere. Lists are joined. Other fields are taken from this instance. Dimensions along which the
   * values of a field repeat are singletons in the result, which reads values back.
   *
   * @param others - Other instances to concatenate.
   * @param dim - Dimension to concatenate along.
   * @returns The concatenated container.
   */
  concatenate(others: this[], dim: number): Promise<this> {
    const objects = [this, ...others]
    const shapes = objects.map((obj) => obj.shape)
    let targetShapes: number[][]
    let d = 0
    if (shapes.every((shape) => shape.length === 0) && (dim === 0 || dim === -1)) targetShapes = objects.map(() => [1])
    else {
      targetShapes = broadcastShapesExcept(shapes, dim)
      d = normalizeDim(dim, targetShapes[0].length)
    }
    const concatenateFields = <T extends Dataclass>(parts: T[]): T => {
      const result = parts[0].shallowCopy()
      for (const [name] of parts[0].items()) {
        const values = parts.map((obj) => (obj as Record<string, unknown>)[name])
        const [head, ...tail] = values
        let joined = head
        if (values.every((v) => Array.isArray(v))) joined = (values as unknown[][]).flat()
        else if (values.every((v) => v instanceof Tensor)) {
          joined = reduceView(
            cat(
              (values as Tensor[]).map((v, k) => v.expand(targetShapes[k])),
              d,
            ),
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

  /**
   * Stack with other instances along a new first dimension.
   *
   * @param others - Other instances to stack.
   * @returns The stacked container, with this instance first.
   */
  stack(others: this[]): Promise<this> {
    return this.index('new').concatenate(
      others.map((o) => o.index('new')),
      0,
    )
  }

  /**
   * Compare with another container. Reads values back.
   *
   * @param other - Value to compare with.
   * @returns Whether `other` is a container of the same class with equal fields. Tensors are compared after
   *   broadcasting; tensors whose shapes do not broadcast differ. Plain objects are not compared.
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

/**
 * Broadcast shapes against each other, except along one dimension.
 *
 * Inputs are first left-padded with ones to a common number of dimensions. All dimensions except `dim` are then
 * broadcast normally. Each output shape keeps its input's original size along `dim`.
 *
 * @param shapes - Shapes to broadcast.
 * @param dim - Dimension to exclude from broadcasting. Negative values are normalized relative to the common
 *   (left-padded) number of dimensions.
 * @returns One target shape per input; they agree in every dimension except `dim`.
 */
function broadcastShapesExcept(shapes: readonly Shape[], dim: number): number[][] {
  const ndim = Math.max(...shapes.map((shape) => shape.length))
  const padded = shapes.map((shape) => [...new Array<number>(ndim - shape.length).fill(1), ...shape])
  const d = normalizeDim(dim, ndim)
  const common = broadcastShapes(...padded.map((shape) => shape.with(d, 1)))
  return padded.map((shape) => common.with(d, shape[d]))
}

/** Whether `value` has a method `concatenate`. */
const hasConcatenate = (value: unknown): value is { concatenate(others: unknown[], dim: number): unknown } =>
  typeof value === 'object' && value !== null && 'concatenate' in value

/** Whether `value` has a method `equals`. */
const hasEquals = (value: unknown): value is { equals(other: unknown): Promise<boolean> } =>
  typeof value === 'object' && value !== null && 'equals' in value
