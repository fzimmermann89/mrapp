import { acquire, download, release, upload } from '../backend/device.ts'
import type { Buffer } from '../backend/device.ts'
import { Complex, bytesOf, isComplex } from './dtype.ts'
import type { DType, Scalar } from './dtype.ts'
import * as fourier from './fft.ts'
import * as gather from './gather.ts'
import * as map from './map.ts'
import * as reduce from './reduce.ts'
import * as views from './views.ts'

/** Largest number of dimensions a kernel can address. */
export const MAX_RANK = 12

export type Shape = readonly number[]

export const sizeOf = (shape: Shape): number => shape.reduce((a, b) => a * b, 1)

export function contiguousStrides(shape: Shape): number[] {
  const strides = new Array<number>(shape.length)
  let stride = 1
  for (let d = shape.length - 1; d >= 0; d--) {
    strides[d] = stride
    stride *= shape[d]
  }
  return strides
}

/** Reference counted memory of the backend shared by a tensor and its views. */
export class Storage {
  readonly buffer: Buffer
  /** Gives the buffer back when no tensor uses it any more: to the pool of the backend, or to the library that owns it. */
  private readonly release: () => void
  refs = 0
  constructor(buffer: Buffer, free = (): void => release(buffer)) {
    this.buffer = buffer
    this.release = free
  }
  retain(): this {
    this.refs++
    return this
  }
  free(): void {
    if (--this.refs === 0) this.release()
  }
}

const finalizer = new FinalizationRegistry<Storage>((storage) => storage.free())
/** The scopes of the synchronous code that is running, innermost last. It is empty whenever code awaits. */
const scopes: Set<Tensor>[] = []
/** The scopes of the `tidyAsync` calls that have not resolved yet. */
const asyncScopes = new Set<Set<Tensor>>()
let created = 0

/** Cotangent of one input of an operation. A function is only called if the input is differentiated. */
export type Cotangent = Tensor | null | undefined | (() => Tensor | null | undefined)

/** Node of the autograd graph: maps the cotangent of the output to cotangents of the inputs. */
export interface GradNode {
  /** The inputs with gradient. */
  inputs: Tensor[]
  /** The tensors whose values the vjp reads. `tidy` keeps them with the graph and frees the other tensors of it. */
  reads: Tensor[]
  vjp: (grad: Tensor) => (Tensor | null | undefined)[]
}

let gradEnabled = true

/** Run `fn` without recording operations for differentiation. */
export function noGrad<T>(fn: () => T): T {
  const previous = gradEnabled
  gradEnabled = false
  try {
    return fn()
  } finally {
    gradEnabled = previous
  }
}

export function withGrad<T>(enabled: boolean, fn: () => T): T {
  const previous = gradEnabled
  gradEnabled = enabled
  try {
    return fn()
  } finally {
    gradEnabled = previous
  }
}

export type Operand = Tensor | Scalar

/**
 * Attach the vector-Jacobian product of an operation to its result.
 *
 * `vjp` returns one cotangent per entry of `inputs`. It may only read the values of the tensors in `reads`, by
 * default `out` and all `inputs`, so that `tidy` can tell which tensors a graph needs; shapes and dtypes are
 * always there. Cotangents are reduced to the shape and dtype of their input by the engine.
 */
export function record(out: Tensor, inputs: Operand[], vjp: (grad: Tensor) => Cotangent[], reads?: Tensor[]): Tensor {
  if (!gradEnabled) return out
  const tracked = inputs.map((x) => x instanceof Tensor && x.requiresGrad)
  if (!tracked.some(Boolean)) return out
  const evaluate = (cotangent: Cotangent): Tensor | null | undefined => (typeof cotangent === 'function' ? cotangent() : cotangent)
  out.requiresGrad = true
  out.node = {
    inputs: inputs.filter((_, k) => tracked[k]) as Tensor[],
    reads: reads ?? [out, ...(inputs.filter((x) => x instanceof Tensor) as Tensor[])],
    vjp: (grad) =>
      vjp(grad)
        .filter((_, k) => tracked[k])
        .map(evaluate),
  }
  return out
}

/** N-dimensional array on the GPU. Tensors are immutable; operations return new tensors or views. */
export class Tensor {
  readonly shape: Shape
  readonly dtype: DType
  readonly strides: readonly number[]
  readonly offset: number
  readonly storage: Storage
  /** Counts the tensors in the order of their creation. */
  readonly serial = created++
  /** Host copy of the values, kept for integer tensors created from host data so they can be used as indices. */
  host?: Int32Array
  node?: GradNode
  requiresGrad = false
  disposed = false
  /** Set by `keep`: only `dispose` frees the tensor. */
  kept = false

  constructor(storage: Storage, shape: Shape, dtype: DType, strides?: readonly number[], offset = 0) {
    if (shape.length > MAX_RANK) throw new Error(`Tensors with more than ${MAX_RANK} dimensions are not supported`)
    this.storage = storage.retain()
    this.shape = shape
    this.dtype = dtype
    this.strides = strides ?? contiguousStrides(shape)
    this.offset = offset
    finalizer.register(this, storage, this)
    scopes.at(-1)?.add(this)
  }

  /** New tensor with uninitialised values. */
  static empty(shape: Shape, dtype: DType): Tensor {
    return new Tensor(new Storage(acquire(Math.max(1, sizeOf(shape)) * bytesOf(dtype))), shape, dtype)
  }

  get rank(): number {
    return this.shape.length
  }

  get size(): number {
    return sizeOf(this.shape)
  }

  get isContiguous(): boolean {
    const natural = contiguousStrides(this.shape)
    return this.shape.every((n, d) => n === 1 || this.strides[d] === natural[d])
  }

  /** Another view of the same storage. Does not record a gradient. */
  view(shape: Shape, strides: readonly number[], offset: number, dtype: DType = this.dtype): Tensor {
    return new Tensor(this.storage, shape, dtype, strides, offset)
  }

  /** Same values, cut off from the autograd graph. */
  detach(): Tensor {
    const out = this.view(this.shape, this.strides, this.offset)
    out.host = this.host
    return out
  }

  /** Free the GPU memory once no other view uses it. */
  dispose(): void {
    if (this.disposed) return
    this.disposed = true
    finalizer.unregister(this)
    for (const scope of scopes) scope.delete(this)
    for (const scope of asyncScopes) scope.delete(this)
    this.storage.free()
  }

  /** Copy the values to the host in C order. Complex values are interleaved as (re, im). */
  async data(): Promise<Float32Array | Int32Array> {
    // the detached view is freed at once, or it would keep the memory of this tensor until garbage collection
    const dense = this.isContiguous ? this : tidy(() => map.copy(this.detach()))
    // the values stay in place until they are read, also if the tensor is disposed meanwhile
    const storage = dense.storage.retain()
    if (dense !== this) dense.dispose()
    const bytes = await download(storage.buffer, dense.offset * bytesOf(this.dtype), this.size * bytesOf(this.dtype)).finally(() => storage.free())
    if (this.dtype === 'float32' || this.dtype === 'complex64') return new Float32Array(bytes)
    return new Int32Array(bytes)
  }

  /** Values as numbers, booleans or `Complex` in C order. */
  async values(): Promise<Scalar[]> {
    const data = await this.data()
    if (this.dtype === 'bool') return Array.from(data, (v) => v !== 0)
    if (!isComplex(this.dtype)) return Array.from(data)
    return Array.from({ length: this.size }, (_, i) => new Complex(data[2 * i], data[2 * i + 1]))
  }

  /** The value of a tensor with a single element. */
  async item(): Promise<number> {
    if (this.size !== 1) throw new Error(`item() needs a single element, got shape [${this.shape}]`)
    return (await this.data())[0]
  }

  toString(): string {
    return `Tensor(shape=[${this.shape}], dtype=${this.dtype})`
  }

  // Operations as methods: `x.add(y)` is `add(x, y)`. See the functions for documentation.

  add(other: Operand): Tensor {
    return map.add(this, other)
  }
  sub(other: Operand): Tensor {
    return map.sub(this, other)
  }
  /** `other - this`. */
  rsub(other: Operand): Tensor {
    return map.sub(other, this)
  }
  mul(other: Operand): Tensor {
    return map.mul(this, other)
  }
  div(other: Operand): Tensor {
    return map.div(this, other)
  }
  floorDivide(other: Operand): Tensor {
    return map.floorDivide(this, other)
  }
  remainder(other: Operand): Tensor {
    return map.remainder(this, other)
  }
  pow(other: Operand): Tensor {
    return map.pow(this, other)
  }
  maximum(other: Operand): Tensor {
    return map.maximum(this, other)
  }
  minimum(other: Operand): Tensor {
    return map.minimum(this, other)
  }
  atan2(other: Operand): Tensor {
    return map.atan2(this, other)
  }
  eq(other: Operand): Tensor {
    return map.eq(this, other)
  }
  ne(other: Operand): Tensor {
    return map.ne(this, other)
  }
  lt(other: Operand): Tensor {
    return map.lt(this, other)
  }
  le(other: Operand): Tensor {
    return map.le(this, other)
  }
  gt(other: Operand): Tensor {
    return map.gt(this, other)
  }
  ge(other: Operand): Tensor {
    return map.ge(this, other)
  }
  logicalAnd(other: Operand): Tensor {
    return map.logicalAnd(this, other)
  }
  logicalOr(other: Operand): Tensor {
    return map.logicalOr(this, other)
  }
  logicalNot(): Tensor {
    return map.logicalNot(this)
  }
  neg(): Tensor {
    return map.neg(this)
  }
  abs(): Tensor {
    return map.abs(this)
  }
  sgn(): Tensor {
    return map.sgn(this)
  }
  conj(): Tensor {
    return map.conj(this)
  }
  angle(): Tensor {
    return map.angle(this)
  }
  exp(): Tensor {
    return map.exp(this)
  }
  expm1(): Tensor {
    return map.expm1(this)
  }
  log(): Tensor {
    return map.log(this)
  }
  log1p(): Tensor {
    return map.log1p(this)
  }
  sqrt(): Tensor {
    return map.sqrt(this)
  }
  square(): Tensor {
    return map.square(this)
  }
  reciprocal(): Tensor {
    return map.reciprocal(this)
  }
  sin(): Tensor {
    return map.sin(this)
  }
  cos(): Tensor {
    return map.cos(this)
  }
  tan(): Tensor {
    return map.tan(this)
  }
  asin(): Tensor {
    return map.asin(this)
  }
  acos(): Tensor {
    return map.acos(this)
  }
  atan(): Tensor {
    return map.atan(this)
  }
  sinh(): Tensor {
    return map.sinh(this)
  }
  cosh(): Tensor {
    return map.cosh(this)
  }
  tanh(): Tensor {
    return map.tanh(this)
  }
  sigmoid(): Tensor {
    return map.sigmoid(this)
  }
  relu(): Tensor {
    return map.relu(this)
  }
  erf(): Tensor {
    return map.erf(this)
  }
  sinc(): Tensor {
    return map.sinc(this)
  }
  floor(): Tensor {
    return map.floor(this)
  }
  ceil(): Tensor {
    return map.ceil(this)
  }
  round(): Tensor {
    return map.round(this)
  }
  isFinite(): Tensor {
    return map.isFinite(this)
  }
  isNaN(): Tensor {
    return map.isNaN(this)
  }
  copy(): Tensor {
    return map.copy(this)
  }
  contiguous(): Tensor {
    return map.contiguous(this)
  }
  real(): Tensor {
    return map.realPart(this)
  }
  imag(): Tensor {
    return map.imagPart(this)
  }
  clamp(min?: number, max?: number): Tensor {
    return map.clamp(this, min, max)
  }
  cast(dtype: DType): Tensor {
    return map.cast(this, dtype)
  }
  sum(dims?: number | number[], keepdim = false): Tensor {
    return reduce.sum(this, dims, keepdim)
  }
  mean(dims?: number | number[], keepdim = false): Tensor {
    return reduce.mean(this, dims, keepdim)
  }
  prod(dims?: number | number[], keepdim = false): Tensor {
    return reduce.prod(this, dims, keepdim)
  }
  max(dims?: number | number[], keepdim = false): Tensor {
    return reduce.max(this, dims, keepdim)
  }
  min(dims?: number | number[], keepdim = false): Tensor {
    return reduce.min(this, dims, keepdim)
  }
  any(dims?: number | number[], keepdim = false): Tensor {
    return reduce.any(this, dims, keepdim)
  }
  all(dims?: number | number[], keepdim = false): Tensor {
    return reduce.all(this, dims, keepdim)
  }
  norm(dims?: number | number[], keepdim = false): Tensor {
    return reduce.norm(this, dims, keepdim)
  }
  var(dims?: number | number[], keepdim = false, correction = 1): Tensor {
    return reduce.variance(this, dims, keepdim, correction)
  }
  std(dims?: number | number[], keepdim = false, correction = 1): Tensor {
    return reduce.std(this, dims, keepdim, correction)
  }
  argmax(dim: number, keepdim = false): Tensor {
    return reduce.argmax(this, dim, keepdim)
  }
  argmin(dim: number, keepdim = false): Tensor {
    return reduce.argmin(this, dim, keepdim)
  }
  matmul(other: Tensor): Tensor {
    return reduce.matmul(this, other)
  }
  vdot(other: Tensor, dims?: number | number[], keepdim = false): Tensor {
    return reduce.vdot(this, other, dims, keepdim)
  }
  reshape(shape: Shape): Tensor {
    return views.reshape(this, shape)
  }
  flatten(start = 0, end = -1): Tensor {
    return views.flatten(this, start, end)
  }
  unflatten(dim: number, sizes: Shape): Tensor {
    return views.unflatten(this, dim, sizes)
  }
  permute(dims: readonly number[]): Tensor {
    return views.permute(this, dims)
  }
  moveaxis(source: number | number[], destination: number | number[]): Tensor {
    return views.moveaxis(this, source, destination)
  }
  transpose(dim0 = -2, dim1 = -1): Tensor {
    return views.transpose(this, dim0, dim1)
  }
  adjoint(): Tensor {
    return views.adjoint(this)
  }
  expand(shape: Shape): Tensor {
    return views.expand(this, shape)
  }
  unsqueeze(dim: number): Tensor {
    return views.unsqueeze(this, dim)
  }
  squeeze(dim?: number | number[]): Tensor {
    return views.squeeze(this, dim)
  }
  flip(dims: number | number[]): Tensor {
    return views.flip(this, dims)
  }
  index(...specs: views.Index[]): Tensor {
    return views.index(this, ...specs)
  }
  narrow(dim: number, start: number, length: number): Tensor {
    return views.narrow(this, dim, start, length)
  }
  select(dim: number, i: number): Tensor {
    return views.select(this, dim, i)
  }
  pad(widths: readonly (readonly [number, number])[]): Tensor {
    return views.pad(this, widths)
  }
  roll(shifts: number | number[], dims: number | number[]): Tensor {
    return views.roll(this, shifts, dims)
  }
  tile(repeats: readonly number[]): Tensor {
    return views.tile(this, repeats)
  }
  fftshift(dims: number[]): Tensor {
    return views.fftshift(this, dims)
  }
  ifftshift(dims: number[]): Tensor {
    return views.ifftshift(this, dims)
  }
  cumsum(dim: number): Tensor {
    return reduce.cumsum(this, dim)
  }
  viewAsReal(): Tensor {
    return views.viewAsReal(this)
  }
  viewAsComplex(): Tensor {
    return views.viewAsComplex(this)
  }
  unbind(dim = 0): Tensor[] {
    return views.unbind(this, dim)
  }
  fft(dims: number | number[] = -1, norm: fourier.FFTNorm = 'backward', centered = false): Tensor {
    return fourier.fft(this, dims, norm, centered)
  }
  ifft(dims: number | number[] = -1, norm: fourier.FFTNorm = 'backward', centered = false): Tensor {
    return fourier.ifft(this, dims, norm, centered)
  }
  indexSelect(dim: number, indices: gather.Indices): Tensor {
    return gather.indexSelect(this, dim, indices)
  }
  takeAlongDim(indices: Tensor, dim: number): Tensor {
    return gather.takeAlongDim(this, indices, dim)
  }
  indexAdd(dim: number, indices: gather.Indices, size: number): Tensor {
    return gather.indexAdd(this, dim, indices, size)
  }
}

/**
 * Add the tensors that `value` holds to `held`, together with the tensors that the vjps of their graphs read.
 *
 * Graphs are not followed beyond tensors created before the tensor number `since`.
 */
function collect(value: unknown, held: Set<Tensor>, since = 0): Set<Tensor> {
  const seen = new Set<unknown>()
  const pending: [item: unknown, read: boolean][] = [[value, true]]
  while (pending.length) {
    const [item, read] = pending.pop()!
    if (item instanceof Tensor) {
      if (read) held.add(item)
      if (seen.has(item) || item.serial < since || !item.node) continue
      seen.add(item)
      for (const input of item.node.inputs) pending.push([input, false])
      for (const input of item.node.reads) pending.push([input, true])
    } else if (item !== null && typeof item === 'object' && !seen.has(item) && !ArrayBuffer.isView(item) && !(item instanceof Storage)) {
      seen.add(item)
      const children = item instanceof Map || item instanceof Set ? [...item.values()] : Object.values(item)
      for (const child of children) pending.push([child, true])
    }
  }
  return held
}

/** Dispose the tensors of `scope` that `result` does not hold and hand the others to the enclosing scope. */
function close(scope: Set<Tensor>, result: unknown, since = 0): void {
  const held = collect(result, new Set(), since)
  const parent = scopes.at(-1)
  // last created first: the pool then hands the buffers out in the same order again
  for (const tensor of [...scope].reverse()) {
    if (!held.has(tensor)) tensor.dispose()
    else parent?.add(tensor)
  }
}

/**
 * Run `fn` and dispose every tensor created in it that is not reachable from its result.
 *
 * The result may be a tensor, or arrays and objects holding tensors, e.g. an operator. Tensors whose values the
 * autograd graph of a result needs are kept as well. `fn` has to be synchronous; asynchronous code uses
 * `tidyAsync`.
 */
export function tidy<T>(fn: () => T): T {
  const scope = new Set<Tensor>()
  const since = created
  scopes.push(scope)
  let result: T | undefined
  try {
    result = fn()
    if (result instanceof Promise) throw new Error('tidy needs a synchronous function. Use tidyAsync for asynchronous code.')
    return result
  } finally {
    scopes.pop()
    close(scope, result instanceof Promise ? undefined : result, since)
  }
}

/** Takes ownership for a `tidyAsync`: of the tensors a synchronous function creates, or of those a value holds. */
export type Own = <T>(value: T | (() => T)) => T

/**
 * `tidy` for asynchronous code: dispose every tensor that `fn` owns once it resolves, except those its result holds.
 *
 * Other tensor code may run while `fn` awaits and must not be touched, so `fn` states what it owns:
 * `own(() => ...)` runs a synchronous function and owns the tensors created in it, and `own(await f())` owns the
 * tensors of a value that an awaited function returned.
 */
export async function tidyAsync<T>(fn: (own: Own) => Promise<T>): Promise<T> {
  const scope = new Set<Tensor>()
  const own: Own = (value) => {
    if (typeof value !== 'function') {
      for (const tensor of collect(value, new Set())) if (!tensor.kept) scope.add(tensor)
      return value
    }
    scopes.push(scope)
    try {
      return (value as () => never)()
    } finally {
      scopes.pop()
    }
  }
  asyncScopes.add(scope)
  let result: T | undefined
  try {
    result = await fn(own)
    return result
  } finally {
    asyncScopes.delete(scope)
    close(scope, result)
  }
}

/** The value of the single element that the synchronous `fn` computes. The tensors created in `fn` are disposed. */
export const item = (fn: () => Tensor): Promise<number> => tidyAsync((own) => own(fn).item())

/** Run `fn` and return its result together with the tensors created in it, which stay with the enclosing scopes. */
export function createdIn<T>(fn: () => T): [result: T, tensors: Set<Tensor>] {
  const scope = new Set<Tensor>()
  scopes.push(scope)
  try {
    return [fn(), scope]
  } finally {
    scopes.pop()
    const parent = scopes.at(-1)
    if (parent) for (const tensor of scope) parent.add(tensor)
  }
}

/**
 * Advance the state of an iteration: run `fn` like `tidy` and also dispose the tensors of `state` that the new
 * state no longer holds. An iteration ends with `step(state, (state) => result)`, which leaves only the result.
 *
 * The initial state has to own its tensors. Use `x.detach()` to get a handle of a tensor that came from outside.
 */
export function step<S, T = S>(state: S, fn: (state: S) => T): T {
  const next = tidy(() => fn(state))
  // only what the state holds itself: the tensors that its graph reads belong to others
  const [before, after] = [collect(state, new Set(), Infinity), collect(next, new Set())]
  for (const t of before) if (!after.has(t) && !t.kept) t.dispose()
  return next
}

/**
 * Exclude the tensors reachable from `value` from disposal by `tidy`, `tidyAsync` and `step`, e.g. for caches or
 * to use the status of an optimizer after its callback returned.
 */
export function keep<T>(value: T): T {
  for (const t of collect(value, new Set())) {
    t.kept = true
    for (const scope of [...scopes, ...asyncScopes]) scope.delete(t)
  }
  return value
}

/**
 * Run `fn` like `tidy` and `keep` the tensors created for its result: for what an object creates after its
 * construction and holds on to, which the scope of the code that asked for it first must not free.
 */
export function keepCreated<T>(fn: () => T): T {
  const [result, tensors] = createdIn(() => tidy(fn))
  keep(tensors)
  return result
}

export type NestedArray<T> = T | NestedArray<T>[]
export type TensorLike = Tensor | NestedArray<Scalar> | Float32Array | Int32Array | Uint32Array

function inferShape(data: NestedArray<Scalar>): number[] {
  const shape: number[] = []
  for (let level = data; Array.isArray(level); level = level[0]) shape.push(level.length)
  return shape
}

/**
 * Create a tensor from host data.
 *
 * A `Float32Array` with `dtype: 'complex64'` holds interleaved (re, im) pairs. A tensor is cast and reshaped.
 */
export function tensor(data: TensorLike, options: { shape?: Shape; dtype?: DType } = {}): Tensor {
  let dtype = options.dtype
  let shape = options.shape
  if (data instanceof Tensor) {
    let out = data
    if (dtype) out = map.cast(out, dtype)
    if (shape) out = views.reshape(out, shape)
    return out
  }
  let values: Float32Array | Int32Array
  if (ArrayBuffer.isView(data)) {
    dtype ??= data instanceof Float32Array ? 'float32' : 'int32'
    const wanted = dtype === 'float32' || dtype === 'complex64' ? Float32Array : Int32Array
    values = data instanceof wanted ? data : wanted.from(data)
    shape ??= [values.length / (dtype === 'complex64' ? 2 : 1)]
  } else {
    shape ??= inferShape(data)
    const flat = ([data] as unknown[]).flat(Infinity) as Scalar[]
    dtype ??= flat.some((v) => v instanceof Complex)
      ? 'complex64'
      : flat.length && flat.every((v) => typeof v === 'boolean')
        ? 'bool'
        : 'float32'
    if (dtype === 'complex64') {
      values = new Float32Array(2 * flat.length)
      flat.forEach((v, i) => {
        if (v instanceof Complex) values.set([v.re, v.im], 2 * i)
        else values[2 * i] = Number(v)
      })
    } else if (dtype === 'float32') values = Float32Array.from(flat, Number)
    else values = Int32Array.from(flat, Number)
  }
  if (values.length !== sizeOf(shape) * (dtype === 'complex64' ? 2 : 1)) {
    throw new Error(`Got ${values.length} values for shape [${shape}] of ${dtype}`)
  }
  const out = new Tensor(new Storage(upload(values.length ? values : new Float32Array(4))), shape, dtype)
  if (dtype === 'int32') out.host = values as Int32Array
  return out
}
