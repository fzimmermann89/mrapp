/** Views, indexing, creation and joining of tensors. */
import { kernelHead, perDevice, run } from '../backend/device.ts'
import { promote, toComplex, wgslCast, wgslType } from './dtype.ts'
import type { DType, Scalar } from './dtype.ts'
import { META_INPUTS, broadcastShapes, broadcastStrides, cast, contiguous, copy, stridedMeta, stridedPositions } from './map.ts'
import { MAX_RANK, Tensor, contiguousStrides, keep, record, sizeOf, tensor } from './tensor.ts'
import type { Operand, Shape } from './tensor.ts'

/** Map a possibly negative dimension index to `[0, rank)`. */
export function normalizeDim(dim: number, rank: number): number {
  const d = dim < 0 ? dim + rank : dim
  if (d < 0 || d >= rank) throw new Error(`Dimension ${dim} is out of range for ${rank} dimensions`)
  return d
}

/**
 * Write `source`, broadcast, into the elements of the view `target`.
 *
 * This is the only operation that changes values in place. It is used to build new tensors and never applied to
 * tensors that were handed out.
 */
export function assign(target: Tensor, source: Operand): void {
  let src = source
  if (src instanceof Tensor && src.storage === target.storage) src = copy(src)
  const from = src instanceof Tensor ? src.dtype : 'complex64'
  const wgsl = (): string => {
    const slot = META_INPUTS
    let value = wgslCast(`vec2<f32>(bitcast<f32>(M[${slot}]), bitcast<f32>(M[${slot + 1}]))`, 'complex64', target.dtype)
    if (target.dtype === 'int32') value = `M[${slot + 2}]`
    if (src instanceof Tensor) value = wgslCast('A[p0]', from, target.dtype)
    return `${kernelHead(`${src instanceof Tensor ? `@group(0) @binding(1) var<storage, read> A: array<${wgslType(from)}>;` : ''}
@group(0) @binding(${src instanceof Tensor ? 2 : 1}) var<storage, read_write> O: array<${wgslType(target.dtype)}>;`)}
  ${stridedPositions(2, META_INPUTS)}
  O[p1] = ${value};
}`
  }
  const bindings = [{ buffer: target.storage.buffer, write: true }]
  if (src instanceof Tensor) bindings.unshift({ buffer: src.storage.buffer, write: false })
  run(
    `assign:${src instanceof Tensor ? from : 'scalar'}:${target.dtype}`,
    wgsl,
    stridedMeta(target.shape, [src instanceof Tensor ? src : toComplex(src), target]),
    bindings,
    target.size,
  )
}

/** New contiguous tensor filled with `value`. */
export function filled(shape: Shape, value: Scalar, dtype: DType): Tensor {
  const out = Tensor.empty(shape, dtype)
  assign(out, value)
  return out
}

/** Stored values that the tensors of `full` share. */
const singles = perDevice(() => new Map<string, Tensor>())
const MAX_SINGLES = 256

/** Tensor of `value` in the given shape. All elements share one stored value. */
export function full(shape: Shape, value: Scalar, dtype?: DType): Tensor {
  const { re, im } = toComplex(value)
  const key = `${dtype ?? typeof value}:${re}:${im}`
  const stored = singles()
  let single = stored.get(key)
  if (!single) {
    single = tensor(value, { shape: [], dtype })
    if (stored.size < MAX_SINGLES) stored.set(key, keep(single))
  }
  const out = single.view(shape, shape.map(() => 0), 0)
  if (stored.get(key) !== single) single.dispose()
  return out
}

export const zeros = (shape: Shape, dtype: DType = 'float32'): Tensor => full(shape, 0, dtype)
export const ones = (shape: Shape, dtype: DType = 'float32'): Tensor => full(shape, 1, dtype)
export const zerosLike = (x: Tensor): Tensor => zeros(x.shape, x.dtype)
export const onesLike = (x: Tensor): Tensor => ones(x.shape, x.dtype)

/** Values `start, start + step, ...` below `stop`. */
export function arange(start: number, stop?: number, step = 1, dtype: DType = 'float32'): Tensor {
  if (stop === undefined) return arange(0, start, step, dtype)
  const n = Math.max(0, Math.ceil((stop - start) / step))
  return tensor(Float32Array.from({ length: n }, (_, i) => start + i * step), { dtype })
}

/** `steps` evenly spaced values from `start` to `stop`, both included. */
export function linspace(start: number, stop: number, steps: number): Tensor {
  return tensor(Float32Array.from({ length: steps }, (_, i) => (steps === 1 ? start : start + (i * (stop - start)) / (steps - 1))))
}

export function eye(n: number, dtype: DType = 'float32'): Tensor {
  const data = new Float32Array(n * n)
  for (let i = 0; i < n; i++) data[i * n + i] = 1
  return cast(tensor(data, { shape: [n, n] }), dtype)
}

/** Reshape. One entry may be -1. A view if the tensor is contiguous. */
export function reshape(x: Tensor, shape: Shape): Tensor {
  const known = shape.reduce((a, b) => (b === -1 ? a : a * b), 1)
  const target = shape.map((n) => (n === -1 ? x.size / known : n))
  if (sizeOf(target) !== x.size || target.some((n) => !Number.isInteger(n) || n < 0)) {
    throw new Error(`Cannot reshape [${x.shape}] to [${shape}]`)
  }
  // adding and removing dimensions of size one needs no copy, whatever the strides are
  const notOne = (n: number): boolean => n !== 1
  const kept = x.strides.filter((_, d) => notOne(x.shape[d]))
  let dense = x
  let strides = target.map((n) => (notOne(n) ? kept.shift()! : 0))
  if (`${target.filter(notOne)}` !== `${x.shape.filter(notOne)}`) {
    dense = contiguous(x)
    strides = contiguousStrides(target)
  }
  const out = dense.view(target, strides, dense.offset)
  // the host copy is in the order of the memory, which a copy changes
  if (dense === x) out.host = x.host
  return record(out, [x], (g) => [reshape(g, x.shape)], [])
}

export const flatten = (x: Tensor, start = 0, end = -1): Tensor => {
  if (x.rank === 0) return reshape(x, [1])
  const a = normalizeDim(start, x.rank)
  const b = normalizeDim(end, x.rank)
  return reshape(x, [...x.shape.slice(0, a), -1, ...x.shape.slice(b + 1)])
}

/** Split dimension `dim` into `sizes`. */
export const unflatten = (x: Tensor, dim: number, sizes: Shape): Tensor => {
  const d = normalizeDim(dim, x.rank)
  return reshape(x, [...x.shape.slice(0, d), ...sizes, ...x.shape.slice(d + 1)])
}

/** Reorder dimensions. */
export function permute(x: Tensor, dims: readonly number[]): Tensor {
  const order = dims.map((d) => normalizeDim(d, x.rank))
  if (new Set(order).size !== x.rank) throw new Error(`[${dims}] is not a permutation of ${x.rank} dimensions`)
  const out = x.view(
    order.map((d) => x.shape[d]),
    order.map((d) => x.strides[d]),
    x.offset,
  )
  const inverse = order.map((_, d) => order.indexOf(d))
  return record(out, [x], (g) => [permute(g, inverse)], [])
}

export function moveaxis(x: Tensor, source: number | number[], destination: number | number[]): Tensor {
  const from = [source].flat().map((d) => normalizeDim(d, x.rank))
  const to = [destination].flat().map((d) => normalizeDim(d, x.rank))
  const rest = x.shape.map((_, d) => d).filter((d) => !from.includes(d))
  const order = new Array<number>(x.rank)
  to.forEach((d, k) => (order[d] = from[k]))
  for (let d = 0; d < x.rank; d++) if (order[d] === undefined) order[d] = rest.shift()!
  return permute(x, order)
}

export const transpose = (x: Tensor, dim0 = -2, dim1 = -1): Tensor => {
  const order = x.shape.map((_, d) => d)
  const a = normalizeDim(dim0, x.rank)
  const b = normalizeDim(dim1, x.rank)
  order[a] = b
  order[b] = a
  return permute(x, order)
}

/** Conjugate transpose of the last two dimensions. */
export const adjoint = (x: Tensor): Tensor => transpose(x.conj())

/** Broadcast to `shape` without copying. */
export function expand(x: Tensor, shape: Shape): Tensor {
  const target = broadcastShapes(x.shape, shape)
  if (target.length !== shape.length || target.some((n, d) => n !== shape[d])) {
    throw new Error(`Cannot expand [${x.shape}] to [${shape}]`)
  }
  if (x.rank === shape.length && x.shape.every((n, d) => n === shape[d])) return x
  return record(x.view(shape, broadcastStrides(x, shape), x.offset), [x], (g) => [g], [])
}

export function broadcastTensors(...tensors: Tensor[]): Tensor[] {
  const shape = broadcastShapes(...tensors.map((x) => x.shape))
  return tensors.map((x) => expand(x, shape))
}

/** Insert a dimension of size one. */
export function unsqueeze(x: Tensor, dim: number): Tensor {
  const d = normalizeDim(dim, x.rank + 1)
  const out = x.view(x.shape.toSpliced(d, 0, 1), x.strides.toSpliced(d, 0, 0), x.offset)
  return record(out, [x], (g) => [reshape(g, x.shape)], [])
}

/** Remove dimensions of size one, all of them by default. */
export function squeeze(x: Tensor, dim?: number | number[]): Tensor {
  const dims = dim === undefined ? x.shape.map((_, d) => d) : [dim].flat().map((d) => normalizeDim(d, x.rank))
  const keep = x.shape.map((n, d) => !(dims.includes(d) && n === 1))
  const out = x.view(
    x.shape.filter((_, d) => keep[d]),
    x.strides.filter((_, d) => keep[d]),
    x.offset,
  )
  return record(out, [x], (g) => [reshape(g, x.shape)], [])
}

/** Reverse the order of elements along `dims`. */
export function flip(x: Tensor, dims: number | number[]): Tensor {
  const flipped = [dims].flat().map((d) => normalizeDim(d, x.rank))
  let offset = x.offset
  const strides = x.strides.map((s, d) => {
    if (!flipped.includes(d)) return s
    offset += (x.shape[d] - 1) * s
    return -s
  })
  return record(x.view(x.shape, strides, offset), [x], (g) => [flip(g, flipped)], [])
}

/** `[start, stop, step]` with Python semantics. Missing or `null` entries take their defaults. */
export type Slice = readonly [start?: number | null, stop?: number | null, step?: number | null]
/** Index of one dimension: an element, a slice, everything (`null`), a new dimension, or an ellipsis. */
export type Index = number | Slice | null | 'new' | '...'

/** A view of `x`, and for each dimension of `x` the first element, the step, the count and the dimension of the view or -1. */
function resolve(specs: readonly Index[], x: Tensor): { shape: number[]; strides: number[]; offset: number; ranges: number[][] } {
  const consumed = specs.filter((s) => s !== 'new' && s !== '...').length
  if (consumed > x.rank) throw new Error(`Too many indices for shape [${x.shape}]`)
  const dots = specs.indexOf('...')
  const full: Index[] = new Array(x.rank - consumed).fill(null)
  const all = dots < 0 ? [...specs, ...full] : [...specs.slice(0, dots), ...full, ...specs.slice(dots + 1)]
  const shape: number[] = []
  const strides: number[] = []
  const ranges: number[][] = []
  let offset = x.offset
  let d = 0
  for (const spec of all) {
    if (spec === '...') throw new Error('Only one ellipsis is allowed')
    if (spec === 'new') {
      shape.push(1)
      strides.push(0)
      continue
    }
    const n = x.shape[d]
    const stride = x.strides[d++]
    if (typeof spec === 'number') {
      const i = spec < 0 ? spec + n : spec
      if (i < 0 || i >= n) throw new Error(`Index ${spec} is out of range for size ${n}`)
      offset += i * stride
      ranges.push([i, 1, 1, -1])
      continue
    }
    const step = spec?.[2] ?? 1
    if (step === 0) throw new Error('Slice step cannot be zero')
    const bound = (v: number | null | undefined, fallback: number): number => {
      if (v === null || v === undefined) return fallback
      const i = v < 0 ? v + n : v
      return step > 0 ? Math.min(Math.max(i, 0), n) : Math.min(Math.max(i, -1), n - 1)
    }
    const start = bound(spec?.[0], step > 0 ? 0 : n - 1)
    const stop = bound(spec?.[1], step > 0 ? n : -1)
    ranges.push([start, step, Math.max(0, Math.ceil((stop - start) / step)), shape.length])
    shape.push(ranges.at(-1)![2])
    strides.push(stride * step)
    offset += start * stride
  }
  return { shape, strides, offset, ranges }
}

/**
 * Basic indexing, as a view.
 *
 * `index(x, '...', 0, [1, 5])` is `x[..., 0, 1:5]` in Python.
 */
export function index(x: Tensor, ...specs: Index[]): Tensor {
  const { shape, strides, offset } = resolve(specs, x)
  return record(x.view(shape, strides, offset), [x], (g) => [embed(g, x.shape, ...specs)], [])
}

/** Zeros of `shape` with `value` written to the elements selected by `specs`. Adjoint of `index`. */
export function embed(value: Tensor, shape: Shape, ...specs: Index[]): Tensor {
  const out = Tensor.empty(shape, value.dtype)
  const selected = resolve(specs, out)
  const strides = broadcastStrides(value, selected.shape)
  const meta = stridedMeta(shape, [], 1 + 4 * MAX_RANK)
  meta[META_INPUTS] = value.offset
  selected.ranges.forEach(([start, step, count, d], k) => meta.set([start, step, count, strides[d] ?? 0], META_INPUTS + 1 + 4 * k))
  const wgsl = (): string => `${kernelHead(`@group(0) @binding(1) var<storage, read> A: array<${wgslType(value.dtype)}>;
@group(0) @binding(2) var<storage, read_write> O: array<${wgslType(value.dtype)}>;`)}
  var rem = i;
  var p = M[${META_INPUTS}];
  var inside = true;
  for (var d = M[2] - 1; d >= 0; d--) {
    let range = ${META_INPUTS + 1} + 4 * d;
    let c = rem % M[4 + d] - M[range];
    rem = rem / M[4 + d];
    let k = c / M[range + 1];
    inside = inside && k * M[range + 1] == c && k >= 0 && k < M[range + 2];
    p += k * M[range + 3];
  }
  if (inside) { O[i] = A[p]; } else { O[i] = ${wgslType(value.dtype)}(); }
}`
  run(`embed:${value.dtype}`, wgsl, meta, [{ buffer: value.storage.buffer }, { buffer: out.storage.buffer, write: true }], out.size)
  return record(out, [value], (g) => [index(g, ...specs)], [])
}

/** Select the range `[start, start + length)` along `dim`. */
export function narrow(x: Tensor, dim: number, start: number, length: number): Tensor {
  const d = normalizeDim(dim, x.rank)
  return index(x, ...new Array<Index>(d).fill(null), [start, start + length])
}

/** Select element `i` along `dim`, removing the dimension. */
export function select(x: Tensor, dim: number, i: number): Tensor {
  return index(x, ...new Array<Index>(normalizeDim(dim, x.rank)).fill(null), i)
}

/** The slices along `dim`. */
export const unbind = (x: Tensor, dim = 0): Tensor[] =>
  Array.from({ length: x.shape[normalizeDim(dim, x.rank)] }, (_, i) => select(x, dim, i))

/** Join tensors along the existing dimension `dim`. */
export function cat(tensors: Tensor[], dim = 0): Tensor {
  if (tensors.length === 1) return tensors[0]
  const d = normalizeDim(dim, tensors[0].rank)
  const sizes = tensors.map((x) => x.shape[d])
  let end = 0
  const starts = sizes.map((size) => (end += size) - size)
  const out = Tensor.empty(tensors[0].shape.with(d, end), promote(...tensors.map((x) => x.dtype)))
  tensors.forEach((x, k) => {
    const part = narrow(out, d, starts[k], sizes[k])
    assign(part, x)
    part.dispose()
  })
  return record(
    out,
    tensors,
    (g) => tensors.map((_, k) => () => narrow(g, d, starts[k], sizes[k])),
    [],
  )
}

/** Join tensors along a new dimension `dim`. */
export const stack = (tensors: Tensor[], dim = 0): Tensor =>
  cat(
    tensors.map((x) => unsqueeze(x, dim)),
    dim,
  )

/**
 * Pad the last dimensions with zeros, or crop them for negative widths.
 *
 * `widths` holds `[before, after]` for the last `widths.length` dimensions in order.
 */
export function pad(x: Tensor, widths: readonly (readonly [number, number])[]): Tensor {
  const lead = new Array<Index>(x.rank - widths.length).fill(null)
  const cropped = index(x, ...lead, ...widths.map(([before, after]): Slice => [Math.max(0, -before), after < 0 ? after : null]))
  if (widths.every(([before, after]) => before <= 0 && after <= 0)) return cropped
  const shape = cropped.shape.map((n, d) => {
    const w = widths[d - lead.length]
    return w ? n + Math.max(0, w[0]) + Math.max(0, w[1]) : n
  })
  const inner = widths.map(([before], k): Slice => [Math.max(0, before), Math.max(0, before) + cropped.shape[lead.length + k]])
  return embed(cropped, shape, ...lead, ...inner)
}

/** Shift elements cyclically by `shifts` along `dims`. */
export function roll(x: Tensor, shifts: number | number[], dims: number | number[]): Tensor {
  const allDims = [dims].flat()
  return [shifts].flat().reduce((y, shift, k) => {
    const d = normalizeDim(allDims[k], x.rank)
    const n = y.shape[d]
    const s = ((shift % n) + n) % n
    if (s === 0) return y
    return cat([narrow(y, d, n - s, s), narrow(y, d, 0, n - s)], d)
  }, x)
}

export const fftshift = (x: Tensor, dims: number[]): Tensor =>
  roll(
    x,
    dims.map((d) => x.shape[normalizeDim(d, x.rank)] >> 1),
    dims,
  )

export const ifftshift = (x: Tensor, dims: number[]): Tensor =>
  roll(
    x,
    dims.map((d) => -(x.shape[normalizeDim(d, x.rank)] >> 1)),
    dims,
  )

/** Repeat the whole tensor `repeats[d]` times along each dimension. */
export function tile(x: Tensor, repeats: readonly number[]): Tensor {
  const lead = repeats.length - x.rank
  const shape = [...new Array<number>(Math.max(0, lead)).fill(1), ...x.shape]
  const interleaved = shape.flatMap((n) => [1, n])
  const expanded = expand(
    reshape(x, interleaved),
    shape.flatMap((n, d) => [repeats[d] ?? 1, n]),
  )
  return reshape(
    expanded,
    shape.map((n, d) => n * (repeats[d] ?? 1)),
  )
}

/** View a complex tensor as a real tensor with a last dimension of size two holding real and imaginary part. */
export function viewAsReal(x: Tensor): Tensor {
  if (x.dtype !== 'complex64') throw new Error('viewAsReal needs a complex tensor')
  const out = x.view([...x.shape, 2], [...x.strides.map((s) => 2 * s), 1], 2 * x.offset, 'float32')
  return record(out, [x], (g) => [viewAsComplex(g)], [])
}

/** View a real tensor with a last dimension of size two as a complex tensor. */
export function viewAsComplex(x: Tensor): Tensor {
  if (x.dtype !== 'float32' || x.shape.at(-1) !== 2) throw new Error('viewAsComplex needs a float32 tensor with last dimension 2')
  let dense = x
  if (x.strides.at(-1) !== 1 || x.offset % 2 || x.strides.slice(0, -1).some((s) => s % 2)) dense = copy(x)
  const out = dense.view(x.shape.slice(0, -1), dense.strides.slice(0, -1).map((s) => s / 2), dense.offset / 2, 'complex64')
  return record(out, [x], (g) => [viewAsReal(g)], [])
}

/** Coordinate grids of 1D tensors with matrix indexing: output `k` varies along dimension `k`. */
export function meshgrid(...tensors: Tensor[]): Tensor[] {
  const shape = tensors.map((x) => x.size)
  return tensors.map((x, k) =>
    expand(
      reshape(
        x,
        shape.map((n, d) => (d === k ? n : 1)),
      ),
      shape,
    ),
  )
}
