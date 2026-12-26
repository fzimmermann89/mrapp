/** Views, indexing, creation and joining of tensors. */
import { kernelHead, perDevice, run } from '../backend/device.ts'
import { promote, toComplex, wgslCast, wgslType } from './dtype.ts'
import type { DType, Scalar } from './dtype.ts'
import { META_INPUTS, broadcastShapes, broadcastStrides, cast, contiguous, copy, stridedMeta, stridedPositions } from './map.ts'
import { MAX_RANK, Tensor, contiguousStrides, keep, record, sizeOf, tensor } from './tensor.ts'
import type { Operand, Shape } from './tensor.ts'

/**
 * Map a possibly negative dimension index to `[0, rank)`. Negative indices count from the end.
 *
 * @param dim - Index of a dimension.
 * @param rank - Number of dimensions.
 * @throws If `dim` is outside of `[-rank, rank)`.
 */
export function normalizeDim(dim: number, rank: number): number {
  const d = dim < 0 ? dim + rank : dim
  if (d < 0 || d >= rank) throw new Error(`Dimension ${dim} is out of range for ${rank} dimensions`)
  return d
}

/**
 * Write `source`, broadcast, into the elements of the view `target`.
 *
 * This is the only operation that changes values in place. It is used to build new tensors and never applied to tensors
 * that were handed out. The values are converted to the dtype of the target. Nothing is recorded for differentiation.
 *
 * @param target - View whose elements are overwritten.
 * @param source - Tensor or scalar that broadcasts to the shape of `target`.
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

/**
 * New contiguous tensor filled with `value`. Unlike the result of `full` it has a stored element of its own for every
 * position.
 *
 * @param shape - Shape of the tensor.
 * @param value - Value of all elements.
 * @param dtype - Element type.
 */
export function filled(shape: Shape, value: Scalar, dtype: DType): Tensor {
  const out = Tensor.empty(shape, dtype)
  assign(out, value)
  return out
}

/** Stored values that the tensors of `full` share. */
const singles = perDevice(() => new Map<string, Tensor>())
/** Largest number of stored values that are kept for `full`. */
const MAX_SINGLES = 256

/**
 * Tensor of `shape` with all elements equal to `value`, as `torch.full`.
 *
 * All elements share one stored value: the tensor is a broadcast view with strides of zero and takes no memory per
 * element.
 *
 * @param shape - Shape of the tensor.
 * @param value - Value of all elements.
 * @param dtype - Element type, by default that of `tensor(value)`: `float32` for a number.
 */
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

/**
 * Tensor of zeros, as a broadcast view of one stored value. See `full`.
 *
 * @param shape - Shape of the tensor.
 * @param dtype - Element type.
 */
export const zeros = (shape: Shape, dtype: DType = 'float32'): Tensor => full(shape, 0, dtype)
/**
 * Tensor of ones, as a broadcast view of one stored value. See `full`.
 *
 * @param shape - Shape of the tensor.
 * @param dtype - Element type.
 */
export const ones = (shape: Shape, dtype: DType = 'float32'): Tensor => full(shape, 1, dtype)
/** Zeros with the shape and dtype of `x`. See `full`. */
export const zerosLike = (x: Tensor): Tensor => zeros(x.shape, x.dtype)
/** Ones with the shape and dtype of `x`. See `full`. */
export const onesLike = (x: Tensor): Tensor => ones(x.shape, x.dtype)

/**
 * Values `start, start + step, ...` below `stop`, as `torch.arange`. `arange(n)` counts from zero to `n - 1`.
 *
 * The values are computed in `float32`, also for integer arguments, for which PyTorch returns integers: pass
 * `dtype: 'int32'` for those. Integers are exact up to `2^24`.
 *
 * @param start - First value, or the end if `stop` is omitted.
 * @param stop - End, which is not included.
 * @param step - Difference between neighbours.
 * @param dtype - Element type of the result.
 * @returns A one-dimensional tensor with `ceil((stop - start) / step)` elements.
 */
export function arange(start: number, stop?: number, step = 1, dtype: DType = 'float32'): Tensor {
  if (stop === undefined) return arange(0, start, step, dtype)
  const n = Math.max(0, Math.ceil((stop - start) / step))
  return tensor(Float32Array.from({ length: n }, (_, i) => start + i * step), { dtype })
}

/**
 * `steps` evenly spaced values from `start` to `stop`, both included, as a one-dimensional `float32` tensor.
 *
 * @param start - First value.
 * @param stop - Last value.
 * @param steps - Number of values. A single value is `start`.
 */
export function linspace(start: number, stop: number, steps: number): Tensor {
  return tensor(Float32Array.from({ length: steps }, (_, i) => (steps === 1 ? start : start + (i * (stop - start)) / (steps - 1))))
}

/**
 * Identity matrix of shape `(n, n)`.
 *
 * @param n - Number of rows and columns.
 * @param dtype - Element type.
 */
export function eye(n: number, dtype: DType = 'float32'): Tensor {
  const data = new Float32Array(n * n)
  for (let i = 0; i < n; i++) data[i * n + i] = 1
  return cast(tensor(data, { shape: [n, n] }), dtype)
}

/**
 * Same elements, in C order, in a new shape, as `torch.reshape`.
 *
 * A view if the tensor is contiguous or if only dimensions of size one are added or removed, a copy otherwise.
 * Differentiable.
 *
 * @param x - Tensor to reshape.
 * @param shape - New shape. One entry may be -1 and is inferred from the number of elements.
 * @throws If the number of elements does not fit `shape`.
 */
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

/**
 * Join the dimensions `start` to `end`, both included, into one, as `torch.flatten`. By default all dimensions. A
 * scalar becomes a tensor of shape `(1)`.
 *
 * @param x - Tensor to flatten.
 * @param start - First dimension to join.
 * @param end - Last dimension to join.
 */
export const flatten = (x: Tensor, start = 0, end = -1): Tensor => {
  if (x.rank === 0) return reshape(x, [1])
  const a = normalizeDim(start, x.rank)
  const b = normalizeDim(end, x.rank)
  return reshape(x, [...x.shape.slice(0, a), -1, ...x.shape.slice(b + 1)])
}

/**
 * Split dimension `dim` into dimensions of `sizes`, as `torch.unflatten`.
 *
 * @param x - Tensor to reshape.
 * @param dim - Dimension to split.
 * @param sizes - Sizes that replace it. One entry may be -1.
 */
export const unflatten = (x: Tensor, dim: number, sizes: Shape): Tensor => {
  const d = normalizeDim(dim, x.rank)
  return reshape(x, [...x.shape.slice(0, d), ...sizes, ...x.shape.slice(d + 1)])
}

/**
 * Reorder the dimensions, as a view: dimension `k` of the result is dimension `dims[k]` of `x`.
 *
 * @param x - Tensor to permute.
 * @param dims - A permutation of all dimensions of `x`.
 * @throws If `dims` is not a permutation.
 */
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

/**
 * Move dimensions of `x` to new positions, as a view. The other dimensions keep their order. As `torch.moveaxis`.
 *
 * @param x - Tensor to permute.
 * @param source - Dimensions to move.
 * @param destination - Position of each of them in the result.
 */
export function moveaxis(x: Tensor, source: number | number[], destination: number | number[]): Tensor {
  const from = [source].flat().map((d) => normalizeDim(d, x.rank))
  const to = [destination].flat().map((d) => normalizeDim(d, x.rank))
  const rest = x.shape.map((_, d) => d).filter((d) => !from.includes(d))
  const order = new Array<number>(x.rank)
  to.forEach((d, k) => (order[d] = from[k]))
  for (let d = 0; d < x.rank; d++) if (order[d] === undefined) order[d] = rest.shift()!
  return permute(x, order)
}

/**
 * Swap the dimensions `dim0` and `dim1`, as a view. By default the last two, i.e. the matrix transpose without
 * conjugation.
 */
export const transpose = (x: Tensor, dim0 = -2, dim1 = -1): Tensor => {
  const order = x.shape.map((_, d) => d)
  const a = normalizeDim(dim0, x.rank)
  const b = normalizeDim(dim1, x.rank)
  order[a] = b
  order[b] = a
  return permute(x, order)
}

/** Conjugate transpose of the last two dimensions, as `torch.adjoint`. A view for real tensors. */
export const adjoint = (x: Tensor): Tensor => transpose(x.conj())

/**
 * Broadcast to `shape` without copying, as `torch.expand`: dimensions of size one are repeated and new leading
 * dimensions are added, with strides of zero.
 *
 * @param x - Tensor to broadcast.
 * @param shape - Target shape. Every size has to be given; -1 is not supported.
 * @returns A view, or `x` itself if it has the shape already.
 * @throws If `x` does not broadcast to `shape`.
 */
export function expand(x: Tensor, shape: Shape): Tensor {
  const target = broadcastShapes(x.shape, shape)
  if (target.length !== shape.length || target.some((n, d) => n !== shape[d])) {
    throw new Error(`Cannot expand [${x.shape}] to [${shape}]`)
  }
  if (x.rank === shape.length && x.shape.every((n, d) => n === shape[d])) return x
  return record(x.view(shape, broadcastStrides(x, shape), x.offset), [x], (g) => [g], [])
}

/**
 * Broadcast all tensors to their common shape without copying, as `torch.broadcast_tensors`.
 *
 * @throws If the shapes do not broadcast.
 */
export function broadcastTensors(...tensors: Tensor[]): Tensor[] {
  const shape = broadcastShapes(...tensors.map((x) => x.shape))
  return tensors.map((x) => expand(x, shape))
}

/** Insert a dimension of size one at position `dim` of the result, as a view. `-1` appends it. */
export function unsqueeze(x: Tensor, dim: number): Tensor {
  const d = normalizeDim(dim, x.rank + 1)
  const out = x.view(x.shape.toSpliced(d, 0, 1), x.strides.toSpliced(d, 0, 0), x.offset)
  return record(out, [x], (g) => [reshape(g, x.shape)], [])
}

/**
 * Remove dimensions of size one, as a view.
 *
 * @param x - Tensor to squeeze.
 * @param dim - Dimensions to remove if they have size one; others are left. By default all dimensions.
 */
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

/** Reverse the order of elements along `dims`. Unlike `torch.flip` this is a view, with negative strides. */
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

/**
 * `[start, stop, step]` with Python semantics: the elements `start, start + step, ...` before `stop`. Missing or `null`
 * entries take their defaults, negative positions count from the end, positions beyond the ends are clipped and the
 * step may be negative.
 */
export type Slice = readonly [start?: number | null, stop?: number | null, step?: number | null]
/**
 * Index of one dimension: an element (which removes the dimension), a slice, everything (`null`), a new dimension of
 * size one (`'new'`), or an ellipsis (`'...'`) for all dimensions that are not indexed.
 */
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
 * `index(x, '...', 0, [1, 5])` is `x[..., 0, 1:5]` in Python. Dimensions without a spec are taken whole.
 * Differentiable; the adjoint is `embed`.
 *
 * @param x - Tensor to index.
 * @param specs - One index per dimension, in order. See `Index`.
 * @throws If there are more indices than dimensions, more than one ellipsis, an element out of range or a step of zero.
 */
export function index(x: Tensor, ...specs: Index[]): Tensor {
  const { shape, strides, offset } = resolve(specs, x)
  return record(x.view(shape, strides, offset), [x], (g) => [embed(g, x.shape, ...specs)], [])
}

/**
 * Zeros of `shape` with `value` written to the elements selected by `specs`. Adjoint of `index`.
 *
 * @param value - Values, which broadcast to the shape of the selection.
 * @param shape - Shape of the result.
 * @param specs - Selection, as for `index`.
 * @returns A new tensor with the dtype of `value`.
 */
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

/** The range `[start, start + length)` along `dim`, as a view. As `torch.narrow`. */
export function narrow(x: Tensor, dim: number, start: number, length: number): Tensor {
  const d = normalizeDim(dim, x.rank)
  return index(x, ...new Array<Index>(d).fill(null), [start, start + length])
}

/** Element `i` along `dim`, as a view without that dimension. As `torch.select`. Negative `i` count from the end. */
export function select(x: Tensor, dim: number, i: number): Tensor {
  return index(x, ...new Array<Index>(normalizeDim(dim, x.rank)).fill(null), i)
}

/** The slices along `dim` as a list of views without that dimension, as `torch.unbind`. */
export const unbind = (x: Tensor, dim = 0): Tensor[] =>
  Array.from({ length: x.shape[normalizeDim(dim, x.rank)] }, (_, i) => select(x, dim, i))

/**
 * Join tensors along the existing dimension `dim`, as `torch.cat`.
 *
 * @param tensors - Tensors with the same shape in all dimensions but `dim`. Their dtypes are promoted.
 * @param dim - Dimension to join along.
 * @returns A new tensor, or the tensor itself if there is only one.
 */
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

/** Join tensors of the same shape along a new dimension at position `dim`, as `torch.stack`. */
export const stack = (tensors: Tensor[], dim = 0): Tensor =>
  cat(
    tensors.map((x) => unsqueeze(x, dim)),
    dim,
  )

/**
 * Pad the last dimensions with zeros, or crop them for negative widths.
 *
 * `widths` holds `[before, after]` for the last `widths.length` dimensions in order of the dimensions;
 * `torch.nn.functional.pad` lists them from the last dimension backwards. `padNd` pads other dimensions and with other
 * values.
 *
 * @param x - Tensor to pad.
 * @param widths - Elements to add before and after each of the last dimensions.
 * @returns A view if nothing is added, a new tensor otherwise.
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

/**
 * Shift elements cyclically by `shifts` along `dims`, as `torch.roll`: element `i` moves to `(i + shift) mod n`.
 *
 * @param x - Tensor to shift.
 * @param shifts - One shift per entry of `dims`.
 * @param dims - Dimensions to shift along.
 */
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

/**
 * Move the zero frequency from the first element to the centre `n // 2` of the dimensions `dims`, as
 * `torch.fft.fftshift`. Unlike there, `dims` has to be given.
 */
export const fftshift = (x: Tensor, dims: number[]): Tensor =>
  roll(
    x,
    dims.map((d) => x.shape[normalizeDim(d, x.rank)] >> 1),
    dims,
  )

/** Inverse of `fftshift`: move the centre `n // 2` of the dimensions `dims` to the first element. */
export const ifftshift = (x: Tensor, dims: number[]): Tensor =>
  roll(
    x,
    dims.map((d) => -(x.shape[normalizeDim(d, x.rank)] >> 1)),
    dims,
  )

/**
 * Repeat the whole tensor `repeats[d]` times along dimension `d`.
 *
 * If `repeats` has more entries than `x` has dimensions, dimensions of size one are prepended to `x`. If it has fewer,
 * the missing trailing entries are one: `repeats` is aligned with the first dimensions, where `torch.tile` aligns it
 * with the last.
 *
 * @param x - Tensor to repeat.
 * @param repeats - Number of repetitions per dimension.
 */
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

/**
 * View a complex tensor as a `float32` tensor with a last dimension of size two holding real and imaginary part, as
 * `torch.view_as_real`.
 *
 * @throws If `x` is not complex.
 */
export function viewAsReal(x: Tensor): Tensor {
  if (x.dtype !== 'complex64') throw new Error('viewAsReal needs a complex tensor')
  const out = x.view([...x.shape, 2], [...x.strides.map((s) => 2 * s), 1], 2 * x.offset, 'float32')
  return record(out, [x], (g) => [viewAsComplex(g)], [])
}

/**
 * View a `float32` tensor with a last dimension of size two, holding real and imaginary part, as a complex tensor
 * without that dimension. As `torch.view_as_complex`, but a tensor whose pairs are not stored side by side is copied
 * first.
 *
 * @throws If `x` is not `float32` or its last dimension is not of size two.
 */
export function viewAsComplex(x: Tensor): Tensor {
  if (x.dtype !== 'float32' || x.shape.at(-1) !== 2) throw new Error('viewAsComplex needs a float32 tensor with last dimension 2')
  let dense = x
  if (x.strides.at(-1) !== 1 || x.offset % 2 || x.strides.slice(0, -1).some((s) => s % 2)) dense = copy(x)
  const out = dense.view(x.shape.slice(0, -1), dense.strides.slice(0, -1).map((s) => s / 2), dense.offset / 2, 'complex64')
  return record(out, [x], (g) => [viewAsReal(g)], [])
}

/**
 * Coordinate grids of 1D tensors with matrix indexing, as `torch.meshgrid(..., indexing='ij')`: output `k` has the
 * shape `(n_0, ..., n_last)` and varies along dimension `k` only. The grids are broadcast views.
 */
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
