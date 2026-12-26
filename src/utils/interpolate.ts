/** Interpolation of data tensors. */
import { defineKernels, kernelHead, perDevice, run } from '../backend/device.ts'
import { MAX_RANK, META_INPUTS, SparseMatrix, Tensor, isComplex, keep, stridedMeta, stridedPositions, tensor, where } from '../tensor/index.ts'
import { normalizeIndices } from './reshape.ts'

const EXTRA = META_INPUTS + MAX_RANK + 1
const kernel = defineKernels(
  'searchsorted',
  [[]],
  () => `
${kernelHead(`@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> S: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<i32>;`)}
  ${stridedPositions(1, META_INPUTS)}
  var low = 0;
  var high = M[${EXTRA + 1}];
  while (low < high) {
    let middle = (low + high) / 2;
    if (S[M[${EXTRA}] + middle] < X[p0]) { low = middle + 1; } else { high = middle; }
  }
  O[i] = low;
}`,
)

/** For each element of `x`, the number of entries of the increasing 1D tensor `sorted` that are smaller. */
function searchsorted(sorted: Tensor, x: Tensor): Tensor {
  const knots = sorted.cast('float32').contiguous()
  const out = Tensor.empty(x.shape, 'int32')
  const meta = stridedMeta(x.shape, [x], 2)
  meta.set([knots.offset, knots.size], EXTRA)
  run(...kernel(), meta, [{ buffer: x.storage.buffer }, { buffer: knots.storage.buffer }, { buffer: out.storage.buffer, write: true }], out.size, 8)
  return out
}

type Samples = Tensor | Float32Array | readonly number[]

/**
 * One-dimensional linear interpolation for increasing sample points, as `numpy.interp`.
 *
 * Evaluates the function with the values `fp` at the points `xp` (both 1D and of the same length) at the
 * coordinates `x`. Outside of the points the result is `fp[0]` and `fp[-1]`, or `left` and `right` if given.
 * Points given as host arrays are sorted if needed; points given as a tensor have to be strictly increasing.
 * Returns the shape of `x`.
 */
export function interp(x: Tensor, xp: Samples, fp: Samples, options: { left?: number; right?: number } = {}): Tensor {
  if (!(xp instanceof Tensor) || !(fp instanceof Tensor)) {
    if (xp instanceof Tensor || fp instanceof Tensor) throw new Error('xp and fp must both be tensors or both be host arrays.')
    if (xp.length !== fp.length) throw new Error(`xp and fp must have the same length, got ${xp.length} and ${fp.length}.`)
    const sorter = Array.from(xp, (_, k) => k).sort((a, b) => xp[a] - xp[b])
    if (sorter.some((k, j) => j > 0 && !(xp[sorter[j - 1]] < xp[k]))) throw new Error('xp must not contain repeated entries.')
    return interp(x, tensor(Float32Array.from(sorter, (k) => xp[k])), tensor(Float32Array.from(sorter, (k) => fp[k])), options)
  }
  if (xp.rank !== 1) throw new Error(`xp must be one-dimensional, got shape [${xp.shape}].`)
  if (fp.rank !== 1) throw new Error(`fp must be one-dimensional for interp, got shape [${fp.shape}].`)
  if (xp.size !== fp.size) throw new Error(`xp and fp must have the same length, got ${xp.size} and ${fp.size}.`)
  // a single sample is extended as a constant
  if (xp.size === 1) return fp.expand(x.shape)
  const [first, last] = [xp.index(0), xp.index(-1)]
  const clamped = x.cast('float32').maximum(first).minimum(last)
  const upper = searchsorted(xp, clamped).clamp(1, xp.size - 1).cast('int32').flatten()
  const lower = upper.sub(1).cast('int32')
  const at = (values: Tensor, indices: Tensor): Tensor => values.takeAlongDim(indices, 0).reshape(x.shape)
  const [x0, x1, y0, y1] = [at(xp, lower), at(xp, upper), at(fp, lower), at(fp, upper)]
  let y = y0.add(clamped.sub(x0).div(x1.sub(x0)).mul(y1.sub(y0)))
  if (options.left !== undefined) y = where(x.lt(first), options.left, y)
  if (options.right !== undefined) y = where(x.gt(last), options.right, y)
  return y
}

export type InterpolateMode = 'nearest' | 'linear' | 'area' | 'cubic'

const matrices = perDevice(() => new Map<string, SparseMatrix>())

/** Matrix that resizes a dimension from `n` to `size` elements, with the conventions of `torch.nn.functional.interpolate`. */
export function resizeMatrix(mode: InterpolateMode, n: number, size: number, alignCorners: boolean): SparseMatrix {
  const key = `${mode}:${n}:${size}:${alignCorners}`
  let matrix = matrices().get(key)
  if (matrix) return matrix
  const [rows, columns, values]: number[][] = [[], [], []]
  const entry = (row: number, column: number, value: number): void => void (rows.push(row), columns.push(Math.min(Math.max(column, 0), n - 1)), values.push(value))
  const f = Math.fround
  let scale = f(n / size)
  if (alignCorners) scale = size > 1 ? f((n - 1) / (size - 1)) : 0
  const source = (i: number): number => (alignCorners ? f(scale * i) : f(f(scale * f(i + 0.5)) - 0.5))
  for (let i = 0; i < size; i++) {
    if (mode === 'nearest') entry(i, Math.floor(f(i * scale)), 1)
    if (mode === 'linear') {
      const position = Math.max(source(i), 0)
      const t = f(position - Math.floor(position))
      entry(i, Math.floor(position), 1 - t)
      entry(i, Math.floor(position) + 1, t)
    }
    if (mode === 'cubic') {
      const [t, A] = [f(source(i) - Math.floor(source(i))), -0.75]
      const outer = (v: number): number => ((A * v - 5 * A) * v + 8 * A) * v - 4 * A
      const inner = (v: number): number => ((A + 2) * v - (A + 3)) * v * v + 1
      const weights = [outer(t + 1), inner(t), inner(1 - t), outer(2 - t)]
      weights.forEach((w, k) => entry(i, Math.floor(source(i)) - 1 + k, w))
    }
    if (mode === 'area') {
      const [start, end] = [Math.floor((i * n) / size), Math.ceil(((i + 1) * n) / size)]
      for (let j = start; j < end; j++) entry(i, j, 1 / (end - start))
    }
  }
  matrix = keep(new SparseMatrix(rows, columns, values, [size, n]))
  matrices().set(key, matrix)
  return matrix
}

/**
 * Interpolate `x` along the dimensions `dims` to the new `size`, as `torch.nn.functional.interpolate`.
 *
 * `size` and `dims` have the same length. `alignCorners` is only supported for the modes `linear` and `cubic`.
 * `area` needs one to three and `cubic` exactly two dimensions.
 */
export function interpolate(
  x: Tensor,
  size: readonly number[],
  dims: readonly number[],
  mode: InterpolateMode = 'linear',
  options: { alignCorners?: boolean } = {},
): Tensor {
  if (dims.length !== size.length) throw new Error('Must provide matching length size and dim arguments.')
  const normalized = normalizeIndices(x.rank, dims)
  if (normalized.every((d, k) => x.shape[d] === size[k])) return x
  if (options.alignCorners !== undefined && mode !== 'linear' && mode !== 'cubic') {
    throw new Error("alignCorners is only supported for 'linear' and 'cubic' modes.")
  }
  if (!['nearest', 'linear', 'area', 'cubic'].includes(mode)) throw new Error("mode must be one of 'nearest', 'linear', 'area', or 'cubic'.")
  if (mode === 'area' && (dims.length < 1 || dims.length > 3)) throw new Error(`mode='area' requires 1-3 interpolation dimensions, got ${dims.length}.`)
  if (mode === 'cubic' && dims.length !== 2) throw new Error('Cubic interpolation is only supported for two dimensions.')
  // all modes are separable: resize one dimension after the other
  let result = isComplex(x.dtype) ? x : x.cast('float32')
  normalized.forEach((d, k) => {
    if (result.shape[d] !== size[k]) result = resizeMatrix(mode, result.shape[d], size[k], options.alignCorners ?? false).matvec(result, d)
  })
  return result
}

/**
 * A function that applies `fn` to a low resolution version of its argument, with the dimensions `dims` reduced
 * to `size`, and returns the result interpolated back to the original size.
 */
export function applyLowres(fn: (x: Tensor) => Tensor, size: readonly number[], dims: readonly number[]): (x: Tensor) => Tensor {
  return (x) =>
    interpolate(
      fn(interpolate(x, size, dims)),
      dims.map((d) => x.shape.at(d)!),
      dims,
    )
}
