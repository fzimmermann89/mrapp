/** Tensor reshaping utilities. */
import { broadcastShapes, broadcastTensors, cat, full, record, sizeOf } from '../tensor/index.ts'
import type { Index, Shape, Tensor } from '../tensor/index.ts'
import { rearrange } from './rearrange.ts'

/** Map a possibly negative index to `[0, ndim)`. */
export function normalizeIndex(ndim: number, index: number): number {
  if (index >= 0 && index < ndim) return index
  if (index >= -ndim && index < 0) return ndim + index
  throw new Error(`Invalid index ${index} for ${ndim} data dimensions`)
}

/** Normalize each index to `[0, ndim)`. Repeated indices are an error if `unique` is set. */
export function normalizeIndices(ndim: number, indices: number | readonly number[] | undefined, unique = true): number[] {
  if (indices === undefined) return []
  const normalized = [indices].flat().map((index) => normalizeIndex(ndim, index))
  if (unique && new Set(normalized).size !== normalized.length) {
    throw new Error(`Axis indices must be unique after normalization; got [${normalized}]`)
  }
  return normalized
}

const singletons = (n: number): number[] => new Array<number>(Math.max(n, 0)).fill(1)

/** Append `n` dimensions of size one: `(1, 2, 3)` and `n = 2` give `(1, 2, 3, 1, 1)`. */
export const unsqueezeRight = (x: Tensor, n: number): Tensor => x.reshape([...x.shape, ...singletons(n)])

/** Prepend `n` dimensions of size one: `(1, 2, 3)` and `n = 2` give `(1, 1, 1, 2, 3)`. */
export const unsqueezeLeft = (x: Tensor, n: number): Tensor => x.reshape([...singletons(n), ...x.shape])

/** Insert `n` dimensions of size one at `dim`: `(1, 2, 3)`, `dim = 2` and `n = 2` give `(1, 2, 1, 1, 3)`. */
export function unsqueezeAt(x: Tensor, dim: number, n: number): Tensor {
  if (n === 0) return x
  if (n === 1) return x.unsqueeze(dim)
  if (n < 0) throw new Error('n must be positive')
  if (dim < -x.rank - 1 || dim > x.rank) throw new Error(`Dimension ${dim} out of range for tensor of dimension ${x.rank}`)
  let d = dim
  // -1 inserts after the last dimension, as unsqueeze does
  if (d < 0) d = x.rank + d + 1
  return x.reshape([...x.shape.slice(0, d), ...singletons(n), ...x.shape.slice(d)])
}

/** Unsqueeze tensors at `dim` to `ndim` dimensions, by default to the largest number of dimensions among them. */
export function unsqueezeTensorsAt(x: Tensor[], dim: number, ndim?: number): Tensor[] {
  if (ndim !== undefined && ndim < Math.min(...x.map((el) => el.rank))) {
    throw new Error('ndim must be greater or equal to the minimum number of dimensions of the input tensors')
  }
  const target = ndim ?? Math.max(...x.map((el) => el.rank))
  return x.map((el) => unsqueezeAt(el, dim, target - el.rank))
}

/** Unsqueeze tensors on the left to the same number of dimensions, at least `ndim`. */
export function unsqueezeTensorsLeft(x: Tensor[], ndim = 0): Tensor[] {
  const target = Math.max(ndim, ...x.map((el) => el.rank))
  return x.map((el) => unsqueezeLeft(el, target - el.rank))
}

/** Unsqueeze tensors on the right to the same number of dimensions, at least `ndim`. */
export function unsqueezeTensorsRight(x: Tensor[], ndim = 0): Tensor[] {
  const target = Math.max(ndim, ...x.map((el) => el.rank))
  return x.map((el) => unsqueezeRight(el, target - el.rank))
}

/**
 * Broadcast tensors after unsqueezing them on the right to the same number of dimensions.
 *
 * Shapes `(1, 2, 3)`, `(1, 2)` and `(2)` all become `(2, 2, 3)`.
 */
export const broadcastRight = (...x: Tensor[]): Tensor[] => broadcastTensors(...unsqueezeTensorsRight(x))

/**
 * Reduce expanded dimensions of a view to size one, which undoes `expand`.
 *
 * Only the dimensions `dims` are reduced, by default all.
 */
export function reduceView(x: Tensor, dims?: number | readonly number[]): Tensor {
  const reduced = dims === undefined ? x.shape.map((_, d) => d) : normalizeIndices(x.rank, dims, false)
  return x.index(...x.shape.map((_, d): Index => (x.strides[d] === 0 && reduced.includes(d) ? [0, 1] : null)))
}

/** Strides that view a tensor of shape `oldShape` and strides `oldStrides` as `newShape`, if that is possible. */
function viewStrides(oldShape: Shape, oldStrides: readonly number[], newShape: Shape): number[] | undefined {
  if (sizeOf(oldShape) === 0 || oldShape.length === 0) return newShape.map(() => 1)
  const strides = new Array<number>(newShape.length)
  let viewDim = newShape.length - 1
  let chunkBase = oldStrides.at(-1)!
  let [tensorCount, viewCount] = [1, 1]
  for (let d = oldShape.length - 1; d >= 0; d--) {
    tensorCount *= oldShape[d]
    if (d !== 0 && (oldShape[d - 1] === 1 || oldStrides[d - 1] === tensorCount * chunkBase)) continue
    while (viewDim >= 0 && (viewCount < tensorCount || newShape[viewDim] === 1)) {
      strides[viewDim] = viewCount * chunkBase
      viewCount *= newShape[viewDim--]
    }
    if (viewCount !== tensorCount) return undefined
    if (d > 0) {
      chunkBase = oldStrides[d - 1]
      tensorCount = 1
      viewCount = 1
    }
  }
  if (viewDim !== -1) return undefined
  return strides
}

/**
 * For each dimension of the old shape, whether it can be collapsed to a singleton before reshaping.
 *
 * Dimensions of both shapes are grouped from the right into the smallest groups with the same number of
 * elements. A group whose old dimensions all have stride zero stays broadcast.
 */
function collapsible(oldShape: Shape, newShape: Shape, oldStrides: readonly number[]): boolean[] {
  const collapse: boolean[] = []
  let [pointerOld, pointerNew] = [oldShape.length - 1, newShape.length - 1]
  while (pointerOld >= 0) {
    let [productNew, productOld] = [1, 1]
    const group: number[] = []
    while (productOld !== productNew || !group.length) {
      if (productOld <= productNew) {
        productOld *= oldShape[pointerOld]
        group.push(pointerOld--)
      } else productNew *= newShape[pointerNew--]
    }
    const broadcasted = group.every((d) => oldStrides[d] === 0)
    collapse.push(...group.map(() => broadcasted))
  }
  return collapse.reverse()
}

/**
 * Reshape a tensor and keep broadcast (stride zero) dimensions broadcast where possible.
 *
 * One entry of `shape` may be -1. Only dimensions that are joined with dimensions that are not broadcast are
 * copied.
 */
export function reshapeBroadcasted(x: Tensor, shape: Shape): Tensor {
  const known = shape.reduce((a, b) => (b === -1 ? a : a * b), 1)
  if (shape.filter((n) => n === -1).length > 1) throw new Error('only one dimension can be inferred')
  const target = shape.map((n) => (n === -1 ? x.size / known : n))
  if (sizeOf(target) !== x.size || target.some((n) => !Number.isInteger(n))) {
    throw new Error(`shape [${shape}] is invalid for input of size ${x.size}`)
  }
  const view = (source: Tensor): Tensor | undefined => {
    const strides = viewStrides(source.shape, source.strides, target)
    if (!strides) return undefined
    return record(source.view(target, strides, source.offset), [source], (g) => [g.reshape(source.shape)], [])
  }
  const direct = view(x)
  if (direct) return direct
  const collapse = collapsible(x.shape, target, x.strides)
  const dense = x.index(...collapse.map((c): Index => (c ? [0, 1] : null))).contiguous()
  return view(dense.expand(x.shape))!
}

/** Flat index of the multi-dimensional integer index `multiIndex` into a tensor of shape `dims`. */
export function ravelMultiIndex(multiIndex: readonly Tensor[], dims: readonly number[]): Tensor {
  if (multiIndex.length !== dims.length) throw new Error('multiIndex and dims must have the same length')
  return multiIndex.slice(1).reduce((flat, index, k) => flat.mul(full([], dims[k + 1], 'int32')).add(index), multiIndex[0])
}

/**
 * `rearrange` that keeps broadcast dimensions broadcast.
 *
 * The tensor is first broadcast to `broadcastedShape`, if given. With `reduceViews`, broadcast dimensions of the
 * result are reduced to singletons.
 */
export function broadcastedRearrange(
  x: Tensor,
  pattern: string,
  options: { broadcastedShape?: Shape; reduceViews?: boolean; sizes?: Record<string, number> } = {},
): Tensor {
  const { broadcastedShape, reduceViews = true, sizes = {} } = options
  const result = rearrange(broadcastedShape ? x.expand(broadcastedShape) : x, pattern, sizes, reshapeBroadcasted)
  return reduceViews ? reduceView(result) : result
}

/** Expand a tensor to `size` along `dim`. */
export const expandDim = (x: Tensor, dim: number, size: number): Tensor => x.expand(x.shape.with(normalizeIndex(x.rank, dim), size))

/**
 * Broadcast shapes against each other in all dimensions but `dim`, where each shape keeps its size.
 *
 * Shapes are first padded with ones on the left to the same length.
 */
export function broadcastShapesExcept(shapes: readonly Shape[], dim: number): number[][] {
  const ndim = Math.max(...shapes.map((shape) => shape.length))
  const padded = shapes.map((shape) => [...singletons(ndim - shape.length), ...shape])
  const d = normalizeIndex(ndim, dim)
  const common = broadcastShapes(...padded.map((shape) => shape.with(d, 1)))
  return padded.map((shape) => common.with(d, shape[d]))
}

/**
 * Concatenate tensors along `dim` and keep dimensions broadcast that are broadcast in all of them.
 *
 * With `reduceViews` these dimensions are singletons in the result, otherwise they are expanded.
 */
export function broadcastedConcatenate(tensors: readonly Tensor[], dim: number, reduceViews = true): Tensor {
  const first = tensors[0]
  if (tensors.some((t) => t.rank !== first.rank)) throw new Error('All tensors must have the same number of dimensions')
  const d = normalizeIndex(first.rank, dim)
  if (first.shape.some((n, k) => k !== d && tensors.some((t) => t.shape[k] !== n))) {
    throw new Error('All shapes must have the same size except for the concatenation dimension')
  }
  const idx = first.shape.map((_, k): Index => (k !== d && tensors.every((t) => t.strides[k] === 0) ? [0, 1] : null))
  const result = cat(
    tensors.map((t) => t.index(...idx)),
    d,
  )
  if (reduceViews) return result
  return result.expand(first.shape.with(d, result.shape[d]))
}
