/** Tensor reshaping utilities. */
import { broadcastShapes, broadcastTensors, cat, full, record, sizeOf } from '../tensor/index.ts'
import type { Index, Shape, Tensor } from '../tensor/index.ts'
import { rearrange } from './rearrange.ts'

/**
 * Normalize a possibly negative index to `[0, ndim)`.
 *
 * @param ndim - Number of dimensions.
 * @param index - Index to normalize. Negative indices count from the end.
 * @throws If the index is outside of `[-ndim, ndim)`.
 */
export function normalizeIndex(ndim: number, index: number): number {
  if (index >= 0 && index < ndim) return index
  if (index >= -ndim && index < 0) return ndim + index
  throw new Error(`Invalid index ${index} for ${ndim} data dimensions`)
}

/**
 * Normalize each index in `indices` to the range `[0, ndim)`.
 *
 * @param ndim - Number of dimensions.
 * @param indices - One or more axis indices; negative indices count from the end. `undefined` means no indices and
 *   gives an empty list.
 * @param unique - Whether repeated indices, after normalization, are an error.
 * @returns The normalized indices.
 * @throws If an index is outside of `[-ndim, ndim)`, or if `unique` is set and indices repeat.
 */
export function normalizeIndices(ndim: number, indices: number | readonly number[] | undefined, unique = true): number[] {
  if (indices === undefined) return []
  const normalized = [indices].flat().map((index) => normalizeIndex(ndim, index))
  if (unique && new Set(normalized).size !== normalized.length) {
    throw new Error(`Axis indices must be unique after normalization; got [${normalized}]`)
  }
  return normalized
}

/** `n` ones, none for negative `n`. */
const singletons = (n: number): number[] => new Array<number>(Math.max(n, 0)).fill(1)

/**
 * Unsqueeze multiple times in the rightmost dimension: a tensor of shape `(1, 2, 3)` and `n = 2` give the shape
 * `(1, 2, 3, 1, 1)`.
 *
 * @param x - Tensor to unsqueeze.
 * @param n - Number of times to unsqueeze.
 * @returns Unsqueezed tensor, a view.
 */
export const unsqueezeRight = (x: Tensor, n: number): Tensor => x.reshape([...x.shape, ...singletons(n)])

/**
 * Unsqueeze multiple times in the leftmost dimension: a tensor of shape `(1, 2, 3)` and `n = 2` give the shape
 * `(1, 1, 1, 2, 3)`.
 *
 * @param x - Tensor to unsqueeze.
 * @param n - Number of times to unsqueeze.
 * @returns Unsqueezed tensor, a view.
 */
export const unsqueezeLeft = (x: Tensor, n: number): Tensor => x.reshape([...singletons(n), ...x.shape])

/**
 * Unsqueeze multiple times at a specific dimension: a tensor of shape `(1, 2, 3)`, `dim = 2` and `n = 2` give the shape
 * `(1, 2, 1, 1, 3)`.
 *
 * @param x - Tensor to unsqueeze.
 * @param dim - Dimension to unsqueeze at. Negative values are allowed; -1 appends the dimensions.
 * @param n - Number of times to unsqueeze.
 * @returns Unsqueezed tensor, a view.
 * @throws If `n` is negative or `dim` out of range.
 */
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

/**
 * Unsqueeze tensors at a specific dimension to the same number of dimensions.
 *
 * - Tensors with shapes `(1, 2, 3)` and `(1, 3)` and `dim = -2` result in tensors with shapes `(1, 2, 3)` and
 *   `(1, 1, 3)`, as the maximum number of input dimensions is 3.
 * - Tensors with shapes `(1, 2, 3)` and `(1, 3)` and `dim = 1` and `ndim = 4` result in tensors with shapes
 *   `(1, 1, 2, 3)` and `(1, 1, 1, 3)`.
 *
 * @param x - Tensors to unsqueeze.
 * @param dim - Dimension to unsqueeze at.
 * @param ndim - Number of dimensions to unsqueeze to. By default the maximum number of dimensions of the input tensors.
 * @returns Unsqueezed tensors (views) with the same number of dimensions.
 * @throws If `ndim` is smaller than the smallest number of dimensions of the tensors.
 */
export function unsqueezeTensorsAt(x: Tensor[], dim: number, ndim?: number): Tensor[] {
  if (ndim !== undefined && ndim < Math.min(...x.map((el) => el.rank))) {
    throw new Error('ndim must be greater or equal to the minimum number of dimensions of the input tensors')
  }
  const target = ndim ?? Math.max(...x.map((el) => el.rank))
  return x.map((el) => unsqueezeAt(el, dim, target - el.rank))
}

/**
 * Unsqueeze tensors on the left to the same number of dimensions.
 *
 * @param x - Tensors to unsqueeze.
 * @param ndim - Minimum number of dimensions to unsqueeze to. The tensors are unsqueezed to the maximum of it and of
 *   their numbers of dimensions.
 * @returns Unsqueezed tensors (views).
 */
export function unsqueezeTensorsLeft(x: Tensor[], ndim = 0): Tensor[] {
  const target = Math.max(ndim, ...x.map((el) => el.rank))
  return x.map((el) => unsqueezeLeft(el, target - el.rank))
}

/**
 * Unsqueeze tensors on the right to the same number of dimensions.
 *
 * @param x - Tensors to unsqueeze.
 * @param ndim - Minimum number of dimensions to unsqueeze to. The tensors are unsqueezed to the maximum of it and of
 *   their numbers of dimensions.
 * @returns Unsqueezed tensors (views).
 */
export function unsqueezeTensorsRight(x: Tensor[], ndim = 0): Tensor[] {
  const target = Math.max(ndim, ...x.map((el) => el.rank))
  return x.map((el) => unsqueezeRight(el, target - el.rank))
}

/**
 * Broadcasting on the right.
 *
 * Given multiple tensors, apply broadcasting with unsqueezing on the right: first, tensors are unsqueezed on the right
 * to the same number of dimensions, then `broadcastTensors` is used. Broadcasting on the left is the regular
 * `broadcastTensors`.
 *
 * Tensors with shapes `(1, 2, 3)`, `(1, 2)` and `(2)` result in tensors with shapes `(2, 2, 3)`.
 *
 * @param x - Tensors to broadcast.
 * @returns Broadcasted tensors (views).
 */
export const broadcastRight = (...x: Tensor[]): Tensor[] => broadcastTensors(...unsqueezeTensorsRight(x))

/**
 * Reduce expanded dimensions in a view to singletons.
 *
 * Reduce either all or specific dimensions to a singleton if they point to the same memory address, i.e. have a stride
 * of zero. This undoes `expand`.
 *
 * @param x - Input tensor.
 * @param dims - Only reduce expanded dimensions in the specified dimensions. By default all expanded dimensions are
 *   reduced.
 * @returns A view of `x` with the same number of dimensions.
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
 * Reshape a tensor while preserving broadcasted (stride 0) dimensions where possible.
 *
 * Only broadcasted dimensions that are joined with dimensions that are not broadcasted are copied.
 *
 * @param x - The input tensor to reshape.
 * @param shape - The target shape. One of the values can be -1 and its size is inferred.
 * @returns A tensor reshaped to the target shape, preserving broadcasted dimensions where feasible.
 * @throws If the shape does not fit the number of elements, or more than one value is -1.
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

/**
 * Convert a multi-dimensional index into a flat index, as `numpy.ravel_multi_index`.
 *
 * @param multiIndex - Integer index tensors, one per dimension.
 * @param dims - The shape of the tensor being indexed.
 * @returns Flattened index, of the broadcast shape of the index tensors.
 * @throws If the number of index tensors is not the number of dimensions.
 */
export function ravelMultiIndex(multiIndex: readonly Tensor[], dims: readonly number[]): Tensor {
  if (multiIndex.length !== dims.length) throw new Error('multiIndex and dims must have the same length')
  return multiIndex.slice(1).reduce((flat, index, k) => flat.mul(full([], dims[k + 1], 'int32')).add(index), multiIndex[0])
}

/**
 * Rearrange a tensor with broadcasting.
 *
 * Performs `rearrange` on a tensor while preserving broadcasting: stride-0 dimensions are kept as stride-0 if possible
 * and not made contiguous, thus saving memory. Unlike the Python function, this supports the patterns of `rearrange`
 * only, not those of `einops.repeat`.
 *
 * A tensor of shape `(1, 16, 1, 768, 256)` with the pattern `'... (phase k1) k0 -> phase ... k1 k0'` and
 * `sizes: { phase: 8 }` gives the shape `(8, 1, 16, 1, 96, 256)`. A tensor of shape `(1, 1, 1, 768, 1)` with
 * `broadcastedShape: [1, 16, 1, 768, 256]` gives the same shape with `reduceViews: false`, and `(8, 1, 1, 1, 96, 1)`
 * with `reduceViews: true`.
 *
 * @param x - The input tensor to rearrange.
 * @param pattern - The rearrange pattern, see `rearrange`.
 * @param options.broadcastedShape - The shape to broadcast the tensor to before rearranging. By default no additional
 *   broadcasting is performed.
 * @param options.reduceViews - Whether stride-0 dimensions are reduced to singleton dimensions after rearranging. True
 *   by default.
 * @param options.sizes - The lengths of the axes in the pattern that cannot be inferred.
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

/**
 * Expand a tensor in one dimension.
 *
 * @param x - The tensor to expand.
 * @param dim - The dimension to expand, which has to have size one or `size`.
 * @param size - The size to expand to.
 */
export const expandDim = (x: Tensor, dim: number, size: number): Tensor => x.expand(x.shape.with(normalizeIndex(x.rank, dim), size))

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
export function broadcastShapesExcept(shapes: readonly Shape[], dim: number): number[][] {
  const ndim = Math.max(...shapes.map((shape) => shape.length))
  const padded = shapes.map((shape) => [...singletons(ndim - shape.length), ...shape])
  const d = normalizeIndex(ndim, dim)
  const common = broadcastShapes(...padded.map((shape) => shape.with(d, 1)))
  return padded.map((shape) => common.with(d, shape[d]))
}

/**
 * Concatenate tensors while preserving broadcasting: dimensions that are broadcasted (stride 0) in all tensors are not
 * copied.
 *
 * @param tensors - The tensors to concatenate. They have to have the same shape except along `dim`.
 * @param dim - The dimension to concatenate along.
 * @param reduceViews - Whether stride-0 dimensions are singleton dimensions in the result. Otherwise they are expanded
 *   to their size.
 * @returns The concatenated tensor.
 * @throws If the tensors differ in their number of dimensions or in a size other than along `dim`.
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
