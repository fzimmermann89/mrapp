/** Indexing that keeps the shape invariants of the data containers. */
import { Tensor, sizeOf } from '../tensor/index.ts'
import type { Index, Shape, Slice } from '../tensor/index.ts'

/** A boolean mask on the host with the given shape, see `hostMask`. */
export interface BoolMask {
  mask: ArrayLike<number | boolean>
  shape: Shape
}

/**
 * Index of one dimension: an element, a slice `[start, stop, step]`, everything (`null`), a new leading dimension
 * (`'new'`), an ellipsis (`'...'`), integer positions (an `Int32Array` or an `int32` tensor created from host
 * data), or a boolean mask over one or more dimensions.
 */
export type IndexerSpec = Index | Int32Array | Tensor | BoolMask

/** Objects that can be indexed with an `Indexer`. */
export interface HasIndex {
  indexWith(indexer: Indexer): this
}

/** Read a boolean tensor back so that it can be used as a mask in an index. */
export async function hostMask(mask: Tensor): Promise<BoolMask> {
  return { mask: await mask.cast('int32').data(), shape: mask.shape }
}

/** Integer positions with a shape. */
interface Positions {
  values: Int32Array
  shape: Shape
}

const isSlice = (spec: IndexerSpec): spec is Slice => Array.isArray(spec)
const isMask = (spec: IndexerSpec): spec is BoolMask => typeof spec === 'object' && spec !== null && 'mask' in spec
const isPositions = (spec: unknown): spec is Positions => typeof spec === 'object' && spec !== null && 'values' in spec

/** Positions of the non-zero elements of a mask, one array per dimension. */
function nonzero({ mask, shape }: BoolMask): Int32Array[] {
  const hits = Array.from({ length: sizeOf(shape) }, (_, i) => i).filter((i) => Boolean(mask[i]))
  let stride = sizeOf(shape)
  return shape.map((n) => {
    stride /= n
    return Int32Array.from(hits, (i) => Math.floor(i / stride) % n)
  })
}

/**
 * Indexing with broadcasting.
 *
 * An indexer is created from the broadcast shape of a container and an index. Applied to a tensor, it first
 * broadcasts the tensor to that shape and then indexes it. Dimensions that were only broadcast are singletons
 * in the result, so applying one indexer to fields with different singleton dimensions gives results that
 * broadcast to the shape a full tensor would have after indexing.
 *
 * Indexing never removes dimensions and adds new ones only at the front:
 * - a slice or `null` behaves as for tensors; negative steps are not supported.
 * - an integer `i` behaves like the slice `[i, i + 1]`.
 * - a single `Int32Array` of positions selects these elements along its dimension. An integer tensor with
 *   more dimensions keeps its last dimension there and adds the others at the front.
 * - with several position arrays (of the same shape) elements are picked jointly, as in numpy. The indexed
 *   dimensions become singletons and a new leading dimension enumerates the picked elements.
 * - a boolean mask (`hostMask`) covers as many dimensions as it has. Its singleton dimensions select everything.
 *   A mask with one other dimension acts as positions along it, with more as joint positions.
 * - `'new'` adds a dimension and is only allowed at the beginning, `'...'` stands for all dimensions not indexed.
 */
export class Indexer {
  readonly shape: Shape
  /** Slices and new dimensions, applied first as a view. */
  private readonly normalIndex: Index[]
  /** Integer positions per dimension, `null` for dimensions without. Empty if there are none at all. */
  private readonly fancyIndex: (Positions | null)[]
  private readonly moreThanOneVectorizedIndex: boolean
  /** Number of new leading dimensions. */
  private readonly added: number

  constructor(broadcastShape: Shape, index: readonly IndexerSpec[]) {
    let [hasEllipsis, hasBoolean, coveredAxes] = [false, false, 0]
    for (const idx of index) {
      if (idx === 'new') {
        if (hasEllipsis || coveredAxes) throw new Error('New axes are only allowed at the beginning of the index')
      } else if (idx === '...') {
        if (hasEllipsis) throw new Error('Only one ellipsis is allowed')
        hasEllipsis = true
      } else if (isMask(idx)) {
        if (hasBoolean) throw new Error('Only one boolean index is allowed')
        hasBoolean = true
        coveredAxes += idx.shape.length
      } else if (idx instanceof Tensor && idx.dtype !== 'int32') {
        throw new Error(`Unsupported index dtype ${idx.dtype}. Convert boolean masks with hostMask.`)
      } else coveredAxes += 1
    }
    if (coveredAxes > broadcastShape.length) {
      throw new Error('Too many indices. Indexing more than the number of available axes is not allowed')
    }
    const full = new Array<IndexerSpec>(broadcastShape.length - coveredAxes).fill(null)
    const expanded = hasEllipsis ? index.flatMap((idx) => (idx === '...' ? full : [idx])) : [...index, ...full]

    const normalIndex: Index[] = []
    const fancyIndex: (Positions | null)[] = []
    let vectorizedShape: Shape | undefined
    let position = 0
    const vectorized = (positions: Positions, size: number, check = true): void => {
      if (positions.values.some((el) => el >= size || el < -size)) {
        throw new Error(`Index out of bounds for axis ${position} with shape ${size}`)
      }
      if (check && vectorizedShape && (vectorizedShape.length !== positions.shape.length || vectorizedShape.some((n, d) => n !== positions.shape[d]))) {
        throw new Error(`All vectorized indices must have the same shape. Got [${positions.shape}] and [${vectorizedShape}]`)
      }
      if (check) vectorizedShape = positions.shape
      normalIndex.push(null)
      fancyIndex.push(positions)
      position += 1
    }
    for (const idx of expanded) {
      const size = broadcastShape[position]
      if (idx === 'new') {
        normalIndex.push('new')
        fancyIndex.push(null)
      } else if (typeof idx === 'number') {
        if (idx < -size || idx >= size) throw new Error(`Index ${idx} out of bounds for axis ${position} with shape ${size}`)
        normalIndex.push([idx, idx === -1 ? null : idx + 1])
        fancyIndex.push(null)
        position += 1
      } else if (idx === null || isSlice(idx)) {
        if ((idx?.[2] ?? 1) < 0) throw new Error('Negative step size for slices is not supported')
        normalIndex.push(idx)
        fancyIndex.push(null)
        position += 1
      } else if (isMask(idx)) {
        const lead = idx.shape.findIndex((n) => n !== 1)
        const core = lead < 0 ? [] : idx.shape.slice(lead, idx.shape.findLastIndex((n) => n !== 1) + 1)
        const leading = lead < 0 ? idx.shape.length : lead
        for (let k = 0; k < leading; k++) {
          normalIndex.push(null)
          fancyIndex.push(null)
        }
        position += leading
        const ids = nonzero({ mask: idx.mask, shape: core })
        core.forEach((n, k) => {
          if (n !== 1 && n !== broadcastShape[position]) {
            throw new Error(`Boolean index has wrong shape, got ${n} but expected ${broadcastShape[position]}`)
          }
          if (n === 1) {
            normalIndex.push(null)
            fancyIndex.push(null)
            position += 1
          } else vectorized({ values: ids[k], shape: [ids[k].length] }, n, false)
        })
        for (let k = leading + core.length; k < idx.shape.length; k++) {
          normalIndex.push(null)
          fancyIndex.push(null)
          position += 1
        }
      } else if (idx instanceof Tensor) {
        if (!idx.host) throw new Error('Integer index tensors have to be created from host data')
        vectorized({ values: idx.host, shape: idx.shape }, size)
      } else vectorized({ values: idx as Int32Array, shape: [(idx as Int32Array).length] }, size)
    }
    const count = fancyIndex.filter(isPositions).length
    this.shape = broadcastShape
    this.normalIndex = normalIndex
    this.fancyIndex = count ? fancyIndex : []
    this.moreThanOneVectorizedIndex = count > 1
    this.added = normalIndex.filter((idx) => idx === 'new').length
  }

  /** Apply the index to a tensor or to an object implementing `indexWith`. */
  apply<T extends Tensor | HasIndex>(target: T): T {
    if (!(target instanceof Tensor)) return (target as HasIndex).indexWith(this) as T
    const tensor: Tensor = target
    const lead = this.shape.length - tensor.rank
    if (lead < 0 || tensor.shape.some((n, d) => n !== 1 && n !== this.shape[lead + d])) {
      throw new Error('Tensor cannot be broadcasted to the desired shape')
    }
    // dimensions that exist only due to broadcasting are singletons in the result
    const broadcasted = [
      ...new Array<boolean>(this.added).fill(false),
      ...this.shape.map((n, d) => n !== 1 && (d < lead || tensor.shape[d - lead] === 1 || tensor.strides[d - lead] === 0)),
    ]
    const sliced = tensor.expand(this.shape).index(...this.normalIndex)
    const reduced = sliced.index(...broadcasted.map((b): Index => (b ? [0, 1] : null)))
    if (!this.fancyIndex.length) return reduced as T
    const positions = this.fancyIndex.flatMap((idx, d) => (idx ? [{ ...idx, dim: d }] : []))
    if (!this.moreThanOneVectorizedIndex) {
      const [{ values, shape, dim }] = positions
      if (broadcasted[dim] && shape.length === 0) return reduced.squeeze(dim) as T
      if (broadcasted[dim]) return reduced.reshape([...shape.slice(0, -1).map(() => 1), ...reduced.shape]) as T
      const picked = reduced.indexSelect(dim, values).unflatten(dim, shape)
      const extra = shape.slice(0, -1).map((_, k) => k)
      if (shape.length === 0 || !extra.length) return picked as T
      return picked.moveaxis(extra.map((k) => dim + k), extra) as T
    }
    // joint positions: pick along the flattened indexed dimensions, keep them as singletons
    const dims = positions.map((p) => p.dim)
    const sizes = dims.map((d) => reduced.shape[d])
    const length = Math.max(...positions.map((p) => p.values.length))
    const flat = new Int32Array(length)
    positions.forEach(({ values }, k) => {
      if (values.length !== length && values.length !== 1) throw new Error('All vectorized indices must have the same shape')
      for (let i = 0; i < length; i++) {
        const value = broadcasted[dims[k]] ? 0 : values[values.length === 1 ? 0 : i]
        flat[i] = flat[i] * sizes[k] + (value < 0 ? value + sizes[k] : value)
      }
    })
    const rest = reduced.shape.map((_, d) => d).filter((d) => !dims.includes(d))
    const joined = reduced.permute([...dims, ...rest]).reshape([sizeOf(sizes), ...rest.map((d) => reduced.shape[d])])
    const picked = joined.indexSelect(0, flat).unflatten(0, positions[0].values.length === length ? positions[0].shape : [length])
    const leading = picked.rank - rest.length
    return picked.reshape([...picked.shape.slice(0, leading), ...reduced.shape.map((n, d) => (dims.includes(d) ? 1 : n))]) as T
  }
}
