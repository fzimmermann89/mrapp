/** Indexing that keeps the shape invariants of the data containers. */
import { expandIndex, isPositions, sizeOf } from '../tensor/index.ts'
import type { ExpandedIndex, Index, Shape, Tensor } from '../tensor/index.ts'

/** Objects that can be indexed with an `Indexer`. */
export interface HasIndex {
  /** A new object of the same kind with the index applied to its fields. */
  indexWith(indexer: Indexer): this
}

/**
 * An index for the fields of a data container, which are tensors that broadcast to a common shape.
 *
 * Fields with different singleton dimensions give results that broadcast to the result of a full tensor: dimensions
 * that exist only due to broadcasting stay singletons. In contrast to `Tensor.index`, dimensions are never removed and
 * new ones are only added at the front:
 * - an element `i` behaves like the slice `[i, i + 1]`,
 * - positions of one dimension keep their last dimension there and add the others at the front,
 * - paired positions of several dimensions leave singletons there and add the dimensions of the pairs at the front,
 * - `'new'` is only allowed at the beginning, and steps have to be positive.
 */
export class Indexer {
  /** The shape that tensors are broadcast to before indexing. */
  readonly shape: Shape
  /** One entry per dimension of `shape`. */
  private readonly specs: ExpandedIndex[]
  /** Number of new dimensions. */
  private readonly added: number

  /**
   * @param shape - Shape that the tensors to index broadcast to.
   * @param index - The index, see `Index`.
   * @throws If the index does not fit the shape, adds a dimension after other entries or has a negative step, or if paired
   *   positions have different shapes.
   */
  constructor(shape: Shape, index: readonly Index[]) {
    const expanded = expandIndex(index, shape)
    this.shape = shape
    this.specs = expanded
      .filter((spec) => spec !== 'new')
      .map((spec) => {
        const element = isPositions(spec) && !spec.shape.length ? spec.values[0] : spec
        return typeof element === 'number' ? [element, element + 1] : element
      })
    this.added = expanded.length - this.specs.length
    if (index.slice(this.added).includes('new')) throw new Error('New axes are only allowed at the beginning of the index')
    if (this.specs.some((spec) => Array.isArray(spec) && spec[2] < 0)) throw new Error('Negative step size for slices is not supported')
    const shapes = this.specs.filter(isPositions).map((spec) => spec.shape)
    if (new Set(shapes.map((s) => s.length)).size > 1 || new Set(shapes.filter((s) => sizeOf(s) !== 1).map(String)).size > 1) {
      throw new Error(`Paired positions must have the same shape, got ${shapes.map((s) => `[${s}]`).join(', ')}`)
    }
  }

  /**
   * Apply the index to a tensor.
   *
   * @throws If the tensor cannot be broadcast to `shape`.
   */
  apply(x: Tensor): Tensor {
    const full = x.expand(this.shape)
    const broadcast = this.shape.map((n, d) => n !== 1 && full.strides[d] === 0)
    const slices = this.specs.map((spec) => (isPositions(spec) ? null : spec))
    const sliced = full
      .index(...slices)
      .index(...broadcast.map((b): ExpandedIndex => (b ? [0, 1] : null)))
      .unsqueeze(0, this.added)

    const positions = this.specs.flatMap((spec, d) => (isPositions(spec) ? [{ ...spec, dim: d + this.added, broadcast: broadcast[d] }] : []))
    if (!positions.length) return sliced
    const single = positions.length === 1
    const picks = positions.filter((pick) => !pick.broadcast)
    const { shape } = positions.find(({ values }) => values.length !== 1) ?? positions[0]
    const rank = shape.length
    if (!picks.length) return single ? sliced.unsqueeze(0, rank - 1) : sliced.expand([...shape, ...sliced.shape])
    const dims = picks.map(({ dim }) => dim)
    const picked = sliced.moveaxis(dims, dims.map((_, k) => k)).index(...picks)
    if (single) return picked.moveaxis(rank - 1, rank - 1 + dims[0])
    return picked.reshape([...picked.shape.slice(0, rank), ...sliced.shape.map((n, d) => (dims.includes(d) ? 1 : n))])
  }
}
