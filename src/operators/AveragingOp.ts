import { Tensor, tensor } from '../tensor/index.ts'
import { normalizeIndex, unsqueezeRight } from '../utils/reshape.ts'
import { LinearOperator } from './LinearOperator.ts'

/** A range of indices as in a Python slice. */
export interface AveragingSlice {
  start?: number
  stop?: number
  step?: number
}

/** Indices of one group: a list of indices, a mask, a slice, or an integer tensor created from host data. */
export type AveragingGroup = readonly number[] | readonly boolean[] | Int32Array | AveragingSlice | Tensor

/** Indices of a group along a dimension of `size` elements. */
function groupIndices(group: AveragingGroup, size: number): number[] {
  if (group instanceof Tensor) {
    if (!group.host) throw new Error('Groups given as tensors have to be integer tensors created from host data.')
    return groupIndices(group.host, size)
  }
  if (Array.isArray(group) && typeof group[0] === 'boolean') return group.flatMap((selected, i) => (selected ? [i] : []))
  if (ArrayBuffer.isView(group) || Array.isArray(group)) return Array.from(group as number[], (i) => (i < 0 ? i + size : i))
  const { start, stop, step = 1 } = group as AveragingSlice
  const bound = (value: number | undefined, fallback: number): number => {
    if (value === undefined) return fallback
    const i = value < 0 ? value + size : value
    return step > 0 ? Math.min(Math.max(i, 0), size) : Math.min(Math.max(i, -1), size - 1)
  }
  const first = bound(start, step > 0 ? 0 : size - 1)
  const count = Math.max(0, Math.ceil((bound(stop, step > 0 ? size : -1) - first) / step))
  return Array.from({ length: count }, (_, i) => first + i * step)
}

/**
 * Averaging along a dimension over groups of elements.
 *
 * The output has one entry along `dim` for each group of `idx`, holding the average of the elements of the
 * group. This can for example simulate the effect of a sliding window average on a signal model.
 */
export class AveragingOp extends LinearOperator {
  readonly dim: number
  readonly idx: readonly AveragingGroup[]
  /** Size of the input along `dim`. If not given, the adjoint uses the size of the last input of `forward`. */
  domainSize?: number
  private lastDomainSize?: number

  /**
   * `idx` holds the indices of the input along `dim` to average over, one entry per output element. A tensor
   * with two dimensions holds one group per row. By default all elements form a single group.
   */
  constructor(dim: number, idx: readonly AveragingGroup[] | Tensor = [{}], domainSize?: number) {
    super()
    this.dim = dim
    this.domainSize = domainSize
    this.lastDomainSize = domainSize
    if (!(idx instanceof Tensor)) this.idx = idx
    else {
      const rows = idx
      if (!rows.host) throw new Error('Groups given as tensors have to be integer tensors created from host data.')
      const width = rows.size / rows.shape[0]
      this.idx = Array.from({ length: rows.shape[0] }, (_, i) => rows.host!.slice(i * width, (i + 1) * width))
    }
  }

  /** Indices of all groups along a dimension of `size` elements, the group of each index, and the reciprocal group sizes. */
  private groups(size: number): [indices: number[], group: number[], weights: Tensor] {
    const groups = this.idx.map((group) => groupIndices(group, size))
    if (groups.some((group) => !group.length)) throw new Error('Averaging requires nonempty groups.')
    return [groups.flat(), groups.flatMap((group, i) => group.map(() => i)), tensor(groups.map((group) => 1 / group.length))]
  }

  /** Average `x` over the groups. */
  forward(x: Tensor): Tensor {
    const dim = normalizeIndex(x.rank, this.dim)
    if (this.domainSize && this.domainSize !== x.shape[dim]) throw new Error(`Expected domain size ${this.domainSize}, got ${x.shape[dim]}`)
    this.lastDomainSize = x.shape[dim]
    const [indices, group, weights] = this.groups(x.shape[dim])
    const summed = x.indexSelect(dim, indices).indexAdd(dim, group, this.idx.length)
    return summed.mul(unsqueezeRight(weights, x.rank - dim - 1))
  }

  /**
   * Distribute each element of `x` to the elements of its group, divided by the size of the group. Elements
   * that belong to several groups receive the sum.
   */
  adjoint(x: Tensor): Tensor {
    if (this.domainSize === undefined) {
      if (this.lastDomainSize === undefined) throw new Error('Domain size is not set. Please set it explicitly or run forward first.')
      console.warn('Domain size is not set. Guessing the last used input size of the forward pass. Consider setting the domain size explicitly.')
      this.domainSize = this.lastDomainSize
    }
    const dim = normalizeIndex(x.rank, this.dim)
    const [indices, group, weights] = this.groups(this.domainSize)
    const weighted = x.mul(unsqueezeRight(weights, x.rank - dim - 1))
    return weighted.indexSelect(dim, group).indexAdd(dim, indices, this.domainSize)
  }
}
