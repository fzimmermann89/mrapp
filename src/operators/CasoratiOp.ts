import { sizeOf } from '../tensor/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { reshapeBroadcasted } from '../utils/reshape.ts'
import { IdentityOp, LinearOperator } from './LinearOperator.ts'

/**
 * Arrange a tensor as a batch of Casorati matrices.
 *
 * `new CasoratiOp(0, [ny, nx])` maps images of shape `(time, slice, ny, nx)` to `(slice, ny * nx, time)`. The
 * adjoint restores the original layout, even if a projection has changed the number of columns.
 */
export class CasoratiOp extends LinearOperator {
  /** Sizes of the dimensions that are combined into the rows of the matrices. */
  readonly domainSize: readonly number[]
  /** The joint dimensions followed by the column dimension, in the layout of the input. */
  private readonly source: number[]
  /** The last dimensions, to which `source` is moved before the rows are merged. */
  private readonly destination: number[]

  /**
   * @param dim - The input dimension that indexes the matrix columns, e.g. time or coils.
   * @param domainSize - Sizes of the dimensions `jointDims` that are combined into rows.
   * @param jointDims - The dimensions that are combined into rows, by default the last `domainSize.length` ones. All
   *   other dimensions keep their order as batch dimensions.
   * @throws If a size is negative or if `jointDims` and `domainSize` differ in length.
   */
  constructor(dim: number, domainSize: readonly number[], jointDims?: readonly number[]) {
    super()
    this.domainSize = domainSize
    if (domainSize.some((size) => size < 0)) throw new Error('domainSize must contain nonnegative sizes')
    const joint = jointDims ?? domainSize.map((_, k) => k - domainSize.length)
    if (joint.length !== domainSize.length) throw new Error('jointDims and domainSize must have the same length')
    this.source = [...joint, dim]
    this.destination = this.source.map((_, k) => k - this.source.length)
  }

  /**
   * Form the Casorati matrices.
   *
   * @param x - Tensor with `domainSize` along the joint dimensions.
   * @returns Matrices of shape `(*batch, prod(domainSize), columns)`.
   * @throws If the shape of `x` along the joint dimensions is not `domainSize`.
   */
  forward(x: Tensor): Tensor {
    const moved = x.moveaxis(this.source, this.destination)
    const batch = moved.shape.slice(0, moved.rank - this.source.length)
    const rows = moved.shape.slice(batch.length, -1)
    if (rows.length !== this.domainSize.length || rows.some((n, k) => n !== this.domainSize[k])) {
      throw new Error('Input shape along jointDims must match domainSize')
    }
    return reshapeBroadcasted(moved, [...batch, sizeOf(rows), moved.shape.at(-1)!])
  }

  /**
   * Split the rows into the joint dimensions and restore the original order of dimensions.
   *
   * @param x - Matrices of shape `(*batch, prod(domainSize), columns)`. The number of columns may differ from that of
   *   the forward input.
   * @returns Tensor in the layout of the forward input.
   * @throws If `x` does not have `prod(domainSize)` rows.
   */
  adjoint(x: Tensor): Tensor {
    if (x.rank < 2 || x.shape.at(-2) !== sizeOf(this.domainSize)) throw new Error('Expected matrices with prod(domainSize) rows')
    const split = x.reshape([...x.shape.slice(0, -2), ...this.domainSize, x.shape.at(-1)!])
    return split.moveaxis(this.destination, this.source)
  }

  /** The Gram operator, which is the identity: rearranging entries preserves inner products. */
  override get gram(): IdentityOp {
    return new IdentityOp()
  }
}
