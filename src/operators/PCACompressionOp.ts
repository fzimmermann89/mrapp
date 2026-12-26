import { varimax } from '../algorithms/varimax.ts'
import { broadcastShapes, eigh, einsum } from '../tensor/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { rearrange } from '../utils/rearrange.ts'
import { LinearOperator } from './LinearOperator.ts'

export interface PCACompressionOpOptions {
  /**
   * Subtract the mean along the joint dimension, so that only fluctuations around the mean are encoded. Use it
   * for coil compression, but not for the compression of qMRI signals.
   */
  centering?: boolean
  /** Apply a varimax rotation to distribute the signal more equally across the components. */
  rotate?: boolean
}

/**
 * Compression along the last dimension onto the principal components of `data`.
 *
 * `data` has shape `(*other, joint, compression)`. One set of the `nComponents` strongest principal components
 * of the correlation along `compression` is found for everything along `joint`, separately for each element of
 * the batch dimensions `other`. The forward operator maps `(*other, joint, compression)` to
 * `(*other, joint, nComponents)`; the adjoint expands again.
 */
export class PCACompressionOp extends LinearOperator {
  /** Compression matrix of shape `(*other, 1, nComponents, compression)`. */
  readonly compressionMatrix: Tensor

  constructor(data: Tensor, nComponents: number, options: PCACompressionOpOptions = {}) {
    super()
    const { centering = true, rotate = false } = options
    const centred = centering ? data.sub(data.mean(-2, true)) : data
    const correlation = einsum('... joint comp1, ... joint comp2 -> ... comp1 comp2', centred.conj(), centred)
    const [, vectors] = eigh(correlation)
    // eigenvalues ascend: the last components are the strongest
    const v = rearrange(vectors, '... comp1 comp2 -> ... 1 comp2 comp1')
      .narrow(-2, vectors.shape.at(-1)! - nComponents, nComponents)
      .flip(-2)
    this.compressionMatrix = rotate ? varimax(v) : v
  }

  /** Reject inputs whose batch dimensions would be expanded by the compression matrix. */
  private checkBatchShape(data: Tensor, name: string): void {
    const matrixBatch = this.compressionMatrix.shape.slice(0, -2)
    const dataBatch = data.shape.slice(0, -1)
    const offset = dataBatch.length - matrixBatch.length
    if (offset >= 0 && matrixBatch.every((size, axis) => size === 1 || size === dataBatch[offset + axis])) return
    let broadcast: number[]
    try {
      broadcast = broadcastShapes(matrixBatch, dataBatch)
    } catch {
      throw new Error(`Shape mismatch in ${name}: Matrix [${this.compressionMatrix.shape}] cannot be multiplied with Data [${data.shape}].`)
    }
    if (broadcast.length !== dataBatch.length || broadcast.some((size, d) => size !== dataBatch[d])) {
      throw new Error('PCA input must have fully expanded batch dimensions.')
    }
  }

  /** Project `data (*other, joint, compression)` onto the principal components. */
  forward(data: Tensor): Tensor {
    this.checkBatchShape(data, 'Compression')
    return einsum('... components compression, ... compression -> ... components', this.compressionMatrix, data)
  }

  /** Expand `data (*other, joint, nComponents)` with the Hermitian transpose of the compression matrix. */
  adjoint(data: Tensor): Tensor {
    this.checkBatchShape(data, 'adjoint Compression')
    return einsum('... components compression, ... components -> ... compression', this.compressionMatrix.conj(), data)
  }
}
