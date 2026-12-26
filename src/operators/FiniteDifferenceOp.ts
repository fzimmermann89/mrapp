import { stack, tensor } from '../tensor/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { filterSeparable } from '../utils/filters.ts'
import { LinearOperator } from './LinearOperator.ts'

export type FiniteDifferenceMode = 'central' | 'forward' | 'backward' | 'secondDifference'

/**
 * Finite differences along the dimensions `dim`.
 *
 * One directional difference is computed per dimension and stacked along a new first dimension: an input of
 * shape `S` gives `(dim.length, *S)`, where entry `i` is the difference along `dim[i]`. The mode `'forward'`
 * computes `x[k + 1] - x[k]`, `'backward'` `x[k] - x[k - 1]`, `'central'` `(x[k + 1] - x[k - 1]) / 2` and
 * `'secondDifference'` `x[k + 1] - 2 x[k] + x[k - 1]`. Values beyond the boundary are zero (`'zeros'`) or taken
 * periodically (`'circular'`).
 */
export class FiniteDifferenceOp extends LinearOperator {
  readonly dim: readonly number[]
  readonly padMode: 'constant' | 'circular'
  readonly kernel: Tensor

  /** The kernel of three elements of a difference scheme. */
  static finiteDifferenceKernel(mode: FiniteDifferenceMode): Tensor {
    if (mode === 'forward') return tensor([0, -1, 1])
    if (mode === 'backward') return tensor([-1, 1, 0])
    if (mode === 'central') return tensor([-0.5, 0, 0.5])
    if (mode === 'secondDifference') return tensor([1, -2, 1])
    throw new Error(`mode should be one of (central, forward, backward, secondDifference), not ${mode}`)
  }

  constructor(dim: readonly number[], mode: FiniteDifferenceMode = 'forward', padMode: 'zeros' | 'circular' = 'zeros') {
    super()
    this.dim = dim
    this.padMode = padMode === 'zeros' ? 'constant' : padMode
    this.kernel = FiniteDifferenceOp.finiteDifferenceKernel(mode)
  }

  /** Directional differences of `x`, shape `(dim.length, *x.shape)`. */
  forward(x: Tensor): Tensor {
    return stack(this.dim.map((dim) => filterSeparable(x, [this.kernel], [dim], this.padMode)))
  }

  /** Apply the flipped kernel to each directional component of `y` and sum over the directions. */
  adjoint(y: Tensor): Tensor {
    if (y.shape[0] !== this.dim.length) {
      throw new Error('First dimension of input tensor has to match the number of finite difference directions.')
    }
    const kernel = this.kernel.flip(-1)
    return stack(this.dim.map((dim, i) => filterSeparable(y.select(0, i), [kernel], [dim], this.padMode))).sum(0)
  }
}
