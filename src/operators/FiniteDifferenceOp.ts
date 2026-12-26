import { stack, tensor } from '../tensor/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { filterSeparable } from '../utils/filters.ts'
import { LinearOperator } from './LinearOperator.ts'

/**
 * Finite difference scheme: `'forward'` is `x[k + 1] - x[k]`, `'backward'` `x[k] - x[k - 1]`, `'central'`
 * `(x[k + 1] - x[k - 1]) / 2` and `'secondDifference'` `x[k + 1] - 2 x[k] + x[k - 1]`.
 */
export type FiniteDifferenceMode = 'central' | 'forward' | 'backward' | 'secondDifference'

/**
 * Finite differences along the dimensions `dim`.
 *
 * Computes directional discrete derivatives, for example with `dim = [-2, -1]` the spatial gradient along `(y, x)`. One
 * directional difference is computed per dimension and stacked along a new first dimension: an input of shape `S` gives
 * `(dim.length, *S)`, where entry `i` is the difference along `dim[i]`. The mode `'forward'` computes
 * `x[k + 1] - x[k]`, `'backward'` `x[k] - x[k - 1]`, `'central'` `(x[k + 1] - x[k - 1]) / 2` and `'secondDifference'`
 * `x[k + 1] - 2 x[k] + x[k - 1]`, the second-order difference along each dimension, which is not summed over the
 * dimensions. Values beyond the boundary are zero (`'zeros'`) or taken periodically (`'circular'`).
 */
export class FiniteDifferenceOp extends LinearOperator {
  /** Dimensions along which finite differences are computed, in the order of the output. */
  readonly dim: readonly number[]
  /** Boundary handling of the filter: `'constant'` for zeros or `'circular'`. */
  readonly padMode: 'constant' | 'circular'
  /** The kernel of three elements of the difference scheme. */
  readonly kernel: Tensor

  /**
   * Return the one-dimensional kernel of a difference scheme.
   *
   * @param mode - The difference scheme.
   * @returns Kernel with three elements: `(0, -1, 1)` for `'forward'`, `(-1, 1, 0)` for `'backward'`, `(-1/2, 0, 1/2)`
   *   for `'central'` and `(1, -2, 1)` for `'secondDifference'`.
   * @throws If `mode` is none of these.
   */
  static finiteDifferenceKernel(mode: FiniteDifferenceMode): Tensor {
    if (mode === 'forward') return tensor([0, -1, 1])
    if (mode === 'backward') return tensor([-1, 1, 0])
    if (mode === 'central') return tensor([-0.5, 0, 0.5])
    if (mode === 'secondDifference') return tensor([1, -2, 1])
    throw new Error(`mode should be one of (central, forward, backward, secondDifference), not ${mode}`)
  }

  /**
   * @param dim - Dimensions along which finite differences are computed. Their order is the order of the directions in
   *   the output.
   * @param mode - Finite difference scheme.
   * @param padMode - Values beyond the boundary: zero (`'zeros'`) or periodic (`'circular'`).
   */
  constructor(dim: readonly number[], mode: FiniteDifferenceMode = 'forward', padMode: 'zeros' | 'circular' = 'zeros') {
    super()
    this.dim = dim
    this.padMode = padMode === 'zeros' ? 'constant' : padMode
    this.kernel = FiniteDifferenceOp.finiteDifferenceKernel(mode)
  }

  /**
   * Apply the directional finite differences.
   *
   * @param x - Input tensor of any shape `S`.
   * @returns The differences with shape `(dim.length, *S)`, in the order of `dim`.
   */
  forward(x: Tensor): Tensor {
    return stack(this.dim.map((dim) => filterSeparable(x, [this.kernel], [dim], this.padMode)))
  }

  /**
   * Apply the adjoint: filter each directional component of `y` with the flipped kernel and sum over the directions.
   *
   * @param y - Directional components stacked along the first dimension, with shape `(dim.length, *S)`.
   * @returns Tensor with shape `S`.
   * @throws If the first dimension of `y` does not have size `dim.length`.
   */
  adjoint(y: Tensor): Tensor {
    if (y.shape[0] !== this.dim.length) {
      throw new Error('First dimension of input tensor has to match the number of finite difference directions.')
    }
    const kernel = this.kernel.flip(-1)
    return stack(this.dim.map((dim, i) => filterSeparable(y.select(0, i), [kernel], [dim], this.padMode))).sum(0)
  }
}
