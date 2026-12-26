import { arange } from '../tensor/index.ts'
import type { DType, Shape, Tensor } from '../tensor/index.ts'
import { normalizeIndex } from './reshape.ts'

/**
 * Tensor of `shape` filled with increasing integers along `dim`.
 *
 * Tensors are immutable, so unlike the in-place Python `fill_range_` this returns a new tensor. It is a
 * broadcast view of the `shape[dim]` values.
 */
export function fillRange(shape: Shape, dim: number, dtype: DType = 'int32'): Tensor {
  const d = normalizeIndex(shape.length, dim)
  const values = arange(0, shape[d], 1, dtype).reshape(shape.map((n, k) => (k === d ? n : 1)))
  return values.expand(shape)
}
