import { isComplex, where } from '../tensor/index.ts'
import type { Tensor } from '../tensor/index.ts'

/**
 * Euclidean norm `sqrt(sum(|x|^2))` of the real or complex `x` over `dims`, or over all dimensions, with a zero
 * gradient at zero vectors, where the gradient of `norm` is not finite.
 *
 * Component squares can underflow or overflow at extreme magnitudes.
 *
 * @param x - Tensor to reduce.
 * @param dims - Dimensions to reduce, by default all.
 * @param keepdim - Keep the reduced dimensions with size one.
 * @returns The norms as `float32`.
 */
export function vectorNorm(x: Tensor, dims?: number | number[], keepdim = false): Tensor {
  const squares = isComplex(x.dtype) ? x.real().square().add(x.imag().square()) : x.cast('float32').square()
  const squaredNorm = squares.sum(dims, keepdim)
  const zero = squaredNorm.eq(0)
  return where(zero, 0, where(zero, 1, squaredNorm).sqrt())
}
