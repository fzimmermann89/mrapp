import { isComplex, where } from '../tensor/index.ts'
import type { Tensor } from '../tensor/index.ts'

/**
 * Euclidean norm of the real or complex `x` over `dims`, or over all dimensions, with a zero gradient at zero
 * vectors. Component squares can underflow or overflow at extreme magnitudes.
 */
export function vectorNorm(x: Tensor, dims?: number | number[], keepdim = false): Tensor {
  const squares = isComplex(x.dtype) ? x.real().square().add(x.imag().square()) : x.cast('float32').square()
  const squaredNorm = squares.sum(dims, keepdim)
  const zero = squaredNorm.eq(0)
  return where(zero, 0, where(zero, 1, squaredNorm).sqrt())
}
