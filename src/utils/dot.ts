import type { Tensor } from '../tensor/index.ts'

/**
 * Inner product `<a, b> = sum(conj(a) * b)` of two tensors or lists of tensors, as a scalar tensor.
 *
 * For lists the inner products of the pairs are added, which is the inner product of the product space. The first
 * argument is conjugated unless `conjugate` is false.
 *
 * @param a - First tensor or tensors.
 * @param b - Second tensor or tensors, each of a shape that broadcasts with its partner in `a`.
 * @param conjugate - Whether `a` is conjugated. Without it the result is the bilinear `sum(a * b)`.
 * @returns A tensor without dimensions.
 * @throws If the lists differ in length.
 */
export function dot(a: Tensor | Tensor[], b: Tensor | Tensor[], conjugate = true): Tensor {
  const [as, bs] = [[a].flat(), [b].flat()]
  if (as.length !== bs.length) throw new Error('Both arguments need the same number of tensors')
  return as.map((x, k) => (conjugate ? x.vdot(bs[k]) : x.mul(bs[k]).sum())).reduce((x, y) => x.add(y))
}
