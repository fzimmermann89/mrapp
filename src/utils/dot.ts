import type { Tensor } from '../tensor/index.ts'

/**
 * Inner product `<a, b>` of two tensors or lists of tensors, as a scalar tensor.
 *
 * The first argument is conjugated unless `conjugate` is false.
 */
export function dot(a: Tensor | Tensor[], b: Tensor | Tensor[], conjugate = true): Tensor {
  const [as, bs] = [[a].flat(), [b].flat()]
  if (as.length !== bs.length) throw new Error('Both arguments need the same number of tensors')
  return as.map((x, k) => (conjugate ? x.vdot(bs[k]) : x.mul(bs[k]).sum())).reduce((x, y) => x.add(y))
}
