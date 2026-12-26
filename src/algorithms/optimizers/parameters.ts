import { Operator } from '../../operators/Operator.ts'
import { cat, isComplex, sizeOf, tidy } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'

/** A scalar function of several tensors, as an operator or a plain function. */
export type Objective = Operator<Tensor[]> | ((...parameters: Tensor[]) => Tensor)

export const evaluate = (f: Objective, parameters: Tensor[]): Tensor => (f instanceof Operator ? f.forward(...parameters) : f(...parameters))

/**
 * All parameters as one real vector, complex parameters contributing real and imaginary parts, and the function
 * that splits such a vector back into tensors of the original shapes and dtypes.
 */
export function flattenParameters(parameters: Tensor[]): { flat: Tensor; unflatten: (flat: Tensor) => Tensor[] } {
  const real = (p: Tensor): Tensor => (isComplex(p.dtype) ? p.viewAsReal() : p.cast('float32')).flatten()
  const sizes = parameters.map((p) => sizeOf(p.shape) * (isComplex(p.dtype) ? 2 : 1))
  const starts = sizes.map((_, k) => sizes.slice(0, k).reduce((a, b) => a + b, 0))
  const unflatten = (flat: Tensor): Tensor[] =>
    parameters.map((p, k) => {
      const part = flat.narrow(0, starts[k], sizes[k])
      if (isComplex(p.dtype)) return part.reshape([...p.shape, 2]).viewAsComplex()
      return part.reshape(p.shape)
    })
  return { flat: tidy(() => cat(parameters.map(real)).copy()), unflatten }
}
