import type { ProximableFunctional } from '../../operators/Functional.ts'
import { LinearOperator } from '../../operators/LinearOperator.ts'
import { LinearOperatorMatrix } from '../../operators/LinearOperatorMatrix.ts'
import { Operator } from '../../operators/Operator.ts'
import { ProximableFunctionalSeparableSum } from '../../operators/ProximableFunctionalSeparableSum.ts'
import { cat, isComplex, sizeOf, tidy } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'

/**
 * A scalar-valued function of several tensors that is to be minimized.
 *
 * Either an operator, whose `forward` is called with the parameters, or a plain function of the parameters that
 * returns a tensor with a single element.
 */
export type Objective = Operator<Tensor[]> | ((...parameters: Tensor[]) => Tensor)

/** `f` as a separable sum; a single functional becomes a sum of one. */
export const separableSum = (f: ProximableFunctionalSeparableSum | ProximableFunctional): ProximableFunctionalSeparableSum =>
  f instanceof ProximableFunctionalSeparableSum ? f : new ProximableFunctionalSeparableSum(f)

/** `op` as an operator matrix; a single operator becomes a 1 x 1 matrix. */
export const operatorMatrix = (op: LinearOperator | LinearOperatorMatrix): LinearOperatorMatrix => (op instanceof LinearOperator ? LinearOperatorMatrix.fromDiagonal(op) : op)

/**
 * Evaluate an objective.
 *
 * @param f - Objective.
 * @param parameters - Arguments of the objective.
 * @returns Value of the objective, a scalar tensor.
 */
export const evaluate = (f: Objective, parameters: Tensor[]): Tensor => (f instanceof Operator ? f.forward(...parameters) : f(...parameters))

/**
 * Concatenate parameters to one real vector.
 *
 * Real parameters are cast to float32 and flattened. A complex parameter contributes its real and imaginary parts
 * as interleaved real values, so that it is optimized as a pair of real parameters.
 *
 * @param parameters - Tensors of any shapes and dtypes.
 * @returns `flat`, a copy of all values as one float32 vector, and `unflatten`, which splits a vector of that
 *   length into tensors of the shapes of `parameters`. Complex parameters get their complex dtype back; real ones
 *   stay float32.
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
