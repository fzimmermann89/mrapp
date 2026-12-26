import { IData } from '../../data/IData.ts'
import { L1Norm } from '../../operators/functionals/L1Norm.ts'
import { L2NormSquared } from '../../operators/functionals/L2NormSquared.ts'
import { IdentityOp } from '../../operators/LinearOperator.ts'
import type { LinearOperator } from '../../operators/LinearOperator.ts'
import { LinearOperatorMatrix } from '../../operators/LinearOperatorMatrix.ts'
import { Tensor, broadcastShapes, isComplex, isFloating, promote, tensor, tidy } from '../../tensor/index.ts'
import { pdhg } from '../optimizers/pdhg.ts'

export interface AnalysisDenoisingOptions {
  /** Initial image of the shape of the input, by default the noisy image. */
  initialImage?: Tensor
  /** Maximum number of PDHG iterations. */
  maxIterations?: number
  /** Tolerance of the relative change of the image. Zero disables early stopping. */
  tolerance?: number
}

/**
 * The regularization weight as a real tensor. Throws unless it is finite, nonnegative and broadcasts to `shape`
 * without expanding it.
 */
export async function coefficientWeight(regularizationWeight: number | Tensor, shape: readonly number[]): Promise<Tensor> {
  if (regularizationWeight instanceof Tensor && isComplex(regularizationWeight.dtype)) throw new Error('regularizationWeight must be real')
  const weight = tensor(regularizationWeight).cast('float32')
  if (!(await tidy(() => weight.isFinite().logicalAnd(weight.ge(0)).all()).item())) {
    throw new Error('regularizationWeight must be finite and nonnegative')
  }
  if (broadcastShapes(weight.shape, shape).join() !== shape.join()) throw new Error('regularizationWeight must not expand the coefficient shape')
  return weight
}

/**
 * Denoise by minimising the analysis sparsity objective `1/2 ||x - y||^2 + sum_i w_i |(A x)_i|` with PDHG.
 *
 * `analysisOperator` maps images to coefficients. Complex coefficients are penalised by their magnitude.
 * `regularizationWeight` is a nonnegative scalar or a map that broadcasts to the shape of the coefficients.
 * The result has the type and shape of `idata`, a tensor or an `IData`, whose header is kept.
 */
export async function analysisDenoising<Image extends Tensor | IData>(
  idata: Image,
  analysisOperator: LinearOperator,
  regularizationWeight: number | Tensor,
  options: AnalysisDenoisingOptions = {},
): Promise<Image> {
  const { maxIterations = 100, tolerance = 0 } = options
  if (maxIterations < 1) throw new Error('maxIterations must be positive')
  if (!Number.isFinite(tolerance) || tolerance < 0) throw new Error('tolerance must be finite and nonnegative')
  const image = idata instanceof Tensor ? idata : idata.data
  if (!isFloating(image.dtype) || image.size === 0) throw new Error('image must be a nonempty floating point or complex tensor')
  const coefficients = tidy(() => analysisOperator.forward(image))
  const weight = await coefficientWeight(regularizationWeight, coefficients.shape)
  const dtype = promote(image.dtype, coefficients.dtype)
  coefficients.dispose()
  let initialImage = image.cast(dtype)
  if (options.initialImage) {
    if (options.initialImage.shape.join() !== image.shape.join()) throw new Error('initial value must have exactly the expected shape')
    if (isComplex(options.initialImage.dtype) && !isComplex(dtype)) throw new Error('initial value must not introduce a complex dtype')
    initialImage = options.initialImage.cast(dtype)
  }
  const [result] = await pdhg(
    new L2NormSquared({ target: image }).rmul(0.5).hstack(new L1Norm({ weight })),
    null,
    new LinearOperatorMatrix([[new IdentityOp()], [analysisOperator]]),
    [initialImage],
    { maxIterations, tolerance },
  )
  return (idata instanceof Tensor ? result : new IData(result, idata.header)) as Image
}
