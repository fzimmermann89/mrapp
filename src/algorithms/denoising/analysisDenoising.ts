import { IData } from '../../data/IData.ts'
import { L1Norm } from '../../operators/functionals/L1Norm.ts'
import { L2NormSquared } from '../../operators/functionals/L2NormSquared.ts'
import { IdentityOp } from '../../operators/LinearOperator.ts'
import type { LinearOperator } from '../../operators/LinearOperator.ts'
import { LinearOperatorMatrix } from '../../operators/LinearOperatorMatrix.ts'
import { Tensor, broadcastShapes, isComplex, isFloating, promote, tensor, tidy } from '../../tensor/index.ts'
import { pdhg } from '../optimizers/pdhg.ts'

/** Options of {@link analysisDenoising}. */
export interface AnalysisDenoisingOptions {
  /** Initial image of exactly the shape of the input. Default: the noisy image. */
  initialImage?: Tensor
  /** Maximum number of PDHG iterations, at least 1. Default 100. */
  maxIterations?: number
  /** Nonnegative tolerance of the relative change of the image. Default 0, which disables early stopping. */
  tolerance?: number
}

/**
 * Validate a regularization weight for coefficients of a given shape. Reads the weight back.
 *
 * @param regularizationWeight - Scalar or map of weights.
 * @param shape - Shape of the coefficients.
 * @returns The weight as a float32 tensor.
 * @throws If the weight is complex, not finite, negative, or does not broadcast to `shape` without expanding it.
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
 * Denoise by minimizing an analysis sparsity objective with PDHG.
 *
 * Solves `min_x 1/2 ||x - y||_2^2 + sum_i w_i |(A x)_i|` for the noisy image `y` with {@link pdhg}. Complex
 * coefficients are penalized by their magnitude, which preserves their phase under shrinkage.
 *
 * For convolutional denoising, compose a `ConvolutionOp` with a `RearrangeOp('... -> 1 ...')` that adds a singleton
 * input channel; the padding mode of the convolution determines the behavior at the boundary. This analysis model
 * is in general different from synthesis sparse coding, see {@link synthesisDenoising}.
 *
 * The initial image is cast to the promoted dtype of image and coefficients.
 *
 * @param idata - Noisy image, as a tensor or an `IData`.
 * @param analysisOperator - Linear map from images to coefficients, with a true adjoint.
 * @param regularizationWeight - Nonnegative finite scalar, or a map that broadcasts to the shape of the coefficients
 *   without expanding it.
 * @param options - See {@link AnalysisDenoisingOptions}.
 * @returns Denoised image of the type and shape of `idata`. For an `IData` the header is kept.
 * @throws If an option, the image, the weight or the initial image is invalid.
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
