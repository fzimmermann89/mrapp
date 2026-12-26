import { IData } from '../../data/IData.ts'
import { FiniteDifferenceOp } from '../../operators/FiniteDifferenceOp.ts'
import { L1NormViewAsReal } from '../../operators/functionals/L1NormViewAsReal.ts'
import { L2NormSquared } from '../../operators/functionals/L2NormSquared.ts'
import { IdentityOp } from '../../operators/LinearOperator.ts'
import { LinearOperatorMatrix } from '../../operators/LinearOperatorMatrix.ts'
import { ProximableFunctionalSeparableSum } from '../../operators/ProximableFunctionalSeparableSum.ts'
import { Tensor, stack, tensor } from '../../tensor/index.ts'
import { normalizeIndex, unsqueezeRight } from '../../utils/reshape.ts'
import { pdhg } from '../optimizers/pdhg.ts'

/** Options of {@link totalVariationDenoising}. */
export interface TotalVariationDenoisingOptions {
  /** Initial image. Default: the noisy image `y`. */
  initialImage?: Tensor
  /** Maximum number of PDHG iterations. Default 100. */
  maxIterations?: number
  /**
   * Tolerance of PDHG for the relative change of the primal solution. Default 0, for which `maxIterations`
   * iterations are run.
   */
  tolerance?: number
}

/**
 * Apply total variation denoising.
 *
 * Solves `min_x ||x - y||_2^2 + sum_i l_i ||nabla_i x||_1` with {@link pdhg}. `y` is the given noisy image, `l_i`
 * are the strengths of the regularization along the different dimensions and `nabla_i` is the forward finite
 * difference along dimension `i`. Real and imaginary parts of complex differences are penalized separately.
 *
 * @param idata - Noisy image, as a tensor or an `IData`.
 * @param regularizationDim - Dimensions `i` along which the total variation regularization is applied.
 * @param regularizationWeight - Strengths `l_i` of the regularization. A single number is used for all dimensions;
 *   a list needs one scalar per dimension of `regularizationDim`.
 * @param options - See {@link TotalVariationDenoisingOptions}.
 * @returns Denoised image of the type and shape of `idata`. For an `IData` the header is kept.
 * @throws If dimensions and weights differ in length or a dimension is repeated.
 */
export async function totalVariationDenoising<Image extends Tensor | IData>(
  idata: Image,
  regularizationDim: readonly number[],
  regularizationWeight: number | readonly (number | Tensor)[],
  options: TotalVariationDenoisingOptions = {},
): Promise<Image> {
  const { maxIterations = 100, tolerance = 0 } = options
  const image = idata instanceof Tensor ? idata : idata.data
  const weights = typeof regularizationWeight === 'number' ? regularizationDim.map(() => regularizationWeight) : regularizationWeight
  if (regularizationDim.length !== weights.length) throw new Error('Regularization dimensions and weights must have the same length')
  const dims = regularizationDim.map((d) => normalizeIndex(image.rank, d))
  if (new Set(dims).size !== dims.length) throw new Error('Repeated values are not allowed in regularizationDim')

  const weight = unsqueezeRight(stack(weights.map((w) => tensor(w))), image.rank)
  const f = new ProximableFunctionalSeparableSum(new L2NormSquared({ target: image }), new L1NormViewAsReal({ weight }))
  const operator = new LinearOperatorMatrix([[new IdentityOp()], [new FiniteDifferenceOp(dims, 'forward')]])
  const [result] = await pdhg(f, null, operator, [options.initialImage ?? image], { maxIterations, tolerance })
  return (idata instanceof Tensor ? result : new IData(result, idata.header)) as Image
}
