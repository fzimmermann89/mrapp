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

export interface TotalVariationDenoisingOptions {
  /** Initial image, by default the noisy image. */
  initialImage?: Tensor
  /** Maximum number of PDHG iterations. */
  maxIterations?: number
  /** Tolerance of the relative change of the image. With zero all iterations are run. */
  tolerance?: number
}

/**
 * Total variation denoising: solves `min_x ||x - y||_2^2 + sum_i l_i ||nabla_i x||_1` with PDHG.
 *
 * `nabla_i` are forward finite differences along the dimensions `regularizationDim` and `l_i` the
 * `regularizationWeight`: one value for all dimensions or one scalar per dimension. The result has the type and
 * shape of `idata`, a tensor or an `IData`, whose header is kept.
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
