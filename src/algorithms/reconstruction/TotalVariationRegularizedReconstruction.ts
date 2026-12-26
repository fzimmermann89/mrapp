import { IData } from '../../data/IData.ts'
import type { KData } from '../../data/KData.ts'
import { FiniteDifferenceOp } from '../../operators/FiniteDifferenceOp.ts'
import { L1NormViewAsReal } from '../../operators/functionals/L1NormViewAsReal.ts'
import { L2NormSquared } from '../../operators/functionals/L2NormSquared.ts'
import { LinearOperatorMatrix } from '../../operators/LinearOperatorMatrix.ts'
import { ProximableFunctionalSeparableSum } from '../../operators/ProximableFunctionalSeparableSum.ts'
import { stack, tensor, tidyAsync } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { normalizeIndex, unsqueezeRight } from '../../utils/reshape.ts'
import { cg } from '../optimizers/cg.ts'
import { pdhg } from '../optimizers/pdhg.ts'
import { prewhitenKspace } from '../prewhitenKspace.ts'
import { DirectReconstruction } from './DirectReconstruction.ts'
import type { DirectReconstructionOptions } from './DirectReconstruction.ts'
import type { DcfMethod } from './Reconstruction.ts'

export interface TotalVariationRegularizedReconstructionOptions extends DirectReconstructionOptions {
  /** Maximum number of PDHG iterations. Default 100. */
  maxIterations?: number
  /** Tolerance of PDHG for the relative change of the image; with zero all iterations are run. Default 0. */
  tolerance?: number
  /** Number of unregularized CG iterations that initialize PDHG. Default 5. */
  initializationIterations?: number
  /** Dimensions along which the total variation is applied. */
  regularizationDim: readonly number[]
  /** Strengths of the regularization, one for all or one per dimension. */
  regularizationWeight: number | readonly (number | Tensor)[]
}

/**
 * Total variation regularized reconstruction.
 *
 * Solves `min_x ||A x - y||_2^2 + sum_i l_i ||nabla_i x||_1` with PDHG, where `A` is the acquisition model (coil
 * sensitivities and Fourier operator), `y` the data, and `nabla_i` the forward finite differences along the
 * dimensions `i` with the strengths `l_i`. The density compensation is only used for the sensitivity maps and
 * the starting value.
 */
export class TotalVariationRegularizedReconstruction extends DirectReconstruction<TotalVariationRegularizedReconstructionOptions> {
  override dcfMethod: DcfMethod = 'pipe'
  maxIterations: number
  tolerance: number
  initializationIterations: number
  regularizationDim: readonly number[]
  /** Strengths of the regularization, shape `(dimensions)`. */
  regularizationWeight: Tensor

  protected constructor(options: TotalVariationRegularizedReconstructionOptions) {
    super(options)
    const { maxIterations = 100, tolerance = 0, initializationIterations = 5, regularizationDim, regularizationWeight } = options
    this.maxIterations = maxIterations
    this.tolerance = tolerance
    this.initializationIterations = initializationIterations
    if (regularizationDim.length !== new Set(regularizationDim).size) throw new Error('Repeated values are not allowed in regularizationDim')
    this.regularizationDim = regularizationDim
    const weights = typeof regularizationWeight === 'number' ? regularizationDim.map(() => regularizationWeight) : regularizationWeight
    if (regularizationDim.length !== weights.length) throw new Error('Regularization dimensions and weights must have the same length')
    this.regularizationWeight = stack(weights.map((weight) => tensor(weight)))
  }

  /** Reconstruct `kdata`. */
  override forward(kdata: KData): Promise<IData> {
    const regularizationDim = this.regularizationDim.map((dim) => normalizeIndex(kdata.ndim, dim))
    if (regularizationDim.length !== new Set(regularizationDim).size) throw new Error('Repeated values are not allowed in regularizationDim')
    return tidyAsync(async (own) => {
      const { acquisitionOperator, l2NormSquared, l1Norm, operator, rightHandSide, start } = own(() => {
        if (this.noise !== null) kdata = prewhitenKspace(kdata, this.noise)
        let acquisitionOperator = this.fourierOp
        if (this.csmOp !== null) acquisitionOperator = acquisitionOperator.compose(this.csmOp)
        const l2NormSquared = new L2NormSquared({ target: kdata.data })
        const nablaOperator = new FiniteDifferenceOp(regularizationDim, 'forward')
        const l1Norm = new L1NormViewAsReal({ weight: unsqueezeRight(this.regularizationWeight, kdata.data.rank) })
        const operator = new LinearOperatorMatrix([[acquisitionOperator], [nablaOperator]])
        const rightHandSide = acquisitionOperator.adjoint(kdata.data)
        const start = this.iterativeInitialValue(acquisitionOperator, kdata.data, rightHandSide)
        return { acquisitionOperator, l2NormSquared, l1Norm, operator, rightHandSide, start }
      })
      const initialValue = own(
        await cg(acquisitionOperator.gram, rightHandSide, { initialValue: start, maxIterations: this.initializationIterations, tolerance: 0 }),
      )
      const [image] = await pdhg(new ProximableFunctionalSeparableSum(l2NormSquared, l1Norm), null, operator, [initialValue], {
        maxIterations: this.maxIterations,
        tolerance: this.tolerance,
      })
      return IData.fromTensorAndKHeader(image, kdata.header)
    })
  }
}
