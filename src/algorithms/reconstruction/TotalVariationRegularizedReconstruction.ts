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

/** Options of `TotalVariationRegularizedReconstruction.create`. */
export interface TotalVariationRegularizedReconstructionOptions extends DirectReconstructionOptions {
  /** Maximum number of PDHG iterations. Default 100. */
  maxIterations?: number
  /**
   * Tolerance of PDHG for the relative change of the primal solution; with zero, `maxIterations` iterations are
   * run. Default 0.
   */
  tolerance?: number
  /**
   * Number of unregularized CG iterations used to initialize PDHG. If a density compensation is available, CG
   * starts from the scaled density compensated direct reconstruction. Default 5.
   */
  initializationIterations?: number
  /** Dimensions `i` of the image along which the total variation regularization is applied, without repetitions. */
  regularizationDim: readonly number[]
  /**
   * Strengths `l_i` of the regularization. A single number is used for all dimensions; a list needs one scalar per
   * dimension of `regularizationDim`.
   */
  regularizationWeight: number | readonly (number | Tensor)[]
}

/**
 * Total variation (TV) regularized reconstruction.
 *
 * Solves the problem `min_x ||A x - y||_2^2 + sum_i l_i ||nabla_i x||_1` by using the PDHG algorithm. `A` is the
 * acquisition model (coil sensitivity maps, Fourier operator, k-space sampling), `y` is the acquired k-space data,
 * `l_i` are the strengths of the regularization along the different dimensions and `nabla_i` is the forward finite
 * difference operator applied to `x` along dimension `i`. Real and imaginary parts of the differences are
 * penalized separately.
 *
 * The density compensation is only used for the sensitivity maps and for the starting value of the CG iterations
 * that initialize PDHG.
 *
 * Instances are made with `await TotalVariationRegularizedReconstruction.create(options)`.
 */
export class TotalVariationRegularizedReconstruction extends DirectReconstruction<TotalVariationRegularizedReconstructionOptions> {
  /** The default density compensation of the iterative reconstructions is Pipe's method. */
  override dcfMethod: DcfMethod = 'pipe'
  /** Maximum number of PDHG iterations. */
  maxIterations: number
  /** Tolerance of PDHG for the relative change of the primal solution. */
  tolerance: number
  /** Number of unregularized CG iterations used to initialize PDHG. */
  initializationIterations: number
  /** Dimensions along which the total variation regularization is applied. */
  regularizationDim: readonly number[]
  /** Strengths of the regularization, shape `(dimensions)`. */
  regularizationWeight: Tensor

  /**
   * Use `create`, which also sets up the operators.
   *
   * @throws If `regularizationDim` has repeated values or differs in length from `regularizationWeight`.
   */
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

  /**
   * Apply the reconstruction.
   *
   * @param kdata - K-space data to reconstruct.
   * @returns The reconstructed image.
   * @throws If two entries of `regularizationDim` refer to the same dimension of the data.
   */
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
