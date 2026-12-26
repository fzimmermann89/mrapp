import { IData } from '../../data/IData.ts'
import type { KData } from '../../data/KData.ts'
import { IdentityOp } from '../../operators/LinearOperator.ts'
import type { LinearOperator } from '../../operators/LinearOperator.ts'
import { Tensor, item, tensor, tidy, tidyAsync } from '../../tensor/index.ts'
import { cg } from '../optimizers/cg.ts'
import { prewhitenKspace } from '../prewhitenKspace.ts'
import { DirectReconstruction } from './DirectReconstruction.ts'
import type { DirectReconstructionOptions } from './DirectReconstruction.ts'
import type { DcfMethod } from './Reconstruction.ts'

/** Options of `RegularizedIterativeSENSEReconstruction.create`. */
export interface RegularizedIterativeSENSEReconstructionOptions extends DirectReconstructionOptions {
  /** Number of CG iterations. Default 5. */
  nIterations?: number
  /**
   * Regularization target `x_reg` with the output shape of `B`, e.g. a reference image for the identity operator.
   * With the identity operator, a scalar target is broadcast to every pixel. Without it the target is zero, which
   * gives the penalty `lambda ||B x||_2^2`.
   */
  regularizationData?: number | Tensor
  /** Strength `lambda` of the regularization. Default 0. */
  regularizationWeight?: number | Tensor
  /** Linear operator `B` applied to the current estimate in the regularization term. By default the identity. */
  regularizationOp?: LinearOperator
}

/**
 * Regularized iterative SENSE reconstruction.
 *
 * Solves the problem `min_x ||A x - y||_2^2 + lambda ||B x - x_reg||_2^2` by using the conjugate gradient
 * algorithm to solve `H x = b` with `H = A^H A + lambda B^H B` and `b = A^H y + lambda B^H x_reg`. `A` is the
 * acquisition model (coil sensitivity maps, Fourier operator, k-space sampling), `y` is the acquired k-space data,
 * `lambda` is the regularization strength, `B` is a linear operator applied to `x`, and `x_reg` is the target with
 * the same shape as `B x`.
 *
 * For a zero `regularizationWeight` this reduces to the unregularized iterative SENSE problem
 * `min_x ||A x - y||_2^2` [PRU2001]. In [PRU2001] a k-space weighting of the loss is used and a k-space filter is
 * applied as a final step to null all k-space values outside the k-space coverage. This is not done here.
 *
 * The density compensation is only used for the sensitivity maps and for the starting value of CG, the scaled
 * density compensated direct reconstruction. Exactly `nIterations` CG iterations are run, without a tolerance.
 *
 * Instances are made with `await RegularizedIterativeSENSEReconstruction.create(options)`.
 *
 * References:
 * - [PRU2001] Pruessmann K, Weiger M, Boernert P, Boesiger P (2001) Advances in sensitivity encoding with
 *   arbitrary k-space trajectories. MRM 46, 638-651. https://doi.org/10.1002/mrm.1241
 */
export class RegularizedIterativeSENSEReconstruction extends DirectReconstruction<RegularizedIterativeSENSEReconstructionOptions> {
  /** The default density compensation of the iterative reconstructions is Pipe's method. */
  override dcfMethod: DcfMethod = 'pipe'
  /** Number of CG iterations. */
  nIterations: number
  /** Regularization target `x_reg`, or `null` for a zero target. */
  regularizationData: Tensor | null
  /** Strength `lambda` of the regularization. */
  regularizationWeight: Tensor
  /** Linear operator `B` of the regularization term. */
  regularizationOp: LinearOperator

  /** Use `create`, which also sets up the operators. */
  protected constructor(options: RegularizedIterativeSENSEReconstructionOptions) {
    super(options)
    const { nIterations = 5, regularizationData, regularizationWeight = 0, regularizationOp } = options
    this.nIterations = nIterations
    this.regularizationData = regularizationData === undefined ? null : tensor(regularizationData)
    this.regularizationWeight = tensor(regularizationWeight)
    this.regularizationOp = regularizationOp ?? new IdentityOp()
  }

  /**
   * Apply the reconstruction.
   *
   * @param kdata - K-space data to reconstruct.
   * @returns The reconstructed image.
   */
  override forward(kdata: KData): Promise<IData> {
    return tidyAsync(async (own) => {
      const regularized = !(await item(() => this.regularizationWeight.eq(0).all()))
      const [operator, rightHandSide, initialValue] = own(() =>
        tidy(() => {
            if (this.noise !== null) kdata = prewhitenKspace(kdata, this.noise)
            let acquisitionModel = this.fourierOp
            if (this.csmOp !== null) acquisitionModel = acquisitionModel.compose(this.csmOp)
            let operator = acquisitionModel.gram
            let rightHandSide = acquisitionModel.adjoint(kdata.data)
            if (regularized) {
              operator = operator.add(this.regularizationOp.gram.rmul(this.regularizationWeight))
              if (this.regularizationData !== null) {
                const prior = this.regularizationOp.adjoint(this.regularizationData)
                rightHandSide = rightHandSide.add(prior.mul(this.regularizationWeight))
              }
            }
            return [operator, rightHandSide, this.iterativeInitialValue(acquisitionModel, kdata.data, rightHandSide)]
        }),
      )
      const image = await cg(operator, rightHandSide, { initialValue, maxIterations: this.nIterations, tolerance: 0 })
      return IData.fromTensorAndKHeader(image, kdata.header)
    })
  }
}
