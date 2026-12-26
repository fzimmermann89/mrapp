import { IData } from '../../data/IData.ts'
import type { KData } from '../../data/KData.ts'
import { IdentityOp } from '../../operators/LinearOperator.ts'
import type { LinearOperator } from '../../operators/LinearOperator.ts'
import { Tensor, item, tensor, tidyAsync } from '../../tensor/index.ts'
import { cg } from '../optimizers/cg.ts'
import { prewhitenKspace } from '../prewhitenKspace.ts'
import { DirectReconstruction } from './DirectReconstruction.ts'
import type { DirectReconstructionOptions } from './DirectReconstruction.ts'
import type { DcfMethod } from './Reconstruction.ts'

export interface RegularizedIterativeSENSEReconstructionOptions extends DirectReconstructionOptions {
  /** Number of CG iterations. Default 5. */
  nIterations?: number
  /** Regularization target with the shape of `B x`; a scalar is broadcast. Without it the target is zero. */
  regularizationData?: number | Tensor
  /** Strength of the regularization. Default 0. */
  regularizationWeight?: number | Tensor
  /** Linear operator `B` applied to the image in the regularization term. By default the identity. */
  regularizationOp?: LinearOperator
}

/**
 * Regularized iterative SENSE reconstruction.
 *
 * Solves `min_x ||A x - y||_2^2 + l ||B x - x_reg||_2^2` with the acquisition model `A` (coil sensitivities and
 * Fourier operator), the data `y`, the regularization weight `l`, operator `B` and target `x_reg`, by conjugate
 * gradient iterations on `(A^H A + l B^H B) x = A^H y + l B^H x_reg`. A zero weight gives the unregularized
 * iterative SENSE reconstruction. The density compensation is only used for the sensitivity maps and
 * the starting value, the scaled direct reconstruction.
 */
export class RegularizedIterativeSENSEReconstruction extends DirectReconstruction<RegularizedIterativeSENSEReconstructionOptions> {
  override dcfMethod: DcfMethod = 'pipe'
  nIterations: number
  regularizationData: Tensor | null
  regularizationWeight: Tensor
  regularizationOp: LinearOperator

  protected constructor(options: RegularizedIterativeSENSEReconstructionOptions) {
    super(options)
    const { nIterations = 5, regularizationData, regularizationWeight = 0, regularizationOp } = options
    this.nIterations = nIterations
    this.regularizationData = regularizationData === undefined ? null : tensor(regularizationData)
    this.regularizationWeight = tensor(regularizationWeight)
    this.regularizationOp = regularizationOp ?? new IdentityOp()
  }

  /** Reconstruct `kdata`. */
  override forward(kdata: KData): Promise<IData> {
    return tidyAsync(async (own) => {
      const regularized = !(await item(() => this.regularizationWeight.eq(0).all()))
      const [operator, rightHandSide, initialValue] = own(() => {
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
      })
      const image = await cg(operator, rightHandSide, { initialValue, maxIterations: this.nIterations, tolerance: 0 })
      return IData.fromTensorAndKHeader(image, kdata.header)
    })
  }
}
