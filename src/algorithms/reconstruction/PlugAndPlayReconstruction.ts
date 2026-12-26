import { CsmData } from '../../data/CsmData.ts'
import { IData } from '../../data/IData.ts'
import type { KData } from '../../data/KData.ts'
import { IdentityOp } from '../../operators/LinearOperator.ts'
import type { LinearOperator } from '../../operators/LinearOperator.ts'
import { SensitivityOp } from '../../operators/SensitivityOp.ts'
import { tidyAsync } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { admmL2 } from '../optimizers/admm.ts'
import type { ADMML2Status } from '../optimizers/admm.ts'
import type { OptimizerCallback } from '../optimizers/OptimizerStatus.ts'
import { prewhitenKspace, prewhitenTensor } from '../prewhitenKspace.ts'
import { DirectReconstruction } from './DirectReconstruction.ts'
import type { DirectReconstructionOptions } from './DirectReconstruction.ts'
import type { DcfMethod } from './Reconstruction.ts'

/**
 * What the reconstructions with a network share: explicit sensitivity maps are given in the original coil basis
 * and are prewhitened with `noise`, and the iteration starts from the adjoint reconstruction.
 */
export abstract class NetworkReconstruction<O extends DirectReconstructionOptions> extends DirectReconstruction<O> {
  override dcfMethod: DcfMethod = 'pipe'
  protected override async setup(options: O): Promise<void> {
    await super.setup(options)
    const explicit = options.csm instanceof CsmData || options.csm instanceof SensitivityOp
    if (options.noise !== undefined && explicit) this.csmOp = new SensitivityOp(prewhitenTensor(this.csmOp!.csm, options.noise))
  }

  /** The prewhitened data, the acquisition model, and the adjoint reconstruction, density compensated if a density compensation is available. */
  protected start(kdata: KData): [data: Tensor, acquisitionModel: LinearOperator, initialValue: Tensor] {
    if (this.noise !== null) kdata = prewhitenKspace(kdata, this.noise)
    let acquisitionModel = this.fourierOp
    if (this.csmOp !== null) acquisitionModel = acquisitionModel.compose(this.csmOp)
    const initialData = this.dcfOp === null ? kdata.data : this.dcfOp.forward(kdata.data)
    return [kdata.data, acquisitionModel, acquisitionModel.adjoint(initialData)]
  }
}

export interface PlugAndPlayReconstructionOptions extends DirectReconstructionOptions {
  /** Image denoiser that keeps shape and dtype. It may return a promise, as a network does. */
  denoiser: (image: Tensor) => Tensor | Promise<Tensor>
  /** Positive inverse ADMM penalty, as in `admmL2`. */
  tau: number | Tensor
  /** Maximum number of ADMM iterations. Default 128. */
  maxIterations?: number
  /** Relative tolerance of the primal and dual residuals; zero disables stopping. Default 0. */
  tolerance?: number
  /** Maximum number of CG iterations per ADMM update. Default 128. */
  cgMaxIterations?: number
  /** Absolute tolerance of the CG residual. Default 1e-6. */
  cgTolerance?: number
  /** Called with the ADMM status after each iteration; returning `false` stops. */
  callback?: OptimizerCallback<ADMML2Status>
}

/**
 * Plug-and-play reconstruction with an image denoiser and a quadratic data consistency.
 *
 * Iterates `admmL2` with the denoiser in place of the proximal step and returns the data-consistent iterate. The
 * initial image is the adjoint reconstruction, density compensated if a density compensation is available, which
 * is its only use. Explicit sensitivity maps are given in the original coil basis and are prewhitened with
 * `noise`. An arbitrary denoiser need not define an objective or guarantee convergence.
 */
export class PlugAndPlayReconstruction extends NetworkReconstruction<PlugAndPlayReconstructionOptions> {
  denoiser: (image: Tensor) => Tensor | Promise<Tensor>
  tau: number | Tensor
  maxIterations: number
  tolerance: number
  cgMaxIterations: number
  cgTolerance: number
  callback?: OptimizerCallback<ADMML2Status>

  protected constructor(options: PlugAndPlayReconstructionOptions) {
    super(options)
    const { denoiser, tau, maxIterations = 128, tolerance = 0, cgMaxIterations = 128, cgTolerance = 1e-6, callback } = options
    this.denoiser = denoiser
    this.tau = tau
    this.maxIterations = maxIterations
    this.tolerance = tolerance
    this.cgMaxIterations = cgMaxIterations
    this.cgTolerance = cgTolerance
    this.callback = callback
  }

  /** Reconstruct `kdata`. */
  override forward(kdata: KData): Promise<IData> {
    return tidyAsync(async (own) => {
      const [data, acquisitionModel, initialValue] = own(() => this.start(kdata))
      const image = await admmL2((values) => Promise.all(values.map((image) => this.denoiser(image))), acquisitionModel, data, new IdentityOp(), initialValue, {
        tau: this.tau,
        maxIterations: this.maxIterations,
        tolerance: this.tolerance,
        stoppingCriterion: 'residual',
        cgMaxIterations: this.cgMaxIterations,
        cgTolerance: this.cgTolerance,
        callback: this.callback,
      })
      return IData.fromTensorAndKHeader(image, kdata.header)
    })
  }
}
