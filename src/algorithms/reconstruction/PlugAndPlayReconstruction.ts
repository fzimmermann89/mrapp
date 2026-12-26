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
  /** The default density compensation of the iterative reconstructions is Pipe's method. */
  override dcfMethod: DcfMethod = 'pipe'
  /** Set up the operators and prewhiten explicit sensitivity maps with the noise. */
  protected override async setup(options: O): Promise<void> {
    await super.setup(options)
    const explicit = options.csm instanceof CsmData || options.csm instanceof SensitivityOp
    if (options.noise !== undefined && explicit) this.csmOp = new SensitivityOp(prewhitenTensor(this.csmOp!.csm, options.noise))
  }

  /**
   * What an iteration starts from.
   *
   * @param kdata - K-space data to reconstruct.
   * @returns The prewhitened data, the acquisition model (Fourier operator and coil sensitivities), and the adjoint
   *   reconstruction, density compensated if a density compensation is available.
   */
  protected start(kdata: KData): [data: Tensor, acquisitionModel: LinearOperator, initialValue: Tensor] {
    if (this.noise !== null) kdata = prewhitenKspace(kdata, this.noise)
    let acquisitionModel = this.fourierOp
    if (this.csmOp !== null) acquisitionModel = acquisitionModel.compose(this.csmOp)
    const initialData = this.dcfOp === null ? kdata.data : this.dcfOp.forward(kdata.data)
    return [kdata.data, acquisitionModel, acquisitionModel.adjoint(initialData)]
  }
}

/**
 * Options of `PlugAndPlayReconstruction.create`.
 *
 * Of the inherited options, `noise` prewhitens the data and explicit sensitivity maps, which are given in the
 * original coil basis, and `dcf` is only used for the initial adjoint reconstruction and the estimation of the
 * sensitivity maps.
 */
export interface PlugAndPlayReconstructionOptions extends DirectReconstructionOptions {
  /** Image denoiser that keeps shape and dtype. It may return a promise, as a network does. */
  denoiser: (image: Tensor) => Tensor | Promise<Tensor>
  /** Positive finite scalar inverse ADMM penalty, as in `admmL2`. A penalty `rho` corresponds to `tau = 1 / rho`. */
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
 * Iterates `admmL2` for `1/2 ||A x - y||_2^2` with the split `z = x` and the denoiser in place of the proximal
 * step, and returns the data-consistent iterate `x`. The initial image is the adjoint reconstruction, density
 * compensated if a density compensation is available, without an additional normalization; choose the strength
 * of the denoiser for the complex image convention and intensity scale of the reconstruction. Explicit
 * sensitivity maps are given in the original coil basis and are prewhitened with `noise`. An arbitrary denoiser
 * need not define a regularization objective or guarantee convergence.
 *
 * Instances are made with `await PlugAndPlayReconstruction.create(options)`.
 */
export class PlugAndPlayReconstruction extends NetworkReconstruction<PlugAndPlayReconstructionOptions> {
  /** Image denoiser that keeps shape and dtype. */
  denoiser: (image: Tensor) => Tensor | Promise<Tensor>
  /** Inverse ADMM penalty. */
  tau: number | Tensor
  /** Maximum number of ADMM iterations. */
  maxIterations: number
  /** Relative tolerance of the primal and dual residuals; zero disables stopping. */
  tolerance: number
  /** Maximum number of CG iterations per ADMM update. */
  cgMaxIterations: number
  /** Absolute tolerance of the CG residual. */
  cgTolerance: number
  /** Called with the ADMM status after each iteration. */
  callback?: OptimizerCallback<ADMML2Status>

  /** Use `create`, which also sets up the operators. */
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

  /**
   * Apply the reconstruction.
   *
   * @param kdata - K-space data to reconstruct.
   * @returns The data-consistent iterate as image.
   */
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
