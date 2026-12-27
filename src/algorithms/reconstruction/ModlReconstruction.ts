import { IData } from '../../data/IData.ts'
import type { KData } from '../../data/KData.ts'
import { ConjugateGradientDC } from '../../nn/dataConsistency/ConjugateGradientDC.ts'
import { step, tidyAsync } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { DirectReconstruction } from './DirectReconstruction.ts'
import type { DirectReconstructionOptions } from './DirectReconstruction.ts'
import type { DcfMethod } from './Reconstruction.ts'

/**
 * A network that maps an image `(*other, coils, z, y, x)` to an image of the same shape and dtype, at once or as
 * a promise, e.g. the `forward` of an `nn.OnnxModel`.
 */
export type ImageNetwork = (image: Tensor) => Tensor | Promise<Tensor>

/** Options of `ModlReconstruction.create`. */
export interface ModlReconstructionOptions extends DirectReconstructionOptions {
  /** The network of all iterations, or one network per iteration. A shorter list is repeated cyclically. */
  network: ImageNetwork | ImageNetwork[]
  /**
   * Positive regularization weight `w` of the data consistency of all iterations, or one per iteration. A shorter
   * list is repeated cyclically.
   */
  regularizationWeight: number | number[]
  /** Number of iterations. By default the larger of the numbers of networks and weights, i.e. 1 for single ones. */
  nIterations?: number
  /** Image that the iterations start from. By default the adjoint reconstruction. */
  initialValue?: Tensor
  /** Maximum number of CG iterations of a data consistency step. Default 100. */
  cgMaxIterations?: number
  /** Tolerance of the CG residual relative to the norm of the right hand side. Default 1e-6. */
  cgTolerance?: number
}

/**
 * Unrolled reconstruction that alternates a learned network with a data consistency step, as MoDL.
 *
 * Starting from the adjoint reconstruction `x_0 = A^H y`, density compensated if a density compensation is
 * available, or from `initialValue`, each iteration applies the network, `z_k = D(x_k)`, and solves
 * `min_x ||A x - y||_2^2 + w ||x - z_k||_2^2` by conjugate gradient iterations with `ConjugateGradientDC`. `A` is
 * the acquisition model (coil sensitivities and Fourier operator) and `y` the data. Networks and weights come
 * from training with the Python package. Explicit sensitivity maps are given in the original coil basis and are
 * prewhitened with `noise`.
 *
 * Instances are made with `await ModlReconstruction.create(options)`.
 */
export class ModlReconstruction extends DirectReconstruction<ModlReconstructionOptions> {
  /** The default density compensation of the iterative reconstructions is Pipe's method. */
  override dcfMethod: DcfMethod = 'pipe'
  /** The networks; iteration `k` uses the network `k` modulo their number. */
  network: ImageNetwork[]
  /** The data consistency steps; iteration `k` uses the step `k` modulo their number. */
  dataConsistency: ConjugateGradientDC[]
  /** Number of iterations. */
  nIterations: number
  /** Image that the iterations start from, instead of the adjoint reconstruction. */
  initialValue?: Tensor

  /** Use `create`, which also sets up the operators. */
  protected constructor(options: ModlReconstructionOptions) {
    super(options)
    const { network, regularizationWeight, cgMaxIterations, cgTolerance } = options
    this.network = [network].flat()
    this.dataConsistency = [regularizationWeight].flat().map((weight) => new ConjugateGradientDC(weight, { maxIterations: cgMaxIterations, tolerance: cgTolerance }))
    this.nIterations = options.nIterations ?? Math.max(this.network.length, this.dataConsistency.length)
    this.initialValue = options.initialValue
  }

  /**
   * Apply the reconstruction.
   *
   * @param kdata - K-space data to reconstruct.
   * @returns The reconstructed image.
   */
  override forward(kdata: KData): Promise<IData> {
    return tidyAsync(async (own) => {
      const { gram, zeroFilled, start } = own(() => {
        const { data } = this.prewhiten(kdata)
        const acquisitionModel = this.acquisitionOp
        const start = this.initialValue?.detach() ?? acquisitionModel.adjoint(this.dcfOp?.forward(data) ?? data)
        return { gram: acquisitionModel.gram, zeroFilled: acquisitionModel.adjoint(data), start }
      })
      let image = start.detach()
      for (let k = 0; k < this.nIterations; k++) {
        const denoised = await this.network[k % this.network.length](image)
        const next = await this.dataConsistency[k % this.dataConsistency.length].solve(denoised, zeroFilled, gram)
        // only the current estimate is kept
        image = step([image, denoised], () => next)
      }
      return IData.fromTensorAndKHeader(own(image), kdata.header)
    })
  }
}
