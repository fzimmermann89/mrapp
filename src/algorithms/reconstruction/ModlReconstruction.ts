import { IData } from '../../data/IData.ts'
import type { KData } from '../../data/KData.ts'
import { ConjugateGradientDC } from '../../nn/dataConsistency/ConjugateGradientDC.ts'
import { cg } from '../optimizers/cg.ts'
import { step, tidyAsync } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import type { DirectReconstructionOptions } from './DirectReconstruction.ts'
import { NetworkReconstruction } from './PlugAndPlayReconstruction.ts'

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
  /**
   * Number of CG iterations on the normal equations without regularization that give the starting image. Default
   * 0, which starts from the adjoint reconstruction.
   */
  initialIterations?: number
  /** Maximum number of CG iterations of a data consistency step. Default 100. */
  cgMaxIterations?: number
  /** Tolerance of the CG residual relative to the norm of the right hand side. Default 1e-6. */
  cgTolerance?: number
}

/**
 * Unrolled reconstruction that alternates a learned network with a data consistency step, as MoDL.
 *
 * Starting from the adjoint reconstruction `x_0 = A^H y`, density compensated if a density compensation is
 * available, or from `initialIterations` CG iterations on `A^H A x = A^H y`, each iteration applies the network,
 * `z_k = D(x_k)`, and solves
 * `min_x ||A x - y||_2^2 + w ||x - z_k||_2^2` by conjugate gradient iterations with `ConjugateGradientDC`. `A` is
 * the acquisition model (coil sensitivities and Fourier operator) and `y` the data. Networks and weights come
 * from training with the Python package. Explicit sensitivity maps are given in the original coil basis and are
 * prewhitened with `noise`.
 *
 * Instances are made with `await ModlReconstruction.create(options)`.
 */
export class ModlReconstruction extends NetworkReconstruction<ModlReconstructionOptions> {
  /** The networks; iteration `k` uses the network `k` modulo their number. */
  network: ImageNetwork[]
  /** The data consistency steps; iteration `k` uses the step `k` modulo their number. */
  dataConsistency: ConjugateGradientDC[]
  /** Number of iterations. */
  nIterations: number
  /** Number of CG iterations that give the starting image. */
  initialIterations: number

  /** Use `create`, which also sets up the operators. */
  protected constructor(options: ModlReconstructionOptions) {
    super(options)
    const { network, regularizationWeight, cgMaxIterations, cgTolerance } = options
    this.network = [network].flat()
    this.dataConsistency = [regularizationWeight].flat().map((weight) => new ConjugateGradientDC(weight, { maxIterations: cgMaxIterations, tolerance: cgTolerance }))
    this.nIterations = options.nIterations ?? Math.max(this.network.length, this.dataConsistency.length)
    this.initialIterations = options.initialIterations ?? 0
  }

  /**
   * Apply the reconstruction.
   *
   * @param kdata - K-space data to reconstruct.
   * @returns The reconstructed image.
   */
  override forward(kdata: KData): Promise<IData> {
    return tidyAsync(async (own) => {
      // without a density compensation the adjoint reconstruction is also the right hand side
      let [gram, zeroFilled, image] = own(() => {
        const [data, acquisitionModel, initialValue] = this.start(kdata)
        return [acquisitionModel.gram, this.dcfOp === null ? initialValue : acquisitionModel.adjoint(data), initialValue.detach()]
      })
      if (this.initialIterations > 0) {
        const solved = await cg(gram, zeroFilled, { maxIterations: this.initialIterations })
        image = step([image], () => solved)
      }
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
