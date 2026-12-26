import { CsmData } from '../../data/CsmData.ts'
import { IData } from '../../data/IData.ts'
import type { KData } from '../../data/KData.ts'
import { CasoratiOp } from '../../operators/CasoratiOp.ts'
import { L2NormSquared } from '../../operators/functionals/L2NormSquared.ts'
import { NuclearNorm } from '../../operators/functionals/NuclearNorm.ts'
import type { LinearOperator } from '../../operators/LinearOperator.ts'
import { PatchOp } from '../../operators/PatchOp.ts'
import { SensitivityOp } from '../../operators/SensitivityOp.ts'
import { ZeroPadOp } from '../../operators/ZeroPadOp.ts'
import { tidyAsync } from '../../tensor/index.ts'
import type { Shape } from '../../tensor/index.ts'
import { normalizeIndex } from '../../utils/reshape.ts'
import { pdhg } from '../optimizers/pdhg.ts'
import type { PDHGStatus } from '../optimizers/pdhg.ts'
import type { OptimizerCallback } from '../optimizers/OptimizerStatus.ts'
import { prewhitenKspace, prewhitenTensor } from '../prewhitenKspace.ts'
import { DirectReconstruction } from './DirectReconstruction.ts'
import type { DirectReconstructionOptions } from './DirectReconstruction.ts'
import type { DcfMethod } from './Reconstruction.ts'

/**
 * Options of `LowRankReconstruction.create`.
 *
 * Of the inherited options, `noise` prewhitens the data and explicit sensitivity maps, which are given in the
 * original coil basis, and `dcf` is only used for the scaled initial reconstruction and the estimation of the
 * sensitivity maps.
 */
export interface LowRankReconstructionOptions extends DirectReconstructionOptions {
  /** Dimension of the image that indexes frames, contrasts or echoes. Negative values count from the end. */
  seriesDim: number
  /**
   * Nonnegative multiplier `lambda` of the sum of nuclear norms. Each patch counts once, without normalization by
   * matrix size or overlap. Smaller strides can require smaller weights.
   */
  regularizationWeight: number
  /**
   * `(y, x)` for patches in independent planes or `(z, y, x)` for volumes. Without it the matrices are global. A
   * centered zero padding extends the image just enough to cover every voxel.
   */
  patchSize?: readonly number[]
  /** Spatial steps between patches, at most the patch size. By default the patches are disjoint. */
  stride?: readonly number[]
  /** Maximum number of PDHG iterations. Default 100. */
  maxIterations?: number
  /** Relative change of the image for early stopping; zero disables the check. Default 0. */
  tolerance?: number
  /** Called with the PDHG status after each iteration; returning `false` stops. */
  callback?: OptimizerCallback<PDHGStatus>
}

/**
 * Reconstruction of an image series with global or locally low-rank regularization.
 *
 * PDHG minimizes `1/2 ||A x - y||_2^2 + lambda sum_p ||M_p x||_*` with the acquisition model `A`, the data `y` and
 * the nuclear norm `||.||_*` of the matrices `M_p x`. Each matrix has one row per spatial voxel and one column per
 * entry of the series. For images `(*other, coils, z, y, x)`, one of the leading `other` dimensions is the series;
 * all remaining leading dimensions (including slices) and uncombined coils are independent. Global matrices span
 * the full volume; patches are taken after a centered zero padding that just covers every voxel.
 *
 * With 8 by 8 patches and a stride of 4, each interior voxel participates in four matrices. For data of shape
 * `(time, slice, coils, 1, y, x)` and `seriesDim: 0`, each slice is reconstructed independently.
 *
 * Explicit sensitivity maps are given in the original coil basis and are prewhitened with `noise`. The density
 * compensation is only used for the starting value and the estimation of the maps; without it PDHG starts
 * from zeros.
 *
 * Instances are made with `await LowRankReconstruction.create(options)`.
 */
export class LowRankReconstruction extends DirectReconstruction<LowRankReconstructionOptions> {
  /** The default density compensation of the iterative reconstructions is Pipe's method. */
  override dcfMethod: DcfMethod = 'pipe'
  /** Dimension of the image that indexes the series. */
  seriesDim: number
  /** Multiplier `lambda` of the sum of nuclear norms. */
  regularizationWeight: number
  /** Size of the patches, `(y, x)` or `(z, y, x)`; `null` for global matrices. */
  patchSize: readonly number[] | null
  /** Steps between patches; `null` for global matrices. */
  stride: readonly number[] | null
  /** Maximum number of PDHG iterations. */
  maxIterations: number
  /** Relative change of the image for early stopping; zero disables the check. */
  tolerance: number
  /** Called with the PDHG status after each iteration. */
  callback?: OptimizerCallback<PDHGStatus>

  /**
   * Use `create`, which also sets up the operators.
   *
   * @throws If the weight is negative or not finite, or patch size and stride are invalid.
   */
  protected constructor(options: LowRankReconstructionOptions) {
    super(options)
    const { seriesDim, regularizationWeight, patchSize, maxIterations = 100, tolerance = 0, callback } = options
    let stride = options.stride
    if (!Number.isFinite(regularizationWeight) || regularizationWeight < 0) throw new Error('regularizationWeight must be finite and nonnegative')
    if (patchSize === undefined && stride !== undefined) throw new Error('stride requires patchSize')
    if (patchSize !== undefined) {
      if (![2, 3].includes(patchSize.length) || patchSize.some((p) => p <= 0)) throw new Error('patchSize must contain two or three positive sizes')
      stride ??= patchSize
      if (stride.length !== patchSize.length || stride.some((s, k) => s <= 0 || s > patchSize[k])) {
        throw new Error('stride must have one positive step per patch dimension, at most the patch size')
      }
    }
    this.seriesDim = seriesDim
    this.regularizationWeight = regularizationWeight
    this.patchSize = patchSize ?? null
    this.stride = stride ?? null
    this.maxIterations = maxIterations
    this.tolerance = tolerance
    this.callback = callback
  }

  /** Set up the operators and prewhiten explicit sensitivity maps with the noise. */
  protected override async setup(options: LowRankReconstructionOptions): Promise<void> {
    await super.setup(options)
    const explicit = options.csm instanceof CsmData || options.csm instanceof SensitivityOp
    if (options.noise !== undefined && explicit) this.csmOp = new SensitivityOp(prewhitenTensor(this.csmOp!.csm, options.noise))
  }

  /**
   * The operator `M` that forms one Casorati matrix per volume or patch.
   *
   * @param shape - Shape of the images, `(*other, coils, z, y, x)`.
   * @returns Operator from the images to the matrices.
   * @throws If `seriesDim` is not one of the `other` dimensions.
   */
  protected regularizationOperator(shape: Shape): LinearOperator {
    const seriesDim = normalizeIndex(shape.length, this.seriesDim)
    if (seriesDim >= shape.length - 4) throw new Error('seriesDim must precede the coil and spatial dimensions')
    if (this.patchSize === null) return new CasoratiOp(seriesDim, shape.slice(-3))
    const [size, stride] = [this.patchSize, this.stride!]
    const dim = size.map((_, k) => k - size.length)
    const original = shape.slice(-size.length)
    const padded = original.map((n, k) => size[k] + Math.max(0, Math.ceil((n - size[k]) / stride[k])) * stride[k])
    const patches = new PatchOp(dim, size, { stride, domainSize: padded })
    // PatchOp prepends a patch index to the image dimensions
    return new CasoratiOp(seriesDim + 1, size).compose(patches).compose(new ZeroPadOp(dim, original, padded))
  }

  /**
   * Reconstruct the series. The order of the dimensions is kept.
   *
   * @param kdata - K-space data to reconstruct.
   * @returns The reconstructed image series.
   */
  override forward(kdata: KData): Promise<IData> {
    return tidyAsync(async (own) => {
      const { initial, functional, operator } = own(() => {
        if (this.noise !== null) kdata = prewhitenKspace(kdata, this.noise)
        let acquisition = this.fourierOp
        if (this.csmOp !== null) acquisition = acquisition.compose(this.csmOp)
        const initial = this.iterativeInitialValue(acquisition, kdata.data)
        const fidelity = new L2NormSquared({ target: kdata.data }).rmul(0.5)
        const penalty = new NuclearNorm({ weight: this.regularizationWeight })
        return { initial, functional: fidelity.hstack(penalty), operator: acquisition.vstack(this.regularizationOperator(initial.shape)) }
      })
      const [image] = await pdhg(functional, null, operator, [initial], {
        maxIterations: this.maxIterations,
        tolerance: this.tolerance,
        callback: this.callback,
      })
      return IData.fromTensorAndKHeader(image, kdata.header)
    })
  }
}
