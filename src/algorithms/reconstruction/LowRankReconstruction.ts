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

export interface LowRankReconstructionOptions extends DirectReconstructionOptions {
  /** Positive or negative image dimension that indexes frames, contrasts or echoes. */
  seriesDim: number
  /**
   * Nonnegative multiplier of the sum of nuclear norms. Each patch counts once, without normalization by matrix
   * size or overlap.
   */
  regularizationWeight: number
  /** `(y, x)` for patches in independent planes or `(z, y, x)` for volumes. Without it the matrices are global. */
  patchSize?: readonly number[]
  /** Steps between patches, at most the patch size. By default the patches are disjoint. */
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
 * PDHG minimizes `1/2 ||A x - y||_2^2 + l sum_p ||M_p x||_*`. Each matrix has one row per voxel and one column
 * per entry of the series. For images `(*other, coils, z, y, x)`, one of the `other` dimensions is the series;
 * the remaining ones and uncombined coils are independent. Global matrices span the volume; patches are taken
 * after a centered zero padding that just covers every voxel.
 *
 * Explicit sensitivity maps are given in the original coil basis and are prewhitened with `noise`. The density
 * compensation is only used for the starting value and the estimation of the maps; without it PDHG starts
 * from zeros.
 */
export class LowRankReconstruction extends DirectReconstruction<LowRankReconstructionOptions> {
  override dcfMethod: DcfMethod = 'pipe'
  seriesDim: number
  regularizationWeight: number
  patchSize: readonly number[] | null
  stride: readonly number[] | null
  maxIterations: number
  tolerance: number
  callback?: OptimizerCallback<PDHGStatus>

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

  protected override async setup(options: LowRankReconstructionOptions): Promise<void> {
    await super.setup(options)
    const explicit = options.csm instanceof CsmData || options.csm instanceof SensitivityOp
    if (options.noise !== undefined && explicit) this.csmOp = new SensitivityOp(prewhitenTensor(this.csmOp!.csm, options.noise))
  }

  /** The operator that forms one Casorati matrix per volume or patch of images with shape `shape`. */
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

  /** Reconstruct the series `kdata`. The order of the dimensions is kept. */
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
