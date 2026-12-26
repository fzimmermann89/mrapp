import { CsmData } from '../../data/CsmData.ts'
import { DcfData } from '../../data/DcfData.ts'
import type { IData } from '../../data/IData.ts'
import type { KData } from '../../data/KData.ts'
import type { KNoise } from '../../data/KNoise.ts'
import { DensityCompensationOp } from '../../operators/DensityCompensationOp.ts'
import { FourierOp } from '../../operators/FourierOp.ts'
import type { LinearOperator } from '../../operators/LinearOperator.ts'
import { SensitivityOp } from '../../operators/SensitivityOp.ts'
import { where, zeros } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { csmWalsh, Reconstruction } from './Reconstruction.ts'
import type { CsmCalculation, DcfMethod } from './Reconstruction.ts'

export interface DirectReconstructionOptions {
  /** Data from which the Fourier operator, the density compensation and the sensitivity maps are set up if they are not given. */
  kdata?: KData
  /** Fourier operator. By default set up from `kdata`. */
  fourierOp?: LinearOperator
  /**
   * Sensitivity maps for the coil combination, or a function that calculates them from the coil images of a
   * direct reconstruction of `kdata`. `null` returns the images of each coil. By default Walsh's method.
   */
  csm?: CsmCalculation | CsmData | SensitivityOp | null
  /** Noise used for prewhitening. */
  noise?: KNoise
  /**
   * Density compensation. With `'voronoi'` or `'pipe'` it is calculated from the trajectory of `kdata` with that
   * method, see `DcfData`; with `null` there is none. The default is `'voronoi'` for the direct reconstruction and
   * `'pipe'` for the iterative reconstructions, which use it for the sensitivity maps and the starting value.
   */
  dcf?: DcfData | DensityCompensationOp | DcfMethod
}

/**
 * Direct reconstruction by the density compensated adjoint of the acquisition operator.
 *
 * `O` are the options that `create` of a subclass takes.
 */
export class DirectReconstruction<O extends DirectReconstructionOptions = DirectReconstructionOptions> extends Reconstruction {
  protected constructor(_options: O) {
    super()
  }

  /**
   * Create the reconstruction and set up its Fourier operator, density compensation and sensitivity maps.
   *
   * Throws if neither `kdata` nor `fourierOp` are given, or if the maps are to be calculated without `kdata`.
   */
  static async create<T extends DirectReconstruction<DirectReconstructionOptions>>(this: { prototype: T }, options: T extends DirectReconstruction<infer O> ? O : never): Promise<T> {
    const reconstruction = new (this as unknown as new (options: unknown) => T)(options)
    await reconstruction.setup(options)
    return reconstruction
  }

  /** Set up the operators. */
  protected async setup(options: O): Promise<void> {
    const { kdata, fourierOp, csm, noise, dcf } = options
    if (fourierOp === undefined) {
      if (kdata === undefined) throw new Error('Either kdata or fourierOp needs to be defined.')
      this.fourierOp = await FourierOp.fromKData(kdata)
    } else {
      this.fourierOp = fourierOp
    }
    if (dcf instanceof DcfData) this.dcfOp = dcf.asOperator()
    else if (dcf instanceof DensityCompensationOp) this.dcfOp = dcf
    else {
      if (dcf !== undefined) this.dcfMethod = dcf
      if (kdata !== undefined) await this.recalculateDcf(kdata)
    }
    this.noise = noise ?? null
    if (csm === null || csm instanceof SensitivityOp) {
      this.csmOp = csm
    } else if (csm instanceof CsmData) {
      this.csmOp = csm.asOperator()
    } else {
      if (kdata === undefined) throw new Error('kdata needs to be defined to calculate the sensitivity maps.')
      await this.recalculateCsm(kdata, csm ?? csmWalsh)
    }
  }

  /** The direct reconstruction of `kdata`. */
  forward(kdata: KData): Promise<IData> {
    return this.directReconstruction(kdata)
  }

  /**
   * Initial image for an iterative reconstruction: the density compensated adjoint reconstruction `u`, scaled
   * by `<u, u> / <A^H W A u, u>`, or zeros if there is no density compensation.
   */
  protected iterativeInitialValue(acquisitionModel: LinearOperator, data: Tensor, rightHandSide?: Tensor): Tensor {
    if (this.dcfOp === null) {
      const image = rightHandSide ?? acquisitionModel.adjoint(data)
      return zeros(image.shape, image.dtype)
    }
    const weightedAdjoint = acquisitionModel.H.compose(this.dcfOp)
    const u = weightedAdjoint.forward(data)
    const v = weightedAdjoint.forward(acquisitionModel.forward(u))
    const numerator = u.vdot(u, [-3, -2, -1], true).real()
    const denominator = v.vdot(u, [-3, -2, -1], true).real()
    const valid = denominator.gt(0)
    return where(valid, numerator.div(where(valid, denominator, 1)), 0).mul(u)
  }
}
