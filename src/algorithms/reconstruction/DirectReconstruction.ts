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
import { prewhitenTensor } from '../prewhitenKspace.ts'
import { csmWalsh, Reconstruction } from './Reconstruction.ts'
import type { CsmCalculation, DcfMethod } from './Reconstruction.ts'

/** Options of `DirectReconstruction.create`, shared by the reconstructions derived from it. */
export interface DirectReconstructionOptions {
  /**
   * K-space data from which the Fourier operator, the density compensation and the sensitivity maps are set up if
   * they are not given.
   */
  kdata?: KData
  /** Fourier operator used for the reconstruction. By default set up from `kdata`. */
  fourierOp?: LinearOperator
  /**
   * Sensitivity maps for the coil combination. With `null` no coil combination is carried out, i.e. the images of
   * each coil are returned. With a function, coil images are reconstructed with the adjoint of the Fourier
   * operator, including the density compensation, and the maps are calculated from them by the function; this
   * needs `kdata`. See `CsmData` for examples, e.g. `CsmData.fromIDataInati`. By default Walsh's method.
   */
  csm?: CsmCalculation | CsmData | SensitivityOp | null
  /**
   * Noise used for prewhitening of the data and of given sensitivity maps, which are in the coil basis of the data.
   * By default no prewhitening is performed.
   */
  noise?: KNoise
  /**
   * Density compensation. With `'voronoi'` or `'pipe'` it is calculated from the trajectory of `kdata` with that
   * method, see `DcfData`; with `null` there is none. The default is `'voronoi'` for the direct reconstruction and
   * `'pipe'` for the iterative reconstructions, which use it for the sensitivity maps and the starting value.
   */
  dcf?: DcfData | DensityCompensationOp | DcfMethod
}

/**
 * Direct reconstruction by the adjoint Fourier transform.
 *
 * A direct reconstruction uses the adjoint of the acquisition operator and a density compensation to obtain the
 * complex valued images from k-space data, see `Reconstruction.directReconstruction`. Unless `csm` is `null`, a
 * single coil-combined image is reconstructed.
 *
 * Instances are made with `await DirectReconstruction.create(options)`, because the setup reads the trajectory.
 * `O` are the options that `create` of a subclass takes.
 */
export class DirectReconstruction<O extends DirectReconstructionOptions = DirectReconstructionOptions> extends Reconstruction {
  /** Use `create`, which also sets up the operators. */
  protected constructor(_options: O) {
    super()
  }

  /**
   * Create the reconstruction and set up its Fourier operator, density compensation and sensitivity maps.
   *
   * Called on a subclass, it creates an instance of that subclass from the options of the subclass.
   *
   * @param options - See {@link DirectReconstructionOptions} and the options of the subclass.
   * @returns The reconstruction.
   * @throws If neither `kdata` nor `fourierOp` is given, or if the sensitivity maps are to be calculated but
   *   `kdata` is not given.
   */
  static async create<T extends DirectReconstruction<DirectReconstructionOptions>>(this: { prototype: T }, options: T extends DirectReconstruction<infer O> ? O : never): Promise<T> {
    const reconstruction = new (this as unknown as new (options: unknown) => T)(options)
    await reconstruction.setup(options)
    return reconstruction
  }

  /** Set up Fourier operator, density compensation, noise and sensitivity maps from the options. */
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
    if (csm === null) {
      this.csmOp = null
    } else if (csm instanceof CsmData || csm instanceof SensitivityOp) {
      const maps = csm instanceof CsmData ? csm.data : csm.csm
      this.csmOp = new SensitivityOp(this.noise === null ? maps : prewhitenTensor(maps, this.noise))
    } else {
      if (kdata === undefined) throw new Error('kdata needs to be defined to calculate the sensitivity maps.')
      await this.recalculateCsm(kdata, csm ?? csmWalsh)
    }
  }

  /**
   * Apply the reconstruction.
   *
   * @param kdata - K-space data to reconstruct.
   * @returns The reconstructed image.
   */
  forward(kdata: KData): Promise<IData> {
    return this.directReconstruction(kdata)
  }

  /**
   * Initial image for an iterative reconstruction.
   *
   * With a density compensation `W` this is the density compensated adjoint reconstruction `u = A^H W y`, scaled
   * by `<u, u> / <A^H W A u, u>` with inner products over each volume [FESSLER2010]. Without density compensation
   * it is zero.
   *
   * References:
   * - [FESSLER2010] Fessler JA, Noll DC: Iterative Reconstruction Methods for Non-Cartesian MRI.
   *   https://ece-classes.usc.edu/ee591/library/Fessler-Iterative%20Reconstruction.pdf
   *
   * @param acquisitionModel - Acquisition model `A`.
   * @param data - K-space data `y`.
   * @param rightHandSide - `A^H y`, if already computed. Only its shape and dtype are used.
   * @returns The initial image.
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
