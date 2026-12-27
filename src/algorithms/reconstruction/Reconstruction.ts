import { CsmData } from '../../data/CsmData.ts'
import { DcfData } from '../../data/DcfData.ts'
import { IData } from '../../data/IData.ts'
import type { KData } from '../../data/KData.ts'
import type { KNoise } from '../../data/KNoise.ts'
import type { DensityCompensationOp } from '../../operators/DensityCompensationOp.ts'
import { FourierOp } from '../../operators/FourierOp.ts'
import type { LinearOperator } from '../../operators/LinearOperator.ts'
import type { SensitivityOp } from '../../operators/SensitivityOp.ts'
import { tidy, tidyAsync } from '../../tensor/index.ts'
import { prewhitenKspace } from '../prewhitenKspace.ts'

/**
 * Function that calculates coil sensitivity maps from coil images, e.g.
 * `(idata) => CsmData.fromIDataInati(idata)`. See `CsmData` for the available methods.
 */
export type CsmCalculation = (idata: IData) => CsmData | Promise<CsmData>

/** The default calculation of coil sensitivity maps, Walsh's method. */
export const csmWalsh: CsmCalculation = (idata) => CsmData.fromIDataWalsh(idata)

/**
 * Method that calculates the density compensation from a trajectory: `'voronoi'` uses `DcfData.fromTrajVoronoi`
 * and `'pipe'` uses `DcfData.fromTrajPipe`. `null`: no density compensation.
 */
export type DcfMethod = 'voronoi' | 'pipe' | null

/**
 * A reconstruction of images from k-space data.
 *
 * The base class holds the operators that the reconstructions share and the direct reconstruction. The
 * operators can be replaced or recalculated after the reconstruction was created.
 */
export abstract class Reconstruction {
  /** Density compensation operator `W`. `null`: no density compensation. */
  dcfOp: DensityCompensationOp | null = null
  /** Method used by `recalculateDcf` to calculate the density compensation from a trajectory. */
  dcfMethod: DcfMethod = 'voronoi'
  /** Coil sensitivity operator `S`. `null`: no coil combination, the images of each coil are reconstructed. */
  csmOp: SensitivityOp | null = null
  /** Noise measurement used for prewhitening. `null`: no prewhitening. */
  noise: KNoise | null = null
  /** Fourier operator `F`, from images `(*other, coils, z, y, x)` to k-space `(*other, coils, k2, k1, k0)`. */
  fourierOp!: LinearOperator

  /** Acquisition operator `A = F S`, or `F` without coil combination. */
  get acquisitionOp(): LinearOperator {
    return this.csmOp === null ? this.fourierOp : this.fourierOp.compose(this.csmOp)
  }

  /** K-space data prewhitened with `noise`, or `kdata` itself without noise. */
  protected prewhiten(kdata: KData): KData {
    return this.noise === null ? kdata : prewhitenKspace(kdata, this.noise)
  }

  /**
   * Apply the reconstruction.
   *
   * @param kdata - K-space data to reconstruct.
   * @returns The reconstructed image.
   */
  abstract forward(kdata: KData): Promise<IData>

  /**
   * Update the Fourier operator in place, e.g. for a new trajectory. Also recalculates the density compensation.
   *
   * @param kdata - K-space data that provide the trajectory and the reconstruction and encoding matrices.
   * @returns This reconstruction.
   */
  async recalculateFourierOp(kdata: KData): Promise<this> {
    this.fourierOp = await FourierOp.fromKData(kdata)
    return this.recalculateDcf(kdata)
  }

  /**
   * Update the density compensation in place with the method `dcfMethod`, e.g. for a new trajectory.
   *
   * @param kdata - K-space data that provide the trajectory and, for `'pipe'`, the encoding matrix.
   * @returns This reconstruction.
   */
  async recalculateDcf(kdata: KData): Promise<this> {
    const calculate = {
      voronoi: () => DcfData.fromTrajVoronoi(kdata.traj),
      pipe: () => DcfData.fromTrajPipe(kdata.traj, kdata.header.encodingMatrix),
    }
    if (this.dcfMethod === null) this.dcfOp = null
    else this.dcfOp = (await calculate[this.dcfMethod]()).asOperator()
    return this
  }

  /**
   * Update the coil sensitivity maps in place from k-space data.
   *
   * Performs a direct reconstruction without coil combination and estimates the coil sensitivity maps from the
   * result.
   *
   * @param kdata - K-space data used for the adjoint reconstruction, with density compensation if available.
   * @param csmCalculation - Function that calculates the maps from the coil images. Default: Walsh's method.
   * @param noise - Noise measurement for prewhitening. `null` uses the noise of the reconstruction, if set. `false`
   *   disables prewhitening even if the reconstruction has noise; use this if `kdata` is already prewhitened.
   * @returns This reconstruction.
   */
  async recalculateCsm(kdata: KData, csmCalculation: CsmCalculation = csmWalsh, noise: KNoise | false | null = null): Promise<this> {
    this.csmOp = await tidyAsync(async (own) => {
      const coilImages = own(await this.directReconstruction(kdata, { csm: false, noise }))
      return own(await csmCalculation(coilImages)).asOperator()
    })
    return this
  }

  /**
   * Direct reconstruction of the MR acquisition.
   *
   * The image is calculated as `S^H F^H W y` from the k-space data `y` with the coil sensitivity operator `S`, the
   * Fourier operator `F` and the density compensation operator `W`.
   *
   * @param kdata - K-space data.
   * @param options.csm - Coil sensitivity maps used for the coil combination, for prewhitened data in the
   *   prewhitened coil basis. `null` (default) uses `csmOp`. `false` performs no coil combination and returns the
   *   images of each coil.
   * @param options.noise - Noise measurement for prewhitening. `null` (default) uses the noise of the
   *   reconstruction. `false` performs no prewhitening.
   * @returns The image data, with a header created from the header of `kdata`.
   */
  directReconstruction(kdata: KData, options: { csm?: CsmData | false | null; noise?: KNoise | false | null } = {}): Promise<IData> {
    const { csm = null, noise = null } = options
    const image = tidy(() => {
      const noiseData = noise === null ? this.noise : noise
      if (noiseData) kdata = prewhitenKspace(kdata, noiseData)
      let operator = csm === null ? this.acquisitionOp : this.fourierOp
      if (csm) operator = operator.compose(csm.asOperator())
      if (this.dcfOp !== null) operator = this.dcfOp.compose(operator)
      return operator.adjoint(kdata.data)
    })
    return IData.fromTensorAndKHeader(image, kdata.header)
  }
}
