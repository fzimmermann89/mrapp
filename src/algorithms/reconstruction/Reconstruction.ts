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

/** Calculation of coil sensitivity maps from coil images, e.g. `(idata) => CsmData.fromIDataInati(idata)`. */
export type CsmCalculation = (idata: IData) => CsmData | Promise<CsmData>

/** The default calculation of coil sensitivity maps, Walsh's method. */
export const csmWalsh: CsmCalculation = (idata) => CsmData.fromIDataWalsh(idata)

/** Method that calculates the density compensation from a trajectory, see `DcfData`. `null`: no compensation. */
export type DcfMethod = 'voronoi' | 'pipe' | null

/** A reconstruction of images from k-space data. */
export abstract class Reconstruction {
  /** Density compensation operator. */
  dcfOp: DensityCompensationOp | null = null
  /** Method used to calculate the density compensation from a trajectory. */
  dcfMethod: DcfMethod = 'voronoi'
  /** Coil sensitivity operator. */
  csmOp: SensitivityOp | null = null
  /** Noise data used for prewhitening. */
  noise: KNoise | null = null
  /** Fourier operator. */
  fourierOp!: LinearOperator

  /** Apply the reconstruction. */
  abstract forward(kdata: KData): Promise<IData>

  /** Update the Fourier operator and the density compensation, e.g. for the new trajectory of `kdata`. */
  async recalculateFourierOp(kdata: KData): Promise<this> {
    this.fourierOp = await FourierOp.fromKData(kdata)
    return this.recalculateDcf(kdata)
  }

  /** Update the density compensation with the method `dcfMethod`, e.g. for the new trajectory of `kdata`. */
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
   * Update the coil sensitivity maps from a direct reconstruction of `kdata` without coil combination.
   *
   * `noise` is used for prewhitening; `null` uses the noise of the reconstruction and `false` disables
   * prewhitening, e.g. for data that are already prewhitened.
   */
  async recalculateCsm(kdata: KData, csmCalculation: CsmCalculation = csmWalsh, noise: KNoise | false | null = null): Promise<this> {
    this.csmOp = await tidyAsync(async (own) => {
      const coilImages = own(await this.directReconstruction(kdata, { csm: false, noise }))
      return own(await csmCalculation(coilImages)).asOperator()
    })
    return this
  }

  /**
   * Direct reconstruction `S^H F^H W` with the coil sensitivity operator `S`, the Fourier operator `F` and the
   * density compensation `W`.
   *
   * `csm` are the maps for the coil combination; `null` uses those of the reconstruction and `false` returns
   * the coil images. `noise` is used for prewhitening; `null` uses the noise of the reconstruction and `false`
   * disables prewhitening.
   */
  directReconstruction(kdata: KData, options: { csm?: CsmData | false | null; noise?: KNoise | false | null } = {}): Promise<IData> {
    const { csm = null, noise = null } = options
    const image = tidy(() => {
      const noiseData = noise === null ? this.noise : noise
      if (noiseData) kdata = prewhitenKspace(kdata, noiseData)
      let operator = this.fourierOp
      if (csm === null && this.csmOp !== null) operator = operator.compose(this.csmOp)
      if (csm) operator = operator.compose(csm.asOperator())
      if (this.dcfOp !== null) operator = this.dcfOp.compose(operator)
      return operator.adjoint(kdata.data)
    })
    return IData.fromTensorAndKHeader(image, kdata.header)
  }
}
