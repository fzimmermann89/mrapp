import { espirit } from '../algorithms/csm/espirit.ts'
import type { EspiritOptions } from '../algorithms/csm/espirit.ts'
import { inati } from '../algorithms/csm/inati.ts'
import { walsh } from '../algorithms/csm/walsh.ts'
import { SensitivityOp } from '../operators/SensitivityOp.ts'
import { stack, tidy } from '../tensor/index.ts'
import type { Shape, Tensor } from '../tensor/index.ts'
import { applyLowres } from '../utils/interpolate.ts'
import { padOrCrop } from '../utils/padOrCrop.ts'
import { vectorNorm } from '../utils/vectorNorm.ts'
import { registerMr2 } from './Dataclass.ts'
import { IData } from './IData.ts'
import { IHeader } from './IHeader.ts'
import type { KData } from './KData.ts'
import type { KNoise } from './KNoise.ts'
import { SpatialDimension } from './SpatialDimension.ts'

/** The size (z, y, x) for downsampling: `downsampledSize`, but not larger than the last three dimensions of the data. */
export function getDownsampledSize(dataSize: Shape, downsampledSize?: number | SpatialDimension<number>): [number, number, number] {
  const size = dataSize.slice(-3) as [number, number, number]
  if (downsampledSize === undefined) return size
  const wanted = typeof downsampledSize === 'number' ? new SpatialDimension(downsampledSize, downsampledSize, downsampledSize) : downsampledSize
  return [Math.min(wanted.z, size[0]), Math.min(wanted.y, size[1]), Math.min(wanted.x, size[2])]
}

export interface CsmFromImageOptions {
  /** Width of the smoothing filter. Default 5. */
  smoothingWidth?: number | SpatialDimension<number>
  /**
   * The images are downsampled to this size before the maps are calculated, and the maps are upsampled to the
   * original size. Without it there is no downsampling.
   */
  downsampledSize?: number | SpatialDimension<number>
}

export interface CsmWalshOptions extends CsmFromImageOptions {
  /** Resolve the global phase ambiguity with the phase alignment of the Inati method. Default true. */
  alignPhase?: boolean
}

export interface CsmInatiOptions extends CsmFromImageOptions {
  /** Number of iterations that refine the combined image and the maps. Default 10. */
  nIterations?: number
}

/** Coil images of a direct reconstruction, after prewhitening with `noise`. */
async function coilImages(kdata: KData, noise?: KNoise): Promise<IData> {
  // imported here as in Python: the reconstructions extend a class of a module that imports this one
  const { DirectReconstruction } = await import('../algorithms/reconstruction/DirectReconstruction.ts')
  return (await DirectReconstruction.create({ kdata, csm: null, noise })).forward(kdata)
}

/** Coil sensitivity maps with shape `(*other, coils, z, y, x)`. */
export class CsmData extends IData {
  /**
   * ESPIRiT sensitivity estimation from acquisition or separate calibration data.
   *
   * The calibration region is prepared with `KData.acs` (`calibrationSize` requests its widths), the maps are
   * estimated on the encoded image grid, see `espirit`, and cropped to the reconstruction grid. Cartesian data
   * may be undersampled outside the calibration region; non-Cartesian data are gridded approximately.
   */
  static async fromKDataEspirit(acs: KData, options: EspiritOptions & { calibrationSize?: number | SpatialDimension<number> } = {}): Promise<CsmData> {
    const { calibrationSize, ...espiritOptions } = options
    const { encodingMatrix, reconMatrix, encodingFov, reconFov } = acs.header
    // the Fourier operator uses the voxel spacing of the encoding grid and a centered crop of the image
    const mismatch = reconFov.zyx.some((actual, d) => {
      const expected = encodingFov.zyx[d] * (reconMatrix.zyx[d] / encodingMatrix.zyx[d])
      return Math.abs(actual - expected) > 1e-6 * Math.max(Math.abs(actual), Math.abs(expected), 1e-12)
    })
    if (mismatch || reconMatrix.zyx.some((n, d) => n > encodingMatrix.zyx[d])) {
      throw new Error('ESPIRiT requires reconstruction geometry matching a crop of the encoded image grid.')
    }
    const kspaceData = await acs.acs(calibrationSize)
    const kernelWidth = espiritOptions.kernelWidth ?? 6
    if (kspaceData.shape.slice(-3).some((n, d) => n < kernelWidth && encodingMatrix.zyx[d] > 1)) {
      throw new Error('The ACS region must be at least kernelWidth along each active encoding axis.')
    }
    const csmData = tidy(() => {
      const batches = kspaceData.reshape([-1, ...kspaceData.shape.slice(-4)]).unbind(0)
      const maps = stack(batches.map((coilKSpace) => espirit(coilKSpace, encodingMatrix, espiritOptions)))
      return padOrCrop(maps.reshape([...kspaceData.shape.slice(0, -3), ...encodingMatrix.zyx]), reconMatrix.zyx)
    })
    kspaceData.dispose()
    return new this(csmData, await IHeader.fromKHeader(acs.header))
  }

  /** Maps from k-space data using Walsh's method on the coil images of a direct reconstruction, prewhitened with `noise`. See `walsh`. */
  static async fromKDataWalsh(kdata: KData, options: CsmWalshOptions & { noise?: KNoise } = {}): Promise<CsmData> {
    return this.fromIDataWalsh(await coilImages(kdata, options.noise), options)
  }

  /** Maps from the images of each coil using Walsh's method. See `walsh`. */
  static fromIDataWalsh(idata: IData, options: CsmWalshOptions = {}): CsmData {
    const { smoothingWidth = 5, alignPhase = true, downsampledSize } = options
    return this.fromLowres(idata, (x) => walsh(x, smoothingWidth, { alignPhase }), downsampledSize)
  }

  /** Maps from k-space data using the iterative Inati method on the coil images of a direct reconstruction, prewhitened with `noise`. See `inati`. */
  static async fromKDataInati(kdata: KData, options: CsmInatiOptions & { noise?: KNoise } = {}): Promise<CsmData> {
    return this.fromIDataInati(await coilImages(kdata, options.noise), options)
  }

  /** Maps from the images of each coil using the iterative Inati method. See `inati`. */
  static fromIDataInati(idata: IData, options: CsmInatiOptions = {}): CsmData {
    const { smoothingWidth = 5, nIterations = 10, downsampledSize } = options
    return this.fromLowres(idata, (x) => inati(x, smoothingWidth, { nIterations }), downsampledSize)
  }

  /** Maps by `estimate` applied to the downsampled images, upsampled and normalized over the coils. */
  private static fromLowres(idata: IData, estimate: (x: Tensor) => Tensor, downsampledSize?: number | SpatialDimension<number>): CsmData {
    const csm = tidy(() => {
      const upsampled = applyLowres(estimate, getDownsampledSize(idata.data.shape, downsampledSize), [-3, -2, -1])(idata.data)
      return upsampled.div(vectorNorm(upsampled, -4, true).clamp(1e-9))
    })
    return new this(csm, idata.header)
  }

  /** The operator that multiplies an image with the coil sensitivity maps. */
  asOperator(): SensitivityOp {
    return new SensitivityOp(this.data)
  }
}

registerMr2('CsmData', (fields) => new CsmData(fields.data, fields.header))
