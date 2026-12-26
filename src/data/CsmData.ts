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

/**
 * Make sure that the downsampled size is available for z, y, x and is not larger than the size of the data.
 *
 * @param dataSize - Shape of the data; the last three dimensions are (z, y, x).
 * @param downsampledSize - Desired size of the downsampled data; a number is used for all three directions.
 *   Without it the size of the data is returned.
 * @returns Size (z, y, x) of the downsampled data.
 */
export function getDownsampledSize(dataSize: Shape, downsampledSize?: number | SpatialDimension<number>): [number, number, number] {
  const size = dataSize.slice(-3) as [number, number, number]
  if (downsampledSize === undefined) return size
  const wanted = typeof downsampledSize === 'number' ? new SpatialDimension(downsampledSize, downsampledSize, downsampledSize) : downsampledSize
  return [Math.min(wanted.z, size[0]), Math.min(wanted.y, size[1]), Math.min(wanted.x, size[2])]
}

/** Options shared by the calculations of coil sensitivity maps from coil images. */
export interface CsmFromImageOptions {
  /** Width in voxels of the smoothing filter along z, y and x, or one number for all directions. Default 5. */
  smoothingWidth?: number | SpatialDimension<number>
  /**
   * The images are downsampled to this size before the maps are calculated, which speeds up the calculation and
   * reduces the memory requirements, and the maps are upsampled to the original size. Without it there is no
   * downsampling.
   */
  downsampledSize?: number | SpatialDimension<number>
}

/** Options of `CsmData.fromIDataWalsh` and `CsmData.fromKDataWalsh`. */
export interface CsmWalshOptions extends CsmFromImageOptions {
  /** Resolve the global phase ambiguity with the phase alignment described in [INA2013], see `walsh`. Default `true`. */
  alignPhase?: boolean
}

/** Options of `CsmData.fromIDataInati` and `CsmData.fromKDataInati`. */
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

/**
 * Coil sensitivity maps (csm).
 *
 * `data` holds the complex maps with shape `(*other, coils, z, y, x)`, without unit, and `header` the image header
 * as for `IData`. The static methods estimate the maps from coil images or from k-space data.
 */
export class CsmData extends IData {
  /**
   * ESPIRiT sensitivity estimation.
   *
   * The calibration data are prepared with `KData.acs`, the maps are estimated on the encoded image grid, see
   * `espirit`, and cropped to the reconstruction grid.
   *
   * @param acs - Acquisition or separate calibration data. Cartesian data may be undersampled outside of the
   *   central calibration region. Non-Cartesian data are gridded approximately, using a density compensation.
   * @param options - The options of `espirit`, and `calibrationSize`: the requested width, or widths per axis, of
   *   the calibration region. Without it a common centered square or cube is inferred by `KData.acs`.
   * @returns The coil sensitivity maps.
   * @throws If the requested calibration region is not covered or is smaller than the kernel on an active axis, or
   *   if the reconstruction geometry is not a crop of the encoded image grid.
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

  /**
   * Create coil sensitivity maps from k-space data using Walsh's method. See also `walsh`.
   *
   * The maps are calculated from the coil images of a direct reconstruction of the data.
   *
   * @param kdata - K-space data.
   * @param options - See {@link CsmWalshOptions}, and `noise`: noise measurement for prewhitening.
   * @returns The coil sensitivity maps.
   */
  static async fromKDataWalsh(kdata: KData, options: CsmWalshOptions & { noise?: KNoise } = {}): Promise<CsmData> {
    return this.fromIDataWalsh(await coilImages(kdata, options.noise), options)
  }

  /**
   * Create coil sensitivity maps from image data using Walsh's method. See also `walsh`.
   *
   * @param idata - Images of each coil element.
   * @param options - See {@link CsmWalshOptions}.
   * @returns The coil sensitivity maps, normalized to unit norm over the coils, with the header of `idata`.
   */
  static fromIDataWalsh(idata: IData, options: CsmWalshOptions = {}): CsmData {
    const { smoothingWidth = 5, alignPhase = true, downsampledSize } = options
    return this.fromLowres(idata, (x) => walsh(x, smoothingWidth, { alignPhase }), downsampledSize)
  }

  /**
   * Create coil sensitivity maps from k-space data using the iterative Inati method. See also `inati`.
   *
   * The maps are calculated from the coil images of a direct reconstruction of the data.
   *
   * @param kdata - K-space data.
   * @param options - See {@link CsmInatiOptions}, and `noise`: noise measurement for prewhitening.
   * @returns The coil sensitivity maps.
   */
  static async fromKDataInati(kdata: KData, options: CsmInatiOptions & { noise?: KNoise } = {}): Promise<CsmData> {
    return this.fromIDataInati(await coilImages(kdata, options.noise), options)
  }

  /**
   * Create coil sensitivity maps from image data using the iterative Inati method. See also `inati`.
   *
   * @param idata - Images of each coil element.
   * @param options - See {@link CsmInatiOptions}.
   * @returns The coil sensitivity maps, normalized to unit norm over the coils, with the header of `idata`.
   */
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

  /**
   * Create a sensitivity operator.
   *
   * @returns The operator that multiplies an image `(*other, 1, z, y, x)` with the coil sensitivity maps.
   */
  asOperator(): SensitivityOp {
    return new SensitivityOp(this.data)
  }
}

registerMr2('CsmData', (fields) => new CsmData(fields.data, fields.header))
