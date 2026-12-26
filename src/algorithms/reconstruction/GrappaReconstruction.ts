import type { CsmData } from '../../data/CsmData.ts'
import { TrajType } from '../../data/enums.ts'
import { IData } from '../../data/IData.ts'
import type { KData } from '../../data/KData.ts'
import type { KNoise } from '../../data/KNoise.ts'
import { CartesianSamplingOp } from '../../operators/CartesianSamplingOp.ts'
import { FastFourierOp } from '../../operators/FastFourierOp.ts'
import { SensitivityOp } from '../../operators/SensitivityOp.ts'
import { broadcastShapes, cat, eye, ones, pinv, sizeOf, solve, stack, step, tidy, tidyAsync, where, zeros } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import type { BoolMask } from '../../utils/indexing.ts'
import { padOrCrop } from '../../utils/padOrCrop.ts'
import { slidingWindow } from '../../utils/slidingWindow.ts'
import { csmWalsh, Reconstruction } from './Reconstruction.ts'
import type { CsmCalculation } from './Reconstruction.ts'

/** Options of `GrappaReconstruction.create`. */
export interface GrappaReconstructionOptions {
  /** Ridge strength of the calibration, relative to the mean source energy, see `calibrate`. Default 0.01. */
  regularization?: number
  /**
   * Maps or operator for the coil combination, or a function that calculates the maps from the completed coil
   * images. `null` returns the separate coil images. By default Walsh's method.
   */
  csm?: CsmCalculation | CsmData | SensitivityOp | null
}

/** Positions of the selected elements of a mask. */
const selected = (mask: ArrayLike<number | boolean>): number[] => Array.from(mask, (value, i) => (value ? i : -1)).filter((i) => i >= 0)

/**
 * Cartesian GRAPPA reconstruction.
 *
 * Calibrates GRAPPA kernels on fully sampled calibration data, interpolates the missing points of a Cartesian
 * k-space from their acquired neighbours and reconstructs the images by an inverse FFT. Missing points with the
 * same pattern of acquired neighbours share a kernel.
 *
 * Instances are made with `await GrappaReconstruction.create(kdata, acs, kernelSize)`. `prepareAcs` extracts
 * calibration data from an acquisition.
 */
export class GrappaReconstruction extends Reconstruction {
  /** Calibration data in the coil basis of the acquisition, shape `(..., coils, kz, ky, kx)`. */
  acs: Tensor
  /** Widths of the kernel neighbourhood in z, y, x. */
  kernelSize: readonly [number, number, number]
  /** Ridge strength of the calibration, relative to the mean source energy. */
  regularization: number
  /** Fitted kernels, one per source pattern, shape `(patterns, ..., coils, coils, *kernelSize)`. */
  kernels!: Tensor
  /** The source patterns of the kernels. */
  patterns!: BoolMask[]
  /** Flattened grid positions that each kernel fills. */
  targets!: Int32Array[]
  /** Positions in the grid, zero-padded by the kernel, of the sources of each kernel, `(targets * sources)`. */
  sources!: Int32Array[]
  /** The grid positions that all kernels fill, in the order of the kernels. */
  private filled!: Int32Array
  /** Selects the acquired samples from the encoded Cartesian grid `(..., coils, kz, ky, kx)`. */
  samplingOp!: CartesianSamplingOp
  /** FFT from images to the full encoded Cartesian grid. */
  imageFourierOp!: FastFourierOp

  /** Use `create`, which also calibrates the kernels. */
  protected constructor(acs: Tensor, kernelSize: readonly [number, number, number], regularization = 0.01) {
    super()
    this.acs = acs
    this.kernelSize = kernelSize
    this.regularization = regularization
  }

  /**
   * Create the reconstruction and calibrate its kernels, which are reused for all data with the same pattern.
   *
   * @param kdata - Cartesian acquisition that defines the encoding grid and the sampling pattern. All batches have
   *   to share the pattern, and samples must not repeat.
   * @param acs - Fully sampled Cartesian calibration data, shape `(..., coils, kz, ky, kx)`, in the same coil basis
   *   and frequency spacing as `kdata`. Its batch dimensions broadcast to those of the data.
   * @param kernelSize - Positive odd widths of the neighbourhood in z, y, x. Use a z width of one for 2D
   *   acquisitions. At the boundary only acquired sources inside the grid enter the fit. Every missing point needs
   *   an acquired neighbour.
   * @param options - See {@link GrappaReconstructionOptions}.
   * @returns The calibrated reconstruction.
   * @throws If the data are not Cartesian, the samples repeat or differ between batches, the calibration data do
   *   not match, or a missing point has no acquired neighbour within the kernel.
   */
  static async create(kdata: KData, acs: Tensor, kernelSize: readonly [number, number, number], options: GrappaReconstructionOptions = {}): Promise<GrappaReconstruction> {
    const { regularization = 0.01, csm } = options
    const reconstruction = new this(acs, kernelSize, regularization)
    await reconstruction.recalculateFourierOp(kdata)
    if (csm === null || csm instanceof SensitivityOp) reconstruction.csmOp = csm
    else if (typeof csm === 'object') reconstruction.csmOp = csm.asOperator()
    else await reconstruction.recalculateCsm(kdata, csm ?? csmWalsh)
    return reconstruction
  }

  /**
   * Fit a GRAPPA kernel from fully sampled Cartesian calibration data.
   *
   * The kernel `w` minimizes `||S w - t||_2^2 + r ||w||_2^2` over all complete windows of the calibration data,
   * with the sources `S` at the offsets of the pattern in all coils and the targets `t` at the center of the
   * windows.
   *
   * @param acs - Fully sampled Cartesian calibration data, shape `(..., coils, kz, ky, kx)`. Leading dimensions are
   *   calibrated independently.
   * @param sourcePattern - Boolean 3D neighbourhood with positive odd widths. True selects an acquired source
   *   offset; the center is the target and has to be false.
   * @param options.regularization - Nonnegative ridge strength, relative to the mean diagonal of `S^H S`. Zero uses
   *   the minimum-norm pseudoinverse. Batches without source energy give zero kernels. Default 0.01.
   * @returns Complex kernel of shape `(..., coilsOut, coilsIn, *kernelSize)`, zero at unused offsets.
   * @throws If the pattern is not 3D with odd widths, includes its center or selects no source, or if the
   *   regularization is negative or not finite.
   */
  static calibrate(acs: Tensor, sourcePattern: BoolMask, options: { regularization?: number } = {}): Tensor {
    const { regularization = 0.01 } = options
    const kernelSize = sourcePattern.shape
    if (kernelSize.length !== 3 || kernelSize.some((k) => k % 2 !== 1)) {
      throw new Error('sourcePattern must have three positive odd widths (use width one for 2D data).')
    }
    const center = sizeOf(kernelSize) >> 1
    if (sourcePattern.mask[center]) throw new Error('sourcePattern must be boolean and exclude the center.')
    const offsets = selected(sourcePattern.mask)
    if (!offsets.length) throw new Error('No acquired neighbor within kernelSize; increase the neighborhood widths.')
    if (!Number.isFinite(regularization) || regularization < 0) throw new Error('regularization must be finite and nonnegative.')
    return tidy(() => {
      const batch = acs.shape.slice(0, -4)
      const nCoils = acs.shape.at(-4)!
      // (windows z, windows y, windows x, ..., coils, kernel) to (..., windows, coils, kernel)
      const windows = slidingWindow(acs, kernelSize, { dims: [-3, -2, -1] }).flatten(-3).flatten(0, 2).moveaxis(0, -3)
      const targets = windows.select(-1, center)
      const sources = windows.indexSelect(-1, offsets).flatten(-2)
      let weights: Tensor
      if (regularization === 0) {
        weights = pinv(sources).matmul(targets)
      } else {
        const gram = sources.adjoint().matmul(sources)
        const energy = sources.abs().square().sum([-2, -1], true).div(sources.shape.at(-1)!)
        // any positive diagonal selects the zero minimum-norm kernel when the sources are zero
        const ridge = where(energy.eq(0), 1, energy.mul(regularization))
        weights = solve(gram.add(eye(gram.shape.at(-1)!, gram.dtype).mul(ridge)), sources.adjoint().matmul(targets))
      }
      // (..., coilsIn * sources, coilsOut) to (..., coilsOut, coilsIn, kernel)
      const kernel = weights.unflatten(-2, [nCoils, offsets.length]).moveaxis(-1, -3).indexAdd(-1, offsets, sizeOf(kernelSize))
      return kernel.reshape([...batch, nCoils, nCoils, ...kernelSize])
    })
  }

  /**
   * Update the Cartesian sampling operators and recalibrate the kernels from the stored calibration data.
   *
   * If the validation or the calibration fails, the reconstruction keeps its previous state. The density
   * compensation is not used and not updated.
   *
   * @param kdata - Acquisition that defines the new encoding grid and sampling pattern.
   * @returns This reconstruction.
   * @throws If the data are not Cartesian, the samples repeat or differ between batches, or the calibration data
   *   do not match in coils or batch dimensions.
   */
  override async recalculateFourierOp(kdata: KData): Promise<this> {
    const typeAlongKzyx = await kdata.traj.typeAlongKzyx()
    if (!typeAlongKzyx.every((type) => type & TrajType.ONGRID)) throw new Error('GRAPPA reconstruction requires Cartesian data.')
    if (this.acs.shape.at(-4) !== kdata.data.shape.at(-4)) throw new Error('ACS and acquisition must have the same number of coils.')
    const batch = kdata.shape.slice(0, -4)
    let broadcast: number[] | undefined
    try {
      broadcast = broadcastShapes(this.acs.shape.slice(0, -4), batch)
    } catch {
      broadcast = undefined
    }
    if (broadcast?.join() !== batch.join()) throw new Error('ACS batch dimensions must broadcast to the acquisition batches.')
    const { encodingMatrix, reconMatrix } = kdata.header
    const samplingOp = await CartesianSamplingOp.create(encodingMatrix, kdata.traj)
    // as `FourierOp`: a single value needs no transform only if the direction is not encoded
    const dims = [-3, -2, -1].filter((_, k) => !(typeAlongKzyx[k] & TrajType.SINGLEVALUE && encodingMatrix.zyx[k] === 1))
    const imageFourierOp = new FastFourierOp({ dims, reconMatrix, encodingMatrix })
    const counts = tidy(() => samplingOp.adjoint(ones([...batch, 1, ...kdata.shape.slice(-3)], 'complex64')).real())
    const support = (await counts.data()) as Float32Array
    counts.dispose()
    const grid = counts.shape.slice(-3)
    const nGrid = sizeOf(grid)
    const acquired = support.subarray(0, nGrid)
    const nSamples = sizeOf(kdata.shape.slice(-3))
    for (let start = 0; start < support.length; start += nGrid) {
      const pattern = support.subarray(start, start + nGrid)
      if (pattern.reduce((sum, value) => sum + Number(value !== 0), 0) !== nSamples) {
        throw new Error('GRAPPA reconstruction requires distinct samples inside the encoding grid.')
      }
      if (pattern.some((value, i) => (value !== 0) !== (acquired[i] !== 0))) {
        throw new Error('GRAPPA reconstruction requires a shared sampling pattern across batches.')
      }
    }
    // the acquired neighbours of each missing point; sources outside of the grid are missing
    const half = this.kernelSize.map((k) => k >> 1)
    const targets = new Map<string, number[]>()
    for (const index of selected(acquired.map((value) => Number(value === 0)))) {
      const position = [Math.floor(index / (grid[1] * grid[2])), Math.floor(index / grid[2]) % grid[1], index % grid[2]]
      let neighbourhood = ''
      for (let offset = 0; offset < sizeOf(this.kernelSize); offset++) {
        const shift = [Math.floor(offset / (this.kernelSize[1] * this.kernelSize[2])), Math.floor(offset / this.kernelSize[2]) % this.kernelSize[1], offset % this.kernelSize[2]]
        const source = position.map((p, d) => p + shift[d] - half[d])
        const inside = source.every((p, d) => p >= 0 && p < grid[d])
        neighbourhood += inside && acquired[(source[0] * grid[1] + source[1]) * grid[2] + source[2]] !== 0 ? '1' : '0'
      }
      if (!targets.get(neighbourhood)?.push(index)) targets.set(neighbourhood, [index])
    }
    const patterns = [...targets.keys()].map((key) => ({ mask: Array.from(key, Number), shape: [...this.kernelSize] }))
    const kernels = tidy(() => {
      const fitted = patterns.map((pattern) => GrappaReconstruction.calibrate(this.acs, pattern, { regularization: this.regularization }))
      return fitted.length ? stack(fitted) : zeros([0], this.acs.dtype)
    })
    // set only now, which keeps the previous reconstruction usable if validation or calibration fails
    this.samplingOp = samplingOp
    this.imageFourierOp = imageFourierOp
    this.fourierOp = samplingOp.compose(imageFourierOp)
    this.patterns = patterns
    this.targets = [...targets.values()].map((indices) => Int32Array.from(indices))
    this.filled = Int32Array.from(this.targets.flatMap((indices) => Array.from(indices)))
    const padded = grid.map((n, d) => n + this.kernelSize[d] - 1)
    this.sources = patterns.map((pattern, index) => {
      const offsets = selected(pattern.mask)
      return Int32Array.from({ length: this.targets[index].length * offsets.length }, (_, i) => {
        const [target, offset] = [this.targets[index][Math.floor(i / offsets.length)], offsets[i % offsets.length]]
        const kz = Math.floor(target / (grid[1] * grid[2])) + Math.floor(offset / (this.kernelSize[1] * this.kernelSize[2]))
        const ky = (Math.floor(target / grid[2]) % grid[1]) + (Math.floor(offset / this.kernelSize[2]) % this.kernelSize[1])
        return (kz * padded[1] + ky) * padded[2] + (target % grid[2]) + (offset % this.kernelSize[2])
      })
    })
    this.kernels?.dispose()
    this.kernels = kernels
    return this
  }

  /**
   * Fill the encoded Cartesian grid. Acquired samples are preserved exactly.
   *
   * @param kdata - Data with the trajectory and coil basis used for the calibration.
   * @returns Completed k-space, shape `(..., coils, kz, ky, kx)`.
   */
  interpolate(kdata: KData): Tensor {
    return tidy(() => {
      const grid = this.samplingOp.adjoint(kdata.data)
      if (!this.patterns.length) return grid
      const spatial = grid.shape.slice(-3)
      const padded = spatial.map((n, d) => n + this.kernelSize[d] - 1)
      const source = padOrCrop(grid, padded).flatten(-3)
      const filled = this.patterns.map((pattern, index) => {
        const offsets = selected(pattern.mask)
        // (..., coilsIn, targets * sources) to (..., targets, coilsIn * sources)
        const sources = source.indexSelect(-1, this.sources[index]).unflatten(-1, [this.targets[index].length, offsets.length]).moveaxis(-3, -2).flatten(-2)
        // (..., coilsOut, coilsIn, kernel) to (..., coilsIn * sources, coilsOut)
        const weights = this.kernels.select(0, index).flatten(-3).indexSelect(-1, offsets).moveaxis(-3, -1).flatten(-3, -2)
        return sources.matmul(weights).transpose(-1, -2)
      })
      return grid.add(cat(filled, -1).indexAdd(-1, this.filled, sizeOf(spatial)).reshape(broadcastShapes(grid.shape, [...filled[0].shape.slice(0, -1), ...spatial])))
    })
  }

  /** Completed coil images before the coil combination. */
  private coilImages(kdata: KData): Promise<IData> {
    return IData.fromTensorAndKHeader(
      tidy(() => this.imageFourierOp.adjoint(this.interpolate(kdata))),
      kdata.header,
    )
  }

  /**
   * Update the coil sensitivities in place from GRAPPA-completed images.
   *
   * @param kdata - Acquisition with the trajectory and coil basis used for the calibration.
   * @param csmCalculation - Function that calculates the maps from the completed coil images. Default: Walsh's
   *   method.
   * @param noise - Has to be `null` or `false`. For prewhitening, transform acquisition and calibration data
   *   together before calibrating the kernels.
   * @returns This reconstruction.
   * @throws If noise is given or the reconstruction has noise and `noise` is not `false`.
   */
  override async recalculateCsm(kdata: KData, csmCalculation: CsmCalculation = csmWalsh, noise: KNoise | false | null = null): Promise<this> {
    if (noise !== false && (noise !== null || this.noise !== null)) throw new Error('Prewhiten acquisition and ACS together before calibrating GRAPPA.')
    this.csmOp = await tidyAsync(async (own) => own(await csmCalculation(own(await this.coilImages(kdata)))).asOperator())
    return this
  }

  /**
   * Interpolate and reconstruct data with the calibrated sampling pattern.
   *
   * @param kdata - Data with the trajectory and coil basis used for the calibration.
   * @returns The reconstructed image, combined with the coil sensitivities if there are any.
   */
  async forward(kdata: KData): Promise<IData> {
    const csmOp = this.csmOp
    const image = await this.coilImages(kdata)
    if (csmOp === null) return image
    return step(image, ({ data, header }) => new IData(csmOp.adjoint(data), header))
  }
}
