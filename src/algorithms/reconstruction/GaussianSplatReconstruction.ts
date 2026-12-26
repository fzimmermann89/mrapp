import { CsmData } from '../../data/CsmData.ts'
import { IData } from '../../data/IData.ts'
import type { KData } from '../../data/KData.ts'
import { KTrajectoryCartesian } from '../../data/trajCalculators/KTrajectoryCartesian.ts'
import { FastFourierOp } from '../../operators/FastFourierOp.ts'
import { GaussianSplatKSpaceOp, GaussianSplatOp } from '../../operators/GaussianSplatOp.ts'
import type { Operator } from '../../operators/Operator.ts'
import { SensitivityOp } from '../../operators/SensitivityOp.ts'
import { Generator, cat, sizeOf, stack, tensor, tidy, tidyAsync, zeros } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { gaussianFilter } from '../../utils/filters.ts'
import { adam } from '../optimizers/adam.ts'
import type { OptimizerCallback } from '../optimizers/OptimizerStatus.ts'
import { prewhitenKspace } from '../prewhitenKspace.ts'
import { DirectReconstruction } from './DirectReconstruction.ts'
import type { DirectReconstructionOptions } from './DirectReconstruction.ts'
import { csmWalsh } from './Reconstruction.ts'
import type { CsmCalculation, DcfMethod } from './Reconstruction.ts'

/** Operator that maps the coefficients, centers and widths of the blobs to an image or to k-space. */
type GaussianOp = Operator<[Tensor, Tensor, Tensor]>
/**
 * Parameters of the blobs: integrated complex coefficients `(*other, coils, blobs)`, and centers relative to the
 * central pixel and standard deviations, both in pixels with shape `(*other, ndim, blobs)`.
 */
type Parameters = [coefficients: Tensor, centers: Tensor, sigma: Tensor]

/**
 * Options of `GaussianSplatReconstruction.create`.
 *
 * Of the inherited options, `csm` differs: a function estimates the sensitivities from the fitted coil images for
 * the final combination (default: Walsh's method), `null` returns the coil images, and explicit maps or a
 * `SensitivityOp` enter the forward model, so that a single image is fitted. `dcf` is only used for the
 * initialization.
 */
export interface GaussianSplatReconstructionOptions extends DirectReconstructionOptions {
  /**
   * Evaluate `GaussianSplatKSpaceOp` on a separable trajectory and render the fitted spectrum on the full
   * encoding grid with an inverse FFT. Otherwise the blobs are rendered with `GaussianSplatOp` before encoding.
   * Cannot be combined with a custom Fourier operator or explicit sensitivity maps. Default `false`.
   */
  analytic?: boolean
  /**
   * Number of blobs per image or volume, at most the number of voxels. The centers are sampled without
   * replacement from the smoothed adjoint magnitude and its gradient. Default 512.
   */
  nGaussians?: number
  /**
   * Initial standard deviation of each blob relative to its mean distance to the three nearest centers. Blobs that
   * overlap less converge in fewer steps. Default 1.
   */
  initialWidth?: number
  /** Seed for a reproducible sampling of the centers. By default random. */
  seed?: number
  /** Number of Adam steps per reconstruction. Default 500. */
  maxIterations?: number
  /** Adam step size for normalized intensities, centers in units of the mean spacing and log widths. Default 0.03. */
  learningRate?: number
  /** Called with the current image before coil combination and the iteration number; returning `false` stops. */
  callback?: OptimizerCallback
}

/** Differences along `dim`: central in the interior and one-sided at the boundaries. */
function gradient(x: Tensor, dim: number): Tensor {
  const n = x.shape.at(dim)!
  const interior = x.narrow(dim, 2, n - 2).sub(x.narrow(dim, 0, n - 2)).div(2)
  return cat([x.narrow(dim, 1, 1).sub(x.narrow(dim, 0, 1)), interior, x.narrow(dim, n - 1, 1).sub(x.narrow(dim, n - 2, 1))], dim)
}

/**
 * Scan-specific reconstruction by a fit of 2D or 3D Gaussian blobs to the measured complex k-space with Adam.
 *
 * Each image or volume has a fixed number of axis-aligned blobs that are initialized from the density
 * compensated adjoint. By default the coils share centers and widths, but have independent complex
 * coefficients, and maps calculated from the fitted coil images (`csm` as a function, by default Walsh's method)
 * combine them to one image. With `csm: null` the coil images are returned. Explicit maps or a `SensitivityOp`
 * enter the forward model, so that a single image is fitted. The density compensation is only used for the
 * initialization.
 *
 * Adam minimizes the sum of the squared magnitudes of the difference between the k-space of the blobs and the
 * data for `maxIterations` steps, with the data scaled by the root mean square of the initial image.
 *
 * Instances are made with `await GaussianSplatReconstruction.create(options)`.
 */
export class GaussianSplatReconstruction extends DirectReconstruction<GaussianSplatReconstructionOptions> {
  /** The default density compensation is Pipe's method. */
  override dcfMethod: DcfMethod = 'pipe'
  /** Calculation of the maps that combine the fitted coil images, or `null` if they are not combined. */
  csmEstimator: CsmCalculation | null
  /** Whether the blobs are evaluated analytically in k-space, see the options. */
  analytic: boolean
  /** Number of blobs per image or volume. */
  nGaussians: number
  /** Initial standard deviation of the blobs relative to their spacing. */
  initialWidth: number
  /** Seed for the sampling of the centers; random if `undefined`. */
  seed?: number
  /** Number of Adam steps per reconstruction. */
  maxIterations: number
  /** Adam step size. */
  learningRate: number
  /** Called with the current image before coil combination and the iteration number. */
  callback?: OptimizerCallback

  /**
   * Use `create`, which also sets up the operators.
   *
   * @throws If `analytic` is combined with a custom Fourier operator or explicit maps, or `nGaussians` is below 1.
   */
  protected constructor(options: GaussianSplatReconstructionOptions) {
    super(options)
    const { csm, fourierOp, analytic = false, nGaussians = 512, initialWidth = 1, seed, maxIterations = 500, learningRate = 0.03, callback } = options
    const maps = csm instanceof CsmData || csm instanceof SensitivityOp
    if (analytic && (fourierOp !== undefined || maps)) {
      throw new Error('Analytic Gaussian encoding cannot use a custom Fourier operator or fixed sensitivity maps.')
    }
    if (nGaussians < 1) throw new Error('nGaussians must be positive.')
    if (maps || csm === null) this.csmEstimator = null
    else this.csmEstimator = csm ?? csmWalsh
    this.analytic = analytic
    this.nGaussians = nGaussians
    this.initialWidth = initialWidth
    this.seed = seed
    this.maxIterations = maxIterations
    this.learningRate = learningRate
    this.callback = callback
  }

  /** Set up the operators; only explicit maps become the sensitivity operator of the forward model. */
  protected override setup(options: GaussianSplatReconstructionOptions): Promise<void> {
    const maps = options.csm instanceof CsmData || options.csm instanceof SensitivityOp
    return super.setup({ ...options, csm: maps ? options.csm : null })
  }

  /** The operator that renders the image with the boundary conditions of the fitted model. */
  private async imageOp(kdata: KData): Promise<GaussianOp> {
    const { reconMatrix, encodingMatrix } = kdata.header
    if (!this.analytic) return new GaussianSplatOp(reconMatrix)
    const spectrum = new GaussianSplatKSpaceOp(encodingMatrix, await KTrajectoryCartesian.fullysampled(encodingMatrix))
    return new FastFourierOp({ reconMatrix, encodingMatrix }).H.compose(spectrum)
  }

  /**
   * Centers sampled without replacement from the smoothed adjoint magnitude `(*other, z, y, x)` and its
   * gradient, relative to the central pixel, and local widths in pixels, both `(*other, ndim, blobs)`.
   */
  private async initialGeometry(magnitude: Tensor): Promise<[centers: Tensor, widths: Tensor]> {
    const ndim = magnitude.shape.at(-3) === 1 ? 2 : 3
    const shape = magnitude.shape.slice(-ndim)
    const [nVoxels, n] = [sizeOf(shape), this.nGaussians]
    if (n > nVoxels) throw new Error('nGaussians cannot exceed the number of voxels.')
    // favor edges while keeping coverage of homogeneous tissue
    const weights = tidy(() => {
      const dims = shape.map((_, k) => k - ndim)
      const smooth = gaussianFilter(magnitude, 1.0, dims, { padMode: 'replicate' })
      const edges = stack(dims.map((dim) => gradient(smooth, dim))).norm(0)
      const normalize = (x: Tensor): Tensor => x.div(x.abs().sum([-3, -2, -1], true).clamp(1e-12))
      return normalize(edges).mul(0.7).add(normalize(smooth).mul(0.3)).add(1e-12)
    })
    const density = await weights.data()
    weights.dispose()
    const generator = new Generator(this.seed ?? Math.floor(Math.random() * 2 ** 32))
    const batch = magnitude.shape.slice(0, -3)
    const nBatch = sizeOf(batch)
    const [centers, widths] = [new Float32Array(nBatch * ndim * n), new Float32Array(nBatch * ndim * n)]
    const strides = shape.map((_, d) => sizeOf(shape.slice(d + 1)))
    for (let b = 0; b < nBatch; b++) {
      // the largest keys u^(1/w) are a weighted sample without replacement
      const keys = Float64Array.from({ length: nVoxels }, (_, i) => Math.log(1 - generator.next()) / density[b * nVoxels + i])
      const indices = Array.from(keys.keys()).sort((i, j) => keys[j] - keys[i]).slice(0, n)
      const points = indices.map((index) => shape.map((size, d) => (Math.floor(index / strides[d]) % size) - Math.floor(size / 2)))
      points.forEach((point, k) => point.forEach((coordinate, d) => (centers[(b * ndim + d) * n + k] = coordinate)))
      // the mean distance to the three nearest neighbours. Four standard deviations of a single blob span the field of view
      points.forEach((point, k) => {
        const nearest = [Infinity, Infinity, Infinity]
        for (let other = 0; other < n; other++) {
          if (other === k) continue
          let distance = 0
          for (let d = 0; d < ndim; d++) distance += (points[other][d] - point[d]) ** 2
          if (distance >= nearest[2]) continue
          nearest[2] = distance
          nearest.sort((i, j) => i - j)
        }
        const found = nearest.slice(0, n - 1)
        const spacing = found.reduce((sum, distance) => sum + Math.sqrt(distance), 0) / found.length
        shape.forEach((size, d) => (widths[(b * ndim + d) * n + k] = n > 1 ? this.initialWidth * spacing : Math.max(size / 4, 1)))
      })
    }
    return [tensor(centers, { shape: [...batch, ndim, n] }), tensor(widths, { shape: [...batch, ndim, n] })]
  }

  /**
   * Fit a Gaussian mixture to a scan.
   *
   * @param kdata - Acquired complex k-space.
   * @returns Integrated coefficients in the units of the data, and centers and standard deviations in pixels, as
   *   taken by `GaussianSplatOp` and `GaussianSplatKSpaceOp`.
   * @throws If `nGaussians` exceeds the number of voxels.
   */
  async fit(kdata: KData): Promise<Parameters> {
    return this.fitWith(kdata, await this.imageOp(kdata))
  }

  /** Fit the parameters with the renderer that is used for the callback and the result. */
  private fitWith(kdata: KData, render: GaussianOp): Promise<Parameters> {
    return tidyAsync(async (own) => {
      const model = own((): GaussianOp => {
        if (this.noise !== null) kdata = prewhitenKspace(kdata, this.noise)
        if (this.analytic) return new GaussianSplatKSpaceOp(kdata.header.encodingMatrix, kdata.traj)
        const acquisition = this.csmOp === null ? this.fourierOp : this.fourierOp.compose(this.csmOp)
        return acquisition.compose(render)
      })
      const initial = own(await this.directReconstruction(kdata, { noise: false })).data
      const [rss, scale] = own(() => {
        const rss = initial.norm(-4)
        const scale = rss.square().mean([-3, -2, -1], true).sqrt().clamp(1.1920929e-7)
        return [rss.div(scale), scale]
      })
      const [centers, widths] = own(await this.initialGeometry(rss))
      const data = own(() => kdata.data.div(scale.unsqueeze(-4)))

      // optimize in mean blob spacings and mean voxel counts per blob
      const volume = sizeOf(initial.shape.slice(-3)) / this.nGaussians
      const spacing = volume ** (1 / centers.shape.at(-2)!)
      const parameters = (weights: Tensor, positions: Tensor, logWidths: Tensor): Parameters => [weights.mul(volume), positions.mul(spacing), logWidths.exp().add(0.5)]
      const objective = (...variables: Tensor[]): Tensor =>
        model
          .forward(...parameters(variables[0], variables[1], variables[2]))
          .sub(data)
          .abs()
          .square()
          .sum()
      const callback: OptimizerCallback = ({ solution, iterationNumber }) =>
        tidy(() =>
          this.callback!({
            // rendered only if the callback reads it
            get solution() {
              return [render.forward(...parameters(solution[0], solution[1], solution[2])).mul(scale.unsqueeze(-4))]
            },
            iterationNumber,
          }),
        )
      const start = own(() => [zeros([...initial.shape.slice(0, -3), this.nGaussians], 'complex64'), centers.div(spacing), widths.sub(0.5).clamp(0.01).log()])
      const variables = own(
        await adam(objective, start, {
          maxIterations: this.maxIterations,
          learningRate: this.learningRate,
          callback: this.callback ? callback : undefined,
        }),
      )
      return own((): Parameters => {
        const [coefficients, fittedCenters, fittedWidths] = parameters(variables[0], variables[1], variables[2])
        return [coefficients.mul(scale.select(-1, 0)), fittedCenters, fittedWidths]
      })
    })
  }

  /**
   * Fit fresh Gaussian parameters and return the image in the units of the data.
   *
   * @param kdata - K-space data to reconstruct.
   * @returns The rendered image, coil-combined if there is a calculation of sensitivity maps and more than one
   *   coil.
   */
  override forward(kdata: KData): Promise<IData> {
    return tidyAsync(async (own) => {
      const render = own(await this.imageOp(kdata))
      const parameters = own(await this.fitWith(kdata, render))
      const result = own(() => render.forward(...parameters))
      const image = await IData.fromTensorAndKHeader(result, kdata.header)
      const csmEstimator = this.csmEstimator
      if (csmEstimator === null || result.shape.at(-4) === 1) return image
      const csm = own(await csmEstimator(image))
      return new IData(own(() => csm.asOperator().adjoint(result)), image.header)
    })
  }
}
