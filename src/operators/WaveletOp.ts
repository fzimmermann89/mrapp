import { cat, conv, convTranspose, normalizeDim, sizeOf, tensor } from '../tensor/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { LinearOperator } from './LinearOperator.ts'
import { waveletFilters } from './wavelets.ts'
import type { WaveletType } from './wavelets.ts'

/** Options of `WaveletOp`. */
export interface WaveletOpOptions {
  /**
   * Shape of the domain along `dims`, with even sizes. Without it the shape is taken from the input of the
   * forward operator and the adjoint is not available.
   */
  domainShape?: readonly number[]
  /** One to three dimensions along which the wavelets are calculated. By default the last two. */
  dims?: readonly number[]
  /** Name of the wavelet, `'db4'` by default. */
  waveletName?: WaveletType
  /**
   * Highest wavelet level. By default the highest possible level for the domain shape, which has to be at least one. 0
   * gives the identity.
   */
  level?: number
}

/** Highest decomposition level without boundary effects in all coefficients, as `pywt.dwt_max_level`. */
function maxLevel(sizes: readonly number[], filterLength: number): number {
  return Math.min(...sizes.map((size) => (size < filterLength - 1 ? 0 : Math.floor(Math.log2(Math.floor(size / (filterLength - 1)))))))
}

/**
 * Multi-level discrete wavelet transform with zero padding at the boundaries.
 *
 * The forward operator replaces the dimensions `dims` by a single dimension at the position of the first of them. It
 * holds the flattened coefficients `[a, d_n, ..., d_1]` in 1D, `[aa, ad_n, da_n, dd_n, ..., ad_1, da_1, dd_1]` in 2D
 * and `[aaa, aad_n, ada_n, add_n, daa_n, dad_n, dda_n, ddd_n, ..., ddd_1]` in 3D, where `a` are approximation and `d`
 * detail coefficients along each dimension and the index is the level. Real and imaginary parts of complex data are
 * transformed separately.
 *
 * The adjoint is the reconstruction, which is only the adjoint for orthogonal wavelets.
 */
export class WaveletOp extends LinearOperator {
  /** Shape of the domain along `dims`, if given. */
  readonly domainShape?: readonly number[]
  /** Dimensions along which the wavelets are calculated. */
  readonly dims: readonly number[]
  /** Name of the wavelet. */
  readonly waveletName: WaveletType
  /** Highest wavelet level, or `undefined` for the highest possible one. */
  readonly level?: number
  /** Number of detail bands per level: 1 in 1D, 3 in 2D and 7 in 3D. */
  readonly nWaveletDirections: number
  /** Shape of each block of coefficients in the order of the stacked output, if `domainShape` is given. */
  readonly coefficientsShape?: number[][]
  /** Length of the decomposition filters. */
  private readonly decLen: number
  /** Whether the reconstruction is the adjoint of the decomposition. */
  private readonly orthogonal: boolean
  /** Low and high pass filters of shape `(2, 1, length)` of the decomposition, whose adjoint is the reconstruction. */
  private readonly filters: Tensor

  /**
   * @param options - Domain shape, dimensions, wavelet and level.
   * @throws If wavelets are requested along fewer than one or more than three dimensions, if `dims` and `domainShape`
   *   differ in length, if a size of `domainShape` is odd, if `level` is negative, or if the domain is too small for
   *   one level and no level is given. A level above the highest one without boundary effects only logs a warning.
   */
  constructor(options: WaveletOpOptions = {}) {
    super()
    const { domainShape, dims = [-2, -1], waveletName = 'db4', level } = options
    const wavelet = waveletFilters(waveletName)
    if (dims.length < 1 || dims.length > 3) throw new Error('Only 1D, 2D and 3D wavelet transforms are supported.')
    this.domainShape = domainShape
    this.dims = dims
    this.waveletName = waveletName
    this.level = level
    this.decLen = wavelet.decLo.length
    this.orthogonal = wavelet.orthogonal
    this.nWaveletDirections = 2 ** dims.length - 1
    this.filters = tensor([wavelet.decLo.toReversed(), wavelet.decHi.toReversed()]).unsqueeze(1)
    if (domainShape === undefined) return
    if (dims.length !== domainShape.length) {
      throw new Error('Number of dimensions along which the wavelet transform should be calculated needs to be the same as the domain shape')
    }
    if (domainShape.some((size) => size % 2)) {
      throw new Error('Only wavelet transforms of tensors with an even number of entries in all considered dimensions are supported.')
    }
    if (level !== undefined && level > maxLevel(domainShape, this.decLen)) {
      console.warn(`Level value of ${level} is too high: all coefficients will experience boundary effects.`)
    }
    const shapes = this.levelShapes(domainShape)
    this.coefficientsShape = [shapes[0], ...shapes.slice(0, -1).flatMap((shape) => new Array<number[]>(this.nWaveletDirections).fill(shape))]
  }

  /** Shapes of the approximation at the levels of the transform of `shape`, from the coarsest level to `shape`. */
  private levelShapes(shape: readonly number[]): number[][] {
    const highest = maxLevel(shape, this.decLen)
    if (this.level !== undefined && this.level < 0) throw new Error(`Level value of ${this.level} is too low. Minimum level is 0.`)
    if (this.level === undefined && highest === 0) {
      throw new Error('Domain is too small for this wavelet. Choose a shorter wavelet or set level=0 explicitly.')
    }
    const shapes = [[...shape]]
    for (let l = 0; l < (this.level ?? highest); l++) shapes.unshift(shapes[0].map((size) => Math.ceil(size / 2) + this.decLen / 2 - 1))
    return shapes
  }

  /** Options of the convolution of one level along the trailing wavelet dimension `j` with `size` elements. */
  private along(j: number, size: number): { dims: number[]; channelDim: number; stride: number; padding: [number, number][] } {
    return { dims: [j - this.dims.length], channelDim: 0, stride: 2, padding: [[this.decLen - 2, this.decLen - 2 + (size % 2)]] }
  }

  /** The wavelet dimensions as indices of a tensor of `rank` dimensions, which have to differ. */
  private normalizedDims(rank: number): number[] {
    const dims = this.dims.map((d) => normalizeDim(d, rank))
    if (new Set(dims).size !== dims.length) throw new Error(`The wavelet dimensions [${this.dims}] must be unique.`)
    return dims
  }

  /** Order in which the dimensions are filtered so that the bands come out as `aa, ad, da, dd` (and alike). */
  private get order(): number[] {
    if (this.dims.length === 2) return [0, 1]
    return this.dims.map((_, j) => this.dims.length - 1 - j)
  }

  /**
   * Apply the wavelet decomposition.
   *
   * Calculates the wavelet coefficients of `x` along `dims`. The coefficients of all levels and directions are
   * flattened and stacked along a single dimension.
   *
   * @param x - Input data, e.g. an image.
   * @returns The wavelet coefficients, with the dimensions `dims` replaced by one dimension at the position of the
   *   first of them.
   * @throws If the dimensions in `dims` are not unique for the rank of `x`, or if the shape of `x` along `dims` differs
   *   from `domainShape`.
   */
  forward(x: Tensor): Tensor {
    const n = this.dims.length
    const dims = this.normalizedDims(x.rank)
    const trailing = dims.map((_, j) => j - n)
    let approximation = x.moveaxis(dims, trailing)
    const shape = approximation.shape.slice(-n)
    if (this.domainShape && shape.some((size, j) => size !== this.domainShape![j])) throw new Error('Input dimensions do not match domainShape.')
    const levels = this.levelShapes(shape).length - 1
    const details: Tensor[] = []
    for (let l = 0; l < levels; l++) {
      const sizes = approximation.shape.slice(-n)
      const bands = this.order
        .reduce((filtered, j) => conv(filtered.unsqueeze(0), this.filters, this.along(j, sizes[j])), approximation)
        .flatten(0, n - 1)
      details.unshift(bands.index([1, null]).moveaxis(0, -n - 1).flatten(-n - 1))
      approximation = bands.index(0)
    }
    const stacked = cat([approximation.flatten(-n), ...details], -1)
    return stacked.moveaxis(-1, Math.min(...dims))
  }

  /**
   * Apply the inverse wavelet transform to stacked wavelet coefficients.
   *
   * This reconstruction is the adjoint of the forward for orthogonal wavelets. For biorthogonal wavelets it is not, and
   * the method throws.
   *
   * @param coefficientsStack - Wavelet coefficients stacked along one dimension at the position of the first of the
   *   wavelet dimensions, as returned by `forward`.
   * @returns The reconstructed data with `domainShape` along `dims`.
   * @throws If `domainShape` was not given, if the wavelet is biorthogonal and the level is not 0, if the dimensions
   *   are not unique, or if the number of coefficients does not match the domain shape.
   */
  adjoint(coefficientsStack: Tensor): Tensor {
    if (this.level !== 0 && !this.orthogonal) throw new Error('Biorthogonal wavelet reconstruction is not the linear adjoint.')
    if (this.domainShape === undefined) throw new Error('Adjoint requires to define the domainShape')
    const n = this.dims.length
    const dims = this.normalizedDims(coefficientsStack.rank + n - 1)
    const stacked = coefficientsStack.moveaxis(Math.min(...dims), -1)
    const shapes = this.levelShapes(this.domainShape)
    const expected = sizeOf(shapes[0]) + this.nWaveletDirections * shapes.slice(0, -1).reduce((total, shape) => total + sizeOf(shape), 0)
    if (stacked.shape.at(-1) !== expected) throw new Error(`Expected ${expected} coefficients for the domain shape, got ${stacked.shape.at(-1)}.`)
    let offset = sizeOf(shapes[0])
    let approximation = stacked.narrow(-1, 0, offset).unflatten(-1, shapes[0])
    shapes.slice(1).forEach((shape, l) => {
      const count = this.nWaveletDirections * sizeOf(shapes[l])
      const details = stacked.narrow(-1, offset, count).unflatten(-1, [this.nWaveletDirections, ...shapes[l]])
      offset += count
      const bands = cat([approximation.unsqueeze(-n - 1), details], -n - 1)
        .moveaxis(-n - 1, 0)
        .unflatten(0, new Array<number>(n).fill(2))
      approximation = this.order.reduceRight(
        (filtered, j) => convTranspose(filtered, this.filters, { ...this.along(j, shape[j]), outputSize: [shape[j]] }).select(0, 0),
        bands,
      )
    })
    return approximation.moveaxis(
      dims.map((_, j) => j - n),
      dims,
    )
  }
}
