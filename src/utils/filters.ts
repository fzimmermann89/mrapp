/** Spatial and temporal filters. */
import { conv, eye, normalizeDim, padNd, tensor, where } from '../tensor/index.ts'
import type { PadMode, Tensor } from '../tensor/index.ts'

export interface FilterOptions {
  /** Padding that keeps the shape of the input. */
  padMode?: PadMode
  /** Value for `padMode: 'constant'`. */
  padValue?: number
}

/**
 * Apply one-dimensional kernels successively along the dimensions `dims`.
 *
 * Each step is a cross-correlation without conjugating the kernel. The shape is unchanged unless `padMode` is
 * `'none'`, which keeps only the positions where the kernel fits into the input. The result has the promoted
 * dtype of input and kernels.
 */
export function filterSeparable(
  x: Tensor,
  kernels: readonly Tensor[],
  dims: readonly number[],
  padMode: PadMode | 'none' = 'constant',
  padValue = 0,
): Tensor {
  if (dims.length !== kernels.length) throw new Error('Must provide matching length kernels and dims arguments.')
  return kernels.reduce((filtered, kernel, k) => {
    const d = [normalizeDim(dims[k], x.rank)]
    const before = (kernel.size - 1) >> 1
    const widths: [number, number][] = [[before, kernel.size - 1 - before]]
    if (padMode === 'none') return conv(filtered, kernel, { dims: d })
    if (padMode === 'constant' && padValue === 0) return conv(filtered, kernel, { dims: d, padding: widths })
    return conv(padNd(filtered, widths, { dims: d, mode: padMode, value: padValue }), kernel, { dims: d })
  }, x)
}

/** `dims` as a list (all dimensions if not given) and `values` as one value per dimension. */
function perDim(x: Tensor, values: number | readonly number[], dims: number | readonly number[] | undefined, name: string): [number[], number[]] {
  const axes = dims === undefined ? x.shape.map((_, d) => d) : [dims].flat()
  const each = typeof values === 'number' ? axes.map(() => values) : [...values]
  if (!each.every((v) => v > 0)) throw new Error(`${name} must be positive`)
  if (each.length !== axes.length) throw new Error(`Must provide matching length ${name} and dims arguments.`)
  return [axes, each]
}

/**
 * Smooth with a separable Gaussian filter along `dims` (all dimensions by default).
 *
 * Each dimension uses samples of `exp(-t^2 / (2 sigma^2))`, cut off at `ceil(truncate * sigma)` elements on
 * either side and normalised to sum one. `sigmas` is one standard deviation for all or one per dimension.
 */
export function gaussianFilter(
  x: Tensor,
  sigmas: number | readonly number[],
  dims?: number | readonly number[],
  options: FilterOptions & { truncate?: number } = {},
): Tensor {
  const { truncate = 3, padMode = 'constant', padValue = 0 } = options
  const [axes, each] = perDim(x, sigmas, dims, 'sigmas')
  const kernels = each.map((sigma) => {
    const radius = Math.ceil(truncate * sigma)
    const samples = Float32Array.from({ length: 2 * radius + 1 }, (_, i) => Math.exp(-0.5 * ((i - radius) / sigma) ** 2))
    const total = samples.reduce((a, b) => a + b, 0)
    return tensor(samples.map((v) => v / total))
  })
  return filterSeparable(x, kernels, axes, padMode, padValue)
}

/**
 * Smooth by averaging over a rectangular neighbourhood of `width` elements along `dims` (all dimensions by
 * default). Widths larger than the size of the dimension are clipped to it.
 */
export function uniformFilter(x: Tensor, width: number | readonly number[], dims?: number | readonly number[], options: FilterOptions = {}): Tensor {
  const { padMode = 'constant', padValue = 0 } = options
  const [axes, each] = perDim(x, width, dims, 'width')
  if (each.some((w) => w % 2 !== 1)) console.warn('width should be odd.')
  const kernels = each.map((w, k) => {
    const clipped = Math.min(w, x.shape[normalizeDim(axes[k], x.rank)])
    return tensor(new Float32Array(clipped).fill(1 / clipped))
  })
  return filterSeparable(x, kernels, axes, padMode, padValue)
}

/**
 * Oriented cosine filters under an isotropic Gaussian envelope, of shape `(nFilters, ky, kx)`.
 *
 * Filter `i` samples `exp(-(x^2 + y^2) / (2 sigma^2)) cos(2 pi frequency (x cos(theta) + y sin(theta)))` with
 * `theta = i pi / nFilters` on the centred pixel grid. Each filter has zero mean and, if not zero, unit norm.
 */
export function gaborFilters2d(nFilters: number, kernelSize: readonly [number, number], sigma = 2.0, frequency = 0.25): Tensor {
  if (!Number.isFinite(sigma) || sigma <= 0) throw new Error('sigma must be positive and finite')
  const [ky, kx] = kernelSize
  const filters = new Float32Array(nFilters * ky * kx)
  for (let i = 0; i < nFilters; i++) {
    const theta = (i * Math.PI) / nFilters
    const gabor = Float64Array.from({ length: ky * kx }, (_, p) => {
      const [y, x] = [Math.floor(p / kx) - (ky - 1) / 2, (p % kx) - (kx - 1) / 2]
      return Math.exp(-(x * x + y * y) / (2 * sigma ** 2)) * Math.cos(2 * Math.PI * frequency * (x * Math.cos(theta) + y * Math.sin(theta)))
    })
    const mean = gabor.reduce((a, b) => a + b, 0) / gabor.length
    const centred = gabor.map((v) => v - mean)
    const norm = Math.sqrt(centred.reduce((a, b) => a + b * b, 0))
    filters.set(
      centred.map((v) => (norm > 0 ? v / norm : v)),
      i * ky * kx,
    )
  }
  return tensor(filters, { shape: [nFilters, ky, kx] })
}

/** Rows of the orthonormal DCT-II matrix of size `n`. */
function dctRows(n: number): number[][] {
  return Array.from({ length: n }, (_, k) =>
    Array.from({ length: n }, (_, m) => Math.sqrt((k === 0 ? 1 : 2) / n) * Math.cos((Math.PI / n) * (m + 0.5) * k)),
  )
}

/**
 * Orthonormal discrete cosine transform of type II as a matrix `(n, n)`.
 *
 * The rows are the cosine basis vectors by increasing frequency: `C[k, m] = a_k cos(pi k (m + 1/2) / n)` with
 * `a_0 = n^(-1/2)` and `a_k = (2 / n)^(1/2)` otherwise.
 */
export const dctMatrix = (n: number): Tensor => tensor(dctRows(n))

/**
 * Separable orthonormal cosine basis of a patch, of shape `(prod(kernelSize), *kernelSize)`.
 *
 * Each filter is the product of one DCT-II row per dimension; the frequency of the last dimension varies fastest.
 */
export function dctFilters(kernelSize: readonly number[]): Tensor {
  if (kernelSize.length === 0) throw new Error('kernelSize must contain at least one dimension.')
  if (kernelSize.some((n) => n <= 0)) throw new Error('All dimensions in kernelSize must be positive.')
  const filters = kernelSize.map(dctRows).reduce((a, b) => a.flatMap((rowA) => b.map((rowB) => rowA.flatMap((va) => rowB.map((vb) => va * vb)))))
  return tensor(Float32Array.from(filters.flat()), { shape: [filters.length, ...kernelSize] })
}

/**
 * Complex Fourier modes of a patch, of shape `(prod(kernelSize), *kernelSize)`.
 *
 * Filter `(k_1, ..., k_d)` is `N^(-1/2) exp(2 pi i sum_j k_j m_j / s_j)` with `N = prod(kernelSize)`, in FFT order
 * of the frequencies with the last dimension varying fastest and without shifting the spatial indices.
 */
export function fftFilters(kernelSize: readonly number[]): Tensor {
  const nFilters = kernelSize.reduce((a, b) => a * b, 1)
  return eye(nFilters, 'complex64')
    .reshape([nFilters, ...kernelSize])
    .ifft(
      kernelSize.map((_, j) => j + 1),
      'ortho',
    )
}

function checkWidth(width: number): void {
  if (!Number.isFinite(width) || width <= 0) throw new Error('width must be finite and positive.')
}

/**
 * Continuous Hann window with unit gain at the origin: `(1 + cos(2 pi coordinate / width)) / 2` inside the
 * full support `width` and zero outside.
 */
export function hannWindow(coordinate: Tensor, width: number): Tensor {
  checkWidth(width)
  const normalized = coordinate.div(width / 2)
  return where(normalized.abs().lt(1), normalized.clamp(-1, 1).mul(Math.PI).cos().add(1).div(2), 0)
}

/**
 * Continuous Gaussian window with unit gain at the origin and full width at half maximum `width`:
 * `exp(-4 log(2) (coordinate / width)^2)`.
 */
export function gaussianWindow(coordinate: Tensor, width: number): Tensor {
  checkWidth(width)
  // beyond this bound the Gaussian is zero in single precision
  const bound = Math.sqrt(3.4028234663852886e38) / 2
  return coordinate
    .div(width / 2)
    .clamp(-bound, bound)
    .square()
    .mul(-Math.LN2)
    .exp()
}

/**
 * Hann window on the radius of scaled coordinates.
 *
 * `coordinates` are broadcastable tensors, one per direction, and `widths` the full support widths along each
 * of them; unequal widths give an ellipsoidal support.
 */
export function radialHannWindow(coordinates: readonly Tensor[], widths: readonly number[]): Tensor {
  if (coordinates.length === 0 || coordinates.length !== widths.length) {
    throw new Error('Must provide nonempty coordinates and matching length widths.')
  }
  widths.forEach(checkWidth)
  const radiusSquared = coordinates
    .map((coordinate, k) =>
      coordinate
        .div(widths[k] / 2)
        .clamp(-1, 1)
        .square(),
    )
    .reduce((a, b) => a.add(b))
  const atDc = radiusSquared.eq(0)
  return where(atDc, 1, hannWindow(where(atDc, 1, radiusSquared).sqrt(), 2))
}
