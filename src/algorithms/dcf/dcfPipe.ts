import { sizeOf, tensor } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'

/** Width in grid points of the spreading kernel, which is the kernel of FINUFFT for a tolerance of 1e-6. */
const WIDTH = 7
/** Band limit of the prolate spheroidal kernel. */
const BETA = Math.PI * WIDTH * 0.75 - 0.05
/** Number of intervals of the lookup table of the kernel, which is interpolated linearly. */
const TABLE_SIZE = 2 ** 14
/** Smallest normal float32, the lower bound of the denominators. */
const TINY = 1.1754943508222875e-38
/** The tabulated kernel, computed when first needed. */
let kernelTable: Float64Array | undefined

/**
 * The spreading kernel at `TABLE_SIZE + 1` equidistant points from its centre to the end of its support.
 *
 * The kernel is the prolate spheroidal wave function of order zero with band limit `BETA`. Its coefficients in
 * the even normalised Legendre polynomials are the eigenvector of the smallest eigenvalue of a symmetric
 * tridiagonal matrix, found by inverse iteration.
 */
function tabulateKernel(): Float64Array {
  const terms = 48
  const degree = (i: number): number => 2 * i
  const diagonal = Array.from({ length: terms }, (_, i) => {
    const k = degree(i)
    return k * (k + 1) + (BETA ** 2 * (2 * k * (k + 1) - 1)) / ((2 * k + 3) * (2 * k - 1))
  })
  const offDiagonal = Array.from({ length: terms }, (_, i) => {
    const k = degree(i)
    return (BETA ** 2 * (k + 2) * (k + 1)) / ((2 * k + 3) * Math.sqrt((2 * k + 1) * (2 * k + 5)))
  })
  let coefficients = new Array<number>(terms).fill(1)
  const pivots = new Array<number>(terms)
  for (let iteration = 0; iteration < 50; iteration++) {
    // solve the tridiagonal system by elimination and back substitution
    const solution = [...coefficients]
    pivots[0] = diagonal[0]
    for (let i = 1; i < terms; i++) {
      const factor = offDiagonal[i - 1] / pivots[i - 1]
      pivots[i] = diagonal[i] - factor * offDiagonal[i - 1]
      solution[i] -= factor * solution[i - 1]
    }
    solution[terms - 1] /= pivots[terms - 1]
    for (let i = terms - 2; i >= 0; i--) solution[i] = (solution[i] - offDiagonal[i] * solution[i + 1]) / pivots[i]
    const norm = Math.hypot(...solution)
    coefficients = solution.map((value) => value / norm)
  }
  const evaluate = (z: number): number => {
    let [previous, current, sum] = [1, z, coefficients[0] * Math.sqrt(0.5)]
    for (let k = 1; k < 2 * terms - 1; k++) {
      if (k % 2 === 0) sum += coefficients[k / 2] * Math.sqrt(k + 0.5) * current
      ;[previous, current] = [current, ((2 * k + 1) * z * current - k * previous) / (k + 1)]
    }
    return sum
  }
  const centre = evaluate(0)
  return Float64Array.from({ length: TABLE_SIZE + 1 }, (_, q) => evaluate(q / TABLE_SIZE) / centre)
}

/**
 * Pipe density compensation of one trajectory on the host.
 *
 * `coordinates` holds the positions of all samples along one to three directions in units of the encoded grid
 * with the sizes `sizes`. Returns one positive weight per sample, without normalisation.
 */
function pipeWeights(coordinates: readonly ArrayLike<number>[], sizes: readonly number[], nIterations = 10, oversampling = 2.0): Float64Array {
  const table = (kernelTable ??= tabulateKernel())
  const nSamples = coordinates[0].length
  // missing leading directions are grids of a single point
  const lead = 3 - sizes.length
  const gridShape = [1, 1, 1]
  const widths = [1, 1, 1]
  const cells = new Int32Array(nSamples * 3 * WIDTH)
  const kernel = new Float32Array(nSamples * 3 * WIDTH).fill(1)
  let stride = 1
  for (let k = sizes.length - 1; k >= 0; k--) {
    const n = Math.max(32, Math.ceil(oversampling * sizes[k]))
    gridShape[lead + k] = n
    widths[lead + k] = WIDTH
    for (let s = 0; s < nSamples; s++) {
      const turns = coordinates[k][s] / sizes[k] + 0.5
      const position = (turns - Math.floor(turns)) * n
      const first = Math.ceil(position - WIDTH / 2)
      for (let o = 0; o < WIDTH; o++) {
        const at = (s * 3 + lead + k) * WIDTH + o
        const t = (Math.abs(first + o - position) / (WIDTH / 2)) * TABLE_SIZE
        const q = Math.min(Math.floor(t), TABLE_SIZE - 1)
        cells[at] = ((first + o + n) % n) * stride
        kernel[at] = table[q] + (t - q) * (table[q + 1] - table[q])
      }
    }
    stride *= n
  }
  const grid = new Float64Array(sizeOf(gridShape))
  const weight = new Float64Array(nSamples).fill(1)
  /** Spread the weights to the grid, or divide them by the magnitude of the grid interpolated at the samples. */
  const sweep = (spread: boolean): void => {
    for (let s = 0; s < nSamples; s++) {
      const [b2, b1, b0] = [s * 3 * WIDTH, (s * 3 + 1) * WIDTH, (s * 3 + 2) * WIDTH]
      let interpolated = 0
      for (let o2 = 0; o2 < widths[0]; o2++) {
        for (let o1 = 0; o1 < widths[1]; o1++) {
          const cell = cells[b2 + o2] + cells[b1 + o1]
          const factor = kernel[b2 + o2] * kernel[b1 + o1]
          if (spread) for (let o0 = 0; o0 < widths[2]; o0++) grid[cell + cells[b0 + o0]] += factor * kernel[b0 + o0] * weight[s]
          else for (let o0 = 0; o0 < widths[2]; o0++) interpolated += factor * kernel[b0 + o0] * grid[cell + cells[b0 + o0]]
        }
      }
      if (!spread) weight[s] /= Math.max(Math.abs(interpolated), TINY)
    }
  }
  for (let iteration = 0; iteration < nIterations; iteration++) {
    grid.fill(0)
    sweep(true)
    sweep(false)
  }
  return weight
}

/**
 * Calculate positive real Pipe density compensation [1].
 *
 * Iterates `w <- w / |G^H G w|`, starting from ones, where `G` spreads the samples onto a periodic Cartesian grid
 * with the kernel that FINUFFT uses for a tolerance of 1e-6. Only spreading and interpolation are used, without
 * FFTs or deconvolution. The computation runs on the host in double precision, after reading the trajectory back.
 *
 * The weights are scaled such that the samples of a fully sampled Cartesian grid have a weight of one. The Python
 * package instead scales the weights of each trajectory to sum to the product of the encoding matrix.
 *
 * References:
 * - [1] Pipe JG, Menon P (1999) Sampling density compensation in MRI: Rationale and an iterative numerical
 *   solution. Magn. Reson. Med. 41, 179-186.
 *
 * @param traj - Float32 coordinates in units of the encoded grid, shape `(*batch, directions, k2, k1, k0)` with one
 *   to three directions. Leading dimensions are independent trajectories. An unbatched input can omit leading
 *   singleton sample axes, e.g. `(directions, k1, k0)`.
 * @param encodingMatrix - Encoded matrix sizes in the order of the coordinate directions. The coordinates have
 *   these periods. Each given direction contributes to the normalization, also a constant one.
 * @param options.nIterations - Number of reciprocal iterations, at least one. Default 10.
 * @param options.oversampling - Size of the grid relative to the encoding matrix, at least one. Each grid axis has
 *   `max(32, ceil(oversampling * size))` points; the minimum accommodates the support of the kernel. Default 2.
 * @returns Weights of shape `(*batch, k2, k1, k0)`. Omitted singleton sample axes stay omitted.
 * @throws If the number of directions does not match `encodingMatrix`, an option is out of range, the trajectory
 *   is not finite float32, or the weights are not finite and positive.
 */
export async function dcfPipe(traj: Tensor, encodingMatrix: readonly number[], options: { nIterations?: number; oversampling?: number } = {}): Promise<Tensor> {
  const { nIterations = 10, oversampling = 2.0 } = options
  const sizes = [...encodingMatrix]
  const directionDim = Math.max(traj.rank - 4, 0)
  if (sizes.length < 1 || sizes.length > 3 || traj.rank < 2 || traj.shape[directionDim] !== sizes.length) {
    throw new Error('Expected one to three coordinate directions matching encodingMatrix.')
  }
  if (sizes.some((size) => size < 1)) throw new Error('encodingMatrix sizes must be positive.')
  if (nIterations < 1 || !Number.isFinite(oversampling) || oversampling < 1) {
    throw new Error('nIterations must be positive and oversampling must be finite and at least one.')
  }
  if (traj.dtype !== 'float32' || !traj.size) throw new Error('traj must contain finite float32 coordinates.')
  const values = await traj.data()
  if (!values.every(Number.isFinite)) throw new Error('traj must contain finite float32 coordinates.')
  const nSamples = sizeOf(traj.shape.slice(directionDim + 1))
  const nBatch = sizeOf(traj.shape.slice(0, directionDim))
  // the samples of a fully sampled Cartesian grid get a weight of one: the kernel is separable and the weight after
  // one iteration is the reciprocal of the summed kernel of all samples close to a sample
  const normalization = sizes.reduce((product, size) => {
    const cartesian = pipeWeights([Float32Array.from({ length: size }, (_, i) => i - size / 2)], [size], 1, oversampling)
    return (product * cartesian.reduce((sum, w) => sum + 1 / w, 0)) / size
  }, 1)
  const result = new Float32Array(nBatch * nSamples)
  for (let b = 0; b < nBatch; b++) {
    const coordinates = sizes.map((_, k) => values.subarray((b * sizes.length + k) * nSamples, (b * sizes.length + k + 1) * nSamples))
    result.set(
      pipeWeights(coordinates, sizes, nIterations, oversampling).map((w) => w * normalization),
      b * nSamples,
    )
  }
  if (!result.every((w) => Number.isFinite(w) && w > 0)) throw new Error('Pipe density compensation did not produce finite positive weights.')
  return tensor(result, { shape: traj.shape.toSpliced(directionDim, 1) })
}
