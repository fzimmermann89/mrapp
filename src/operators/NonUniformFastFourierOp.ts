import { kernelHead, run } from '../backend/device.ts'
import { SpatialDimension } from '../data/SpatialDimension.ts'
import { Tensor, broadcastShapes, broadcastTensors, cat, einsum, isComplex, ones, polar, sizeOf, step, tensor, tidy, zeros } from '../tensor/index.ts'
import type { Shape } from '../tensor/index.ts'
import { padOrCrop } from '../utils/padOrCrop.ts'
import type { KTrajectoryLike } from './CartesianSamplingOp.ts'
import { LinearOperator } from './LinearOperator.ts'

/** Requested accuracy of the interpolation, which sets the width of the kernel. */
const TOLERANCE = 1e-6
/** Largest width of the kernel in grid points. */
const MAX_WIDTH = 16
/** Number of joint images, e.g. coils, that one thread of the spreading kernel sums with the same weights. */
const CHUNK = 4

/** Width in grid points and shape parameter of the "exponential of semicircle" kernel of FINUFFT. */
function kernelParameters(oversampling: number): [width: number, beta: number] {
  let width = Math.ceil(-Math.log(TOLERANCE) / (Math.PI * Math.sqrt(1 - 1 / oversampling)))
  if (oversampling === 2) width = Math.ceil(-Math.log10(TOLERANCE / 10))
  width = Math.min(MAX_WIDTH, Math.max(2, width))
  let betaOverWidth = 0.97 * Math.PI * (1 - 1 / (2 * oversampling))
  if (oversampling === 2) betaOverWidth = { 2: 2.2, 3: 2.26, 4: 2.38 }[width] ?? 2.3
  return [width, betaOverWidth * width]
}

/** Smallest even size of the oversampled grid with prime factors up to five. */
function gridSize(n: number, oversampling: number, width: number): number {
  let size = Math.max(Math.ceil(oversampling * n), 2 * width)
  size += size % 2
  const rough = (m: number): boolean => {
    let rest = m
    for (const p of [2, 3, 5]) while (rest % p === 0) rest /= p
    return rest !== 1
  }
  while (rough(size)) size += 2
  return size
}

/** Reciprocal of the Fourier transform of the kernel at the `n` centred modes of a grid of size `m`. */
function deapodization(n: number, m: number, width: number, beta: number): Float32Array {
  const steps = 2000
  const h = width / 2 / steps
  // Simpson's rule on half of the even kernel
  const nodes = Array.from({ length: steps + 1 }, (_, q) => {
    const z = q / steps
    const simpson = q === 0 || q === steps ? 1 : 2 + 2 * (q % 2)
    return ((2 * simpson * h) / 3) * Math.exp(beta * (Math.sqrt(1 - z * z) - 1))
  })
  return Float32Array.from({ length: n }, (_, i) => {
    const frequency = (2 * Math.PI * (i - (n >> 1)) * h) / m
    return 1 / nodes.reduce((sum, value, q) => sum + value * Math.cos(frequency * q), 0)
  })
}

/** The indices `0, ..., n - 1`. */
const range = (n: number): number[] => Array.from({ length: n }, (_, k) => k)

/** Offsets of the `width ** rank` grid points of a sample. */
const taps = (rank: number, width: number): number[][] => (rank ? taps(rank - 1, width).flatMap((tap) => range(width).map((o) => [...tap, o])) : [[]])

/** Linear position in the grid from the WGSL expressions of the positions along each dimension. */
const linear = (positions: string[]): string => positions.reduce((sum, p, k) => (k ? `(${sum}) * M[${5 + k}] + ${p}` : p), '')

/**
 * WGSL shared by both kernels. The weight of a sample at a grid point is `exp(beta * (sum - rank))` with the sum
 * of `semicircle` of their distances along each dimension. The meta buffer holds from `M[2]` on the number of
 * samples, of joint images and of grid points, and the size of the grid.
 */
const head = (width: number, bindings: string[]): string => `
fn semicircle(distance: f32) -> f32 {
  let z = ${2 / width} * distance;
  return sqrt(max(0.0, 1.0 - z * z));
}
${kernelHead(bindings.map((binding, k) => `@group(0) @binding(${k + 1}) var<storage, ${binding}>;`).join('\n'))}`

/** Kernel interpolating the oversampled grids at the samples: one thread per sample for all joint images. */
const interpolate = (rank: number, width: number, beta: number) => (): string => `
${head(width, ['read> G: array<vec2<f32>', 'read> P: array<f32', 'read> order: array<i32', 'read_write> O: array<vec2<f32>'])}
  var weight: array<array<f32, ${width}>, ${rank}>;
  var index: array<array<i32, ${width}>, ${rank}>;
  for (var k = 0; k < ${rank}; k++) {
    let u = P[i * ${rank} + k];
    let first = i32(ceil(u - ${width / 2}));
    for (var o = 0; o < ${width}; o++) {
      weight[k][o] = exp(${beta} * (semicircle(f32(first + o) - u) - 1.0));
      index[k][o] = (first + o + M[5 + k]) % M[5 + k];
    }
  }
  let batch = (i / M[2]) * M[3];
  for (var b = batch; b < batch + M[3]; b++) {
    var acc = vec2<f32>(0.0);
    ${taps(rank, width)
      .map((tap) => `acc += ${tap.map((o, k) => `weight[${k}][${o}]`).join(' * ')} * G[b * M[4] + ${linear(tap.map((o, k) => `index[${k}][${o}]`))}];`)
      .join('\n    ')}
    O[b * M[2] + order[i]] = acc;
  }
}`

/**
 * Kernel spreading the sorted samples to the oversampled grids: one thread per grid point and `CHUNK` joint images
 * sums the samples whose `width` grid points include it. `start` gives the first sample of each grid cell, by
 * which the samples are sorted, so these are contiguous along the last dimension. A thread per sample would
 * need to add floats atomically, which WebGPU cannot.
 */
const spread = (rank: number, width: number, beta: number) => (): string => {
  const last = rank - 1
  const outer = range(last)
  return `
fn distance(l: i32, u: f32, n: i32) -> f32 {
  let d = f32(l) - u;
  return d - f32(n) * round(d / f32(n));
}
${head(width, ['read> Y: array<vec2<f32>', 'read> P: array<f32', 'read> start: array<i32', 'read_write> O: array<vec2<f32>'])}
  let chunks = (M[3] + ${CHUNK - 1}) / ${CHUNK};
  let separate = i / M[4] / chunks;
  let joint = (i / M[4] % chunks) * ${CHUNK};
  let batch = separate * M[3] + joint;
  let count = min(${CHUNK}, M[3] - joint);
  var rest = i % M[4];
  ${range(rank)
    .reverse()
    .map((k) => `let l${k} = rest % M[${5 + k}]; rest /= M[${5 + k}];`)
    .join('\n  ')}
  let n = M[${5 + last}];
  let low = l${last} - ${width - 1};
  // the first grid points of the samples are low to l${last}, which wraps around in a second part
  var lower = array<i32, 2>(max(low, 0), low + n);
  var upper = array<i32, 2>(l${last} + 1, n);
  var acc: array<vec2<f32>, ${CHUNK}>;
  ${outer.map((k) => `for (var o${k} = 0; o${k} < ${width}; o${k}++) { let c${k} = (l${k} - o${k} + M[${5 + k}]) % M[${5 + k}];`).join('\n  ')}
    let row = separate * M[4] + ${linear([...outer.map((k) => `c${k}`), '0'])};
    for (var part = 0; part < 1 + i32(low < 0); part++) {
      for (var q = start[row + lower[part]]; q < start[row + upper[part]]; q++) {
        let sum = ${range(rank)
          .map((k) => `semicircle(distance(l${k}, P[q * ${rank} + ${k}], M[${5 + k}]))`)
          .join(' + ')};
        let weight = exp(${beta} * (sum - ${rank}.0));
        for (var c = 0; c < count; c++) { acc[c] += weight * Y[(batch - separate + c) * M[2] + q]; }
      }
    }
  ${'}'.repeat(last)}
  for (var c = 0; c < count; c++) { O[(batch + c) * M[4] + i % M[4]] = acc[c]; }
}`
}

/**
 * Non-uniform fast Fourier transform of fixed sample positions by gridding.
 *
 * The image is divided by the Fourier transform of a compact kernel, transformed on an oversampled grid and
 * interpolated at the samples with the kernel (type 2). Type 1 is the exact adjoint: the samples are spread to the
 * grid, transformed and divided by the same weights. The samples are sorted by their grid points, which keeps the
 * memory accesses of both kernels local.
 *
 * The kernel is the "exponential of semicircle" kernel of FINUFFT with a width chosen for an accuracy of `1e-6`. This
 * is the plan behind `NonUniformFastFourierOp`, which handles the layout of images and k-space data.
 */
export class Nufft {
  /** Shape `(separate, rank, samples)` of the sample positions. */
  readonly shape: Shape
  /** Size of the image along the `rank` transformed dimensions. */
  readonly imSize: readonly number[]
  /** Size of the oversampled grid along the transformed dimensions. */
  readonly grid: number[]
  /** The transformed dimensions, which are the last `rank` ones. */
  private readonly dims: number[]
  /** Number of transformed dimensions, and width and shape parameter of the interpolation kernel. */
  private readonly kernel: [rank: number, width: number, beta: number]
  /**
   * Sorted sample positions on the grid, their original order, the first sample of each grid cell and the weights of
   * the deapodization.
   */
  private readonly buffers: { positions: Tensor; order: Tensor; start: Tensor; deapodization: Tensor }

  /**
   * @param omega - Sample positions in radians per pixel, i.e. `-pi` to `pi` over the field of view of the image, in C
   *   order of `shape`.
   * @param shape - `(separate, rank, samples)`: the number of separate trajectories, of transformed dimensions and of
   *   samples per trajectory.
   * @param imSize - Size of the image along the transformed dimensions.
   * @param oversampling - Ratio of the size of the oversampled grid to the size of the image; has to be larger than
   *   one.
   * @param scale - Factor that both transforms are multiplied by.
   */
  constructor(omega: Float64Array, shape: Shape, imSize: readonly number[], oversampling = 2.0, scale = 1) {
    const [nSeparate, rank, nSamples] = shape
    const [width, beta] = kernelParameters(oversampling)
    const grid = imSize.map((n) => gridSize(n, oversampling, width))
    this.shape = shape
    this.imSize = imSize
    this.grid = grid
    this.dims = imSize.map((_, k) => k - rank)
    this.kernel = [rank, width, beta]
    // positions on the grid with the zero frequency in the centre; the cell of a sample is its first grid point
    const unsorted = new Float32Array(nSeparate * nSamples * rank)
    const cell = new Int32Array(nSeparate * nSamples)
    const start = new Int32Array(nSeparate * sizeOf(grid) + 1)
    for (let j = 0; j < cell.length; j++) {
      const separate = Math.floor(j / nSamples)
      cell[j] = separate
      for (let k = 0; k < rank; k++) {
        const u = (omega[(separate * rank + k) * nSamples + (j % nSamples)] / (2 * Math.PI) + 0.5) * grid[k]
        const wrapped = Math.fround(u - grid[k] * Math.floor(u / grid[k]))
        unsorted[j * rank + k] = wrapped
        cell[j] = cell[j] * grid[k] + ((Math.ceil(wrapped - width / 2) + grid[k]) % grid[k])
      }
      start[cell[j] + 1]++
    }
    for (let c = 1; c < start.length; c++) start[c] += start[c - 1]
    const next = start.slice()
    const order = new Int32Array(cell.length)
    const positions = new Float32Array(unsorted.length)
    for (let j = 0; j < cell.length; j++) {
      const q = next[cell[j]]++
      order[q] = j % nSamples
      for (let k = 0; k < rank; k++) positions[q * rank + k] = unsorted[j * rank + k]
    }
    const weight = (n: number, k: number): Tensor => tensor(deapodization(n, grid[k], width, beta), { shape: [n, ...imSize.slice(k + 1).map(() => 1)] })
    this.buffers = {
      positions: tensor(positions),
      order: tensor(order, { shape: [nSeparate, 1, nSamples] }),
      start: tensor(start),
      deapodization: tidy(() => imSize.map(weight).reduce((a, b) => a.mul(b), tensor(scale))),
    }
  }

  /** Meta buffer of the kernels for images or samples of shape `(separate, joint, ...)`. The kernels do not read the last entry. */
  private meta([nSeparate, nJoint]: Shape): Int32Array {
    return Int32Array.of(0, 0, this.shape[2], nJoint, sizeOf(this.grid), ...this.grid, nSeparate)
  }

  /** `transform` of groups of joint images, whose oversampled grids together take at most 256 MB. */
  private grouped(x: Tensor, transform: (group: Tensor) => Tensor): Tensor {
    const size = Math.max(1, Math.floor(2 ** 25 / sizeOf(this.grid)))
    const groups = range(Math.ceil(x.shape[1] / size)).map((g) => x.narrow(1, g * size, Math.min(size, x.shape[1] - g * size)))
    return cat(groups.map((group) => tidy(() => transform(group))), 1)
  }

  /**
   * Evaluate the Fourier transform of images at the samples (type 2): `y_j = scale * sum_n x_n exp(-i omega_j . n)`
   * with `n` centred on the image.
   *
   * @param x - Images of shape `(separate, joint, *imSize)`.
   * @returns Complex samples of shape `(separate, joint, samples)`.
   */
  type2(x: Tensor): Tensor {
    const { positions, order, deapodization } = this.buffers
    return this.grouped(x, (images) => {
      const grid = padOrCrop(images.cast('complex64').mul(deapodization), this.grid, this.dims).fft(this.dims, 'backward', true)
      const out = Tensor.empty([...images.shape.slice(0, 2), this.shape[2]], 'complex64')
      run(
        `nufft:interpolate:${this.kernel}`,
        interpolate(...this.kernel),
        this.meta(images.shape),
        [...[grid, positions, order].map((t) => ({ buffer: t.storage.buffer })), { buffer: out.storage.buffer, write: true }],
        images.shape[0] * this.shape[2],
      )
      return out
    })
  }

  /**
   * Compute images from samples (type 1), the adjoint of `type2`: `x_n = scale * sum_j y_j exp(i omega_j . n)`.
   *
   * @param y - Samples of shape `(separate, joint, samples)`.
   * @returns Complex images of shape `(separate, joint, *imSize)`.
   */
  type1(y: Tensor): Tensor {
    const { positions, order, start, deapodization } = this.buffers
    return this.grouped(y, (samples) => {
      const sorted = samples.cast('complex64').takeAlongDim(order, -1)
      const grid = Tensor.empty([...samples.shape.slice(0, 2), ...this.grid], 'complex64')
      run(
        `nufft:spread:${this.kernel}`,
        spread(...this.kernel),
        this.meta(samples.shape),
        [...[sorted, positions, start].map((t) => ({ buffer: t.storage.buffer })), { buffer: grid.storage.buffer, write: true }],
        samples.shape[0] * Math.ceil(samples.shape[1] / CHUNK) * sizeOf(this.grid),
      )
      return padOrCrop(grid.ifft(this.dims, 'forward', true), this.imSize, this.dims).mul(deapodization)
    })
  }
}

/** A spatial direction by name or as index of the image dimension: `'z'` is -3, `'y'` is -2 and `'x'` is -1. */
export type Direction = 'z' | 'y' | 'x' | -3 | -2 | -1

/** The index of the image dimension of each spelling of a direction. */
const DIRECTIONS: Record<string, number> = { z: -3, y: -2, x: -1, '-3': -3, '-2': -2, '-1': -1 }

/** Geometry of a `NonUniformFastFourierOp`, computed on the host from the trajectory. */
export interface NonUniformSampling {
  /** Image dimensions along which the transform is applied, sorted, as negative indices. */
  directionZyx: number[]
  /** k-space dimensions along which the samples are arranged, as negative indices. */
  dimension210: number[]
  /** Broadcast shape of the trajectory, `(*other, 1, k2, k1, k0)`. */
  trajBroadcastShape: Shape
  /** Image dimensions among the last four that share one trajectory. */
  jointDimsZyx: number[]
  /** k-space dimensions among the last four that share one trajectory. */
  jointDims210: number[]
  /** Shape of the image along `directionZyx`. */
  imSize: number[]
  /** Shape of the encoded k-space along `directionZyx`. */
  kSize: number[]
  /** Positions in radians per pixel in C order of `(separate, directions, samples)`. */
  omega: Float64Array
  /** Oversampling of the grid used for the interpolation. */
  oversampling: number
}

/** The inverse of a permutation given as negative indices of a tensor with `rank` dimensions. */
const inverse = (permutation: number[], rank: number): number[] => {
  const order = permutation.map((d) => d + rank)
  return order.map((_, d) => order.indexOf(d))
}

/**
 * Non-Uniform Fast Fourier Operator.
 *
 * Maps images `(*other, coils, z, y, x)` to k-space data `(*other, coils, k2, k1, k0)` at the positions of a trajectory
 * along up to three directions. The transform is scaled to match the orthonormal FFT for Cartesian trajectories, which
 * differs from packages that scale by the size of the oversampled grid. The trajectory may differ along `other`
 * dimensions.
 *
 * Consider `FourierOp` instead: it detects whether a non-uniform or a regular fast Fourier transform is needed and can
 * be created from k-space data. The operator reads the trajectory during setup and is made with
 * `await NonUniformFastFourierOp.create(...)`.
 */
export class NonUniformFastFourierOp extends LinearOperator {
  /** The adjoint is used as the backward of the forward and the other way round. */
  static override adjointAsBackward = true
  /** Geometry of the transform, computed from the trajectory. */
  readonly sampling: NonUniformSampling
  /** Scaling `1 / sqrt(prod(kSize))`, independent of the oversampling. */
  readonly scale: number
  /** Oversampling of the grid used for the interpolation. */
  readonly oversampling: number
  /** The transform of the flattened data; missing without directions. */
  private readonly plan?: Nufft

  /** Use `NonUniformFastFourierOp.create`. */
  private constructor(sampling: NonUniformSampling) {
    super()
    this.sampling = sampling
    this.oversampling = sampling.oversampling
    this.scale = 1 / Math.sqrt(sizeOf(sampling.kSize))
    const rank = sampling.directionZyx.length
    if (rank) {
      const nSamples = sizeOf(sampling.dimension210.map((d) => sampling.trajBroadcastShape.at(d)!))
      const shape = [sampling.omega.length / rank / nSamples, rank, nSamples]
      this.plan = new Nufft(sampling.omega, shape, sampling.imSize, sampling.oversampling, this.scale)
    }
  }

  /**
   * Create the operator for a trajectory.
   *
   * @param direction - The directions (`'x'`, `'y'`, `'z'` or -1, -2, -3) along which the non-uniform transform is
   *   applied. Without directions the operator is the identity.
   * @param reconMatrix - Size of the reconstructed image. Of a `SpatialDimension` only the values of the directions are
   *   used; otherwise a list with one entry per direction, in the order of `direction`.
   * @param encodingMatrix - Size of the encoded k-space, in the same form. The trajectory is in units of its k-space
   *   points.
   * @param traj - The k-space trajectory at which the frequencies are sampled, with components of shape
   *   `(*other, 1, k2, k1, k0)`.
   * @param oversampling - Oversampling of the grid used for the interpolation. Any value larger than one works; zero
   *   selects the default of two.
   * @returns The operator.
   * @throws If directions repeat, if `oversampling` is not larger than one, if the matrices do not have one entry per
   *   direction, or if the trajectory does not vary along as many k-space dimensions as there are directions.
   */
  static async create(
    direction: readonly Direction[],
    reconMatrix: SpatialDimension | readonly number[],
    encodingMatrix: SpatialDimension | readonly number[],
    traj: KTrajectoryLike,
    oversampling = 2.0,
  ): Promise<NonUniformFastFourierOp> {
    const unsorted = direction.map((d) => DIRECTIONS[d])
    const directionIndex = unsorted.map((_, i) => i).sort((a, b) => unsorted[a] - unsorted[b])
    const directionZyx = directionIndex.map((i) => unsorted[i])
    if (direction.length !== new Set(directionZyx).size) throw new Error(`Directions must be unique. Normalized directions are [${directionZyx}]`)
    const sampling: NonUniformSampling = {
      directionZyx,
      dimension210: [],
      trajBroadcastShape: [],
      jointDimsZyx: [],
      jointDims210: [],
      imSize: [],
      kSize: [],
      omega: new Float64Array(0),
      oversampling: oversampling || 2.0,
    }
    if (!directionZyx.length) return new NonUniformFastFourierOp(sampling)
    if (sampling.oversampling <= 1) throw new Error('oversampling has to be larger than one')

    const all = [traj.kz, traj.ky, traj.kx]
    const trajectory = directionZyx.map((d) => all[d + 3])
    // the k-space dimensions along which the trajectory is not singleton
    let dimension210 = [-3, -2, -1].filter((dim) => trajectory.some((ks) => ks.shape.at(dim)! > 1))
    // e.g. for single shot acquisitions there are fewer such dimensions than directions: add singleton dimensions
    for (const dim of [-1, -2, -3]) {
      if (directionZyx.length === dimension210.length) break
      if (!dimension210.includes(dim) && all.every((ks) => ks.shape.at(dim) === 1)) dimension210.push(dim)
    }
    dimension210 = dimension210.sort((a, b) => a - b)
    if (directionZyx.length !== dimension210.length) {
      throw new Error(`Mismatch between number of nufft directions [${directionZyx}] and dims [${dimension210}]`)
    }
    const along = (matrix: SpatialDimension | readonly number[], name: string): number[] => {
      if (matrix instanceof SpatialDimension) return directionZyx.map((d) => matrix.zyx.at(d)!)
      if (matrix.length !== directionZyx.length) throw new Error(`${name} should have ${directionZyx.length} entries but has ${matrix.length}`)
      return directionIndex.map((i) => matrix[i])
    }
    sampling.imSize = along(reconMatrix, 'reconMatrix')
    sampling.kSize = along(encodingMatrix, 'encodingMatrix')
    sampling.dimension210 = dimension210

    const shape = broadcastShapes(...trajectory.map((ks) => ks.shape))
    shape[shape.length - 4] = directionZyx.length
    sampling.trajBroadcastShape = shape
    // positions as (separate, directions, samples), where the direction takes the place of the coil dimension
    const keepDims = [-4, ...dimension210]
    const separate = range(shape.length)
      .map((d) => d - shape.length)
      .filter((d) => !keepDims.includes(d))
    const positions = tidy(() =>
      cat(broadcastTensors(...trajectory.map((ks) => ks.cast('float32'))), -4)
        .permute([...separate, ...keepDims])
        .reshape([-1, directionZyx.length, sizeOf(dimension210.map((d) => shape.at(d)!))]),
    )
    const nSamples = positions.shape[2]
    sampling.omega = new Float64Array(await positions.data()).map((k, i) => (k * 2 * Math.PI) / sampling.kSize[Math.floor(i / nSamples) % directionZyx.length])
    positions.dispose()

    // Data is rearranged into (separate, joint, transformed) dimensions: the trajectory changes along the
    // separate and is shared along the joint dimensions. The coil dimension -4 is always joint.
    sampling.jointDims210 = [...[-3, -2, -1].filter((d) => !dimension210.includes(d) && shape.at(d) === 1), -4]
    const trajShape = all.map((ks) => ks.shape.slice(-3))
    const jointZyx = [-3, -2, -1].filter((dzyx) => {
      if (directionZyx.includes(dzyx)) return false
      const nonSingleton = range(3).filter((d210) => trajShape[dzyx + 3][d210] > 1)
      return nonSingleton.every((d) => directionZyx.every((direction) => trajShape[direction + 3][d] === 1))
    })
    sampling.jointDimsZyx = [...jointZyx, -4]
    return new NonUniformFastFourierOp(sampling)
  }

  /**
   * Get the separate and joint dimensions for data with `rank` dimensions.
   *
   * The trajectory changes along the separate dimensions and is shared along the joint ones, such as the coils.
   *
   * @param rank - Number of dimensions of the data.
   * @returns The separate dimensions in image space, the permutation of image data to (separate, joint, transformed),
   *   the separate dimensions in k-space and the permutation of k-space data, all as negative indices.
   */
  separateJointDimensions(rank: number): [sepZyx: number[], permuteZyx: number[], sep210: number[], permute210: number[]] {
    const { trajBroadcastShape, jointDimsZyx, jointDims210, directionZyx, dimension210 } = this.sampling
    const dims = range(rank).map((d) => d - rank)
    const jointOther = dims.filter((d) => d < -4 && (-d > trajBroadcastShape.length || trajBroadcastShape.at(d) === 1))
    const sepZyx = dims.filter((d) => ![...jointOther, ...jointDimsZyx, ...directionZyx].includes(d))
    const sep210 = dims.filter((d) => ![...jointOther, ...jointDims210, ...dimension210].includes(d))
    return [sepZyx, [...sepZyx, ...jointOther, ...jointDimsZyx, ...directionZyx], sep210, [...sep210, ...jointOther, ...jointDims210, ...dimension210]]
  }

  /**
   * Apply the non-uniform fast Fourier transform from image space to k-space (type 2).
   *
   * @param x - Coil images with shape `(*other, coils, z, y, x)`.
   * @returns k-space data at the positions of the trajectory with shape `(*other, coils, k2, k1, k0)`.
   */
  forward(x: Tensor): Tensor {
    if (!this.plan) return x
    const { trajBroadcastShape, dimension210, imSize } = this.sampling
    const [sepZyx, permuteZyx, , permute210] = this.separateJointDimensions(x.rank)
    const permuted = x.permute(permuteZyx)
    const unflattenShape = permuted.shape.slice(0, -imSize.length)
    const samples = this.plan.type2(permuted.reshape([sizeOf(permuted.shape.slice(0, sepZyx.length)), -1, ...imSize]))
    return samples.reshape([...unflattenShape, ...dimension210.map((d) => trajBroadcastShape.at(d)!)]).permute(inverse(permute210, x.rank))
  }

  /**
   * Apply the adjoint non-uniform fast Fourier transform from k-space to image space (type 1).
   *
   * @param y - k-space data at the positions of the trajectory with shape `(*other, coils, k2, k1, k0)`.
   * @returns Coil images on the Cartesian grid with shape `(*other, coils, z, y, x)`.
   */
  adjoint(y: Tensor): Tensor {
    if (!this.plan) return y
    const { dimension210, imSize } = this.sampling
    const [, permuteZyx, sep210, permute210] = this.separateJointDimensions(y.rank)
    const permuted = y.permute(permute210)
    const unflattenOtherShape = permuted.shape.slice(0, -dimension210.length - 1)
    const image = this.plan.type1(permuted.reshape([sizeOf(permuted.shape.slice(0, sep210.length)), -1, this.plan.shape[2]]))
    return image.reshape([...unflattenOtherShape, -1, ...imSize]).permute(inverse(permuteZyx, y.rank))
  }

  /**
   * Return the Toeplitz Gram operator `F^H W F`.
   *
   * @param options.weight - Optional density compensation or k-space weights `W`, as a tensor or an object such as
   *   `DcfData` holding them in `data`. They have to be real.
   * @param options.subspace - Optional temporal subspace basis of shape `(timepoints, coefficients)`, or an object such
   *   as a `PCACompressionOp` whose `compressionMatrix` is its adjoint. The Gram operator then acts on coefficient
   *   images.
   * @param options.subspaceDim - Dimension of the coefficients in the input and output if `subspace` is given. 0 by
   *   default.
   * @returns A `NonUniformFastFourierOpGramOp`, or with a subspace a `SubspaceNonUniformFastFourierOpGramOp`.
   */
  toeplitz(options: { weight?: Tensor | { data: Tensor }; subspace?: Tensor | { compressionMatrix: Tensor }; subspaceDim?: number } = {}): LinearOperator {
    if (options.subspace === undefined) return new NonUniformFastFourierOpGramOp(this, options.weight)
    return new SubspaceNonUniformFastFourierOpGramOp(this, options.subspace, options.weight, options.subspaceDim)
  }

  /** The unweighted Toeplitz Gram operator `F^H F`. Each access builds a new kernel. */
  override get gram(): LinearOperator {
    return this.toeplitz()
  }
}

/**
 * Enforce hermitian symmetry on a kernel along its last `rank` dimensions: the mean of the kernel and its complex
 * conjugate mirrored at index zero.
 *
 * @param kernel - Kernel with the zero lag at index zero of each of the last `rank` dimensions.
 * @param rank - Number of dimensions of the symmetry.
 * @returns The full hermitian kernel in the shape of `kernel`.
 */
export function symmetrize(kernel: Tensor, rank: number): Tensor {
  const flipped = range(rank).reduce((x, k) => x.flip(k - rank).roll(1, k - rank), kernel)
  return kernel.add(flipped.conj()).mul(0.5)
}

/**
 * Calculate the convolution kernel of the Gram operator of a non-uniform Fourier transform.
 *
 * @param weight - Real weights of shape `(separate, joint, samples)`: ones or density compensation weights.
 * @param omega - Sample positions in radians per pixel in C order of `shape`.
 * @param shape - `(separate, rank, samples)`.
 * @param reconShape - Shape of the reconstructed image along the `rank` transformed dimensions.
 * @returns Real kernel of shape `(separate, joint, *(2 * reconShape))`, already in Fourier space.
 * @throws If the weights are complex.
 */
export function gramNufftKernel(weight: Tensor, omega: Float64Array, shape: Shape, reconShape: readonly number[]): Tensor {
  const rank = shape[1]
  if (isComplex(weight.dtype)) throw new Error('Only real weights are supported')
  return tidy(() => {
    const plan = new Nufft(omega, shape, reconShape)
    const positions = tensor(Float32Array.from(omega), { shape })
    // Two adjoint transforms per dimension instead of one of twice the size in all dimensions save memory. The
    // samples are shifted by `shifts` pixels, which gives the non-negative and then the negative lags.
    const part = (shifts: number[]): Tensor => {
      const dim = shifts.length - rank
      if (dim === 0) {
        const phase = einsum('separate rank samples, rank -> separate samples', positions, tensor(shifts, { dtype: 'float32' }))
        return plan.type1(polar(weight, phase.unsqueeze(1)))
      }
      return tidy(() => {
        const n = reconShape[shifts.length]
        const [positive, negative] = [part([...shifts, n >> 1]), part([...shifts, -((n + 1) >> 1)])]
        const gap = zeros(positive.shape.with(positive.rank + dim, 1), 'complex64')
        return cat([positive, gap, negative.narrow(dim, 1, n - 1)].filter((t) => t.shape.at(dim)), dim)
      })
    }
    // the real part of the transform is the transform of the hermitian part, see `symmetrize`
    return part([])
      .fft(range(rank).map((k) => k - rank))
      .real()
  })
}

/**
 * Weights `(separate, joint, samples)` of the samples of `nufftOp`, the shape and the permutation to restore the other
 * dimensions.
 */
function flatWeight(nufftOp: NonUniformFastFourierOp, weight?: Tensor | { data: Tensor }): [Tensor, Shape, number[]] {
  const { trajBroadcastShape, dimension210 } = nufftOp.sampling
  const shape = [...trajBroadcastShape.slice(0, -4), 1, ...trajBroadcastShape.slice(-3)]
  let values = ones(shape)
  if (weight) values = (weight instanceof Tensor ? weight : weight.data).expand(shape)
  const [, permuteZyx, sep210, permute210] = nufftOp.separateJointDimensions(shape.length)
  const permuted = values.permute(permute210)
  const nSamples = sizeOf(dimension210.map((d) => shape.at(d)!))
  const flat = permuted.reshape([sizeOf(permuted.shape.slice(0, sep210.length)), -1, nSamples])
  return [flat, permuted.shape.slice(0, -dimension210.length - 1), inverse(permuteZyx, shape.length)]
}

/** Zero padding at the end to twice the size along `dims`, or the cropping back for `sign = -1`. */
function padEnd(x: Tensor, dims: readonly number[], sizes: readonly number[], sign = 1): Tensor {
  return x.pad(range(-Math.min(...dims)).map((k) => [0, sign * (sizes[dims.indexOf(k + Math.min(...dims))] ?? 0)]))
}

/**
 * Gram operator `NUFFT.H @ NUFFT` of a `NonUniformFastFourierOp`.
 *
 * Uses a convolution, implemented as a multiplication in Fourier space of an image zero padded to twice its size
 * (Toeplitz embedding), instead of the adjoint after the forward. Use `NonUniformFastFourierOp.gram` or `toeplitz` to
 * create it.
 */
export class NonUniformFastFourierOpGramOp extends LinearOperator {
  /** The operator is its own backward. */
  static override adjointAsBackward = true
  /** Real kernel in Fourier space, or `null` if there is no transform. */
  readonly kernel: Tensor | null = null
  /** Image dimensions along which the transform is applied. */
  private readonly dims: number[]
  /** Shape of the image along `dims`. */
  private readonly reconShape: number[]

  /**
   * @param nufftOp - The non-uniform fast Fourier operator to calculate the Gram operator for.
   * @param weight - Optional real density compensation weights `W`, as a tensor or an object holding them in `data`.
   *   With them the operator is `F^H W F`.
   */
  constructor(nufftOp: NonUniformFastFourierOp, weight?: Tensor | { data: Tensor }) {
    super()
    this.dims = nufftOp.sampling.directionZyx
    this.reconShape = nufftOp.sampling.imSize
    if (!this.dims.length) return
    this.kernel = tidy(() => {
      const [flat, otherShape, unpermute] = flatWeight(nufftOp, weight)
      const kernel = gramNufftKernel(flat, nufftOp.sampling.omega, [flat.shape[0], this.dims.length, flat.shape[2]], this.reconShape)
      return kernel
        .reshape([...otherShape, -1, ...kernel.shape.slice(-this.dims.length)])
        .permute(unpermute)
        .mul(nufftOp.scale ** 2)
    })
  }

  /** Expected shape of the image, with one for directions without transform. */
  get reconMatrix(): SpatialDimension {
    return SpatialDimension.fromZYX([-3, -2, -1].map((d) => this.reconShape[this.dims.indexOf(d)] ?? 1) as [number, number, number])
  }

  /**
   * Apply the Gram operator `NUFFT.H @ NUFFT` by a convolution with the precomputed kernel.
   *
   * @param x - Coil images with shape `(*other, coils, z, y, x)`.
   * @returns Images of the same shape.
   */
  forward(x: Tensor): Tensor {
    if (this.kernel === null) return x
    const kernel = this.kernel
    const spectrum = (): Tensor => padEnd(x, this.dims, this.reconShape).fft(this.dims).mul(kernel)
    return tidy(() => padEnd(spectrum().ifft(this.dims), this.dims, this.reconShape, -1).copy())
  }

  /**
   * Apply the Gram operator, which is self-adjoint.
   *
   * @param x - Coil images with shape `(*other, coils, z, y, x)`.
   * @returns Images of the same shape.
   */
  adjoint(x: Tensor): Tensor {
    return this.forward(x)
  }

  /** The adjoint, which is the operator itself. */
  override get H(): this {
    return this
  }
}

/**
 * Subspace Gram operator of a `NonUniformFastFourierOp`.
 *
 * Acts on the coefficient images of a temporal subspace and applies the compressed normal operator of a non-uniform
 * Fourier encoding whose trajectory changes over time. The Toeplitz kernel is computed once at construction.
 *
 * Restricted to the common MRF case: exactly one separate trajectory dimension, which is the time.
 */
export class SubspaceNonUniformFastFourierOpGramOp extends LinearOperator {
  /** The operator is its own backward. */
  static override adjointAsBackward = true
  /** Kernel `(coefficients, coefficients, z, y, x)` in Fourier space, or `null` if there is no transform. */
  readonly kernel: Tensor | null = null
  /** Image dimensions along which the transform is applied. */
  private readonly dims: number[]
  /** Shape of the image along `dims`. */
  private readonly reconShape: number[]
  /** Dimension of the coefficients in the images. */
  private readonly subspaceDim: number

  /**
   * @param nufftOp - The non-uniform Fourier operator defining the trajectory and the geometry.
   * @param subspaceBasis - Temporal subspace basis of shape `(timepoints, coefficients)`, or an object such as a
   *   `PCACompressionOp` whose `compressionMatrix` is its adjoint.
   * @param weight - Optional real density compensation or k-space weights `W`. With them the operator is the compressed
   *   `F^H W F`.
   * @param subspaceDim - Dimension of the coefficients in the input and output.
   * @throws If the trajectory varies along more than one separate dimension, if the basis has batch dimensions that are
   *   not singleton, or if its number of time points differs from that of the trajectory.
   */
  constructor(nufftOp: NonUniformFastFourierOp, subspaceBasis: Tensor | { compressionMatrix: Tensor }, weight?: Tensor | { data: Tensor }, subspaceDim = 0) {
    super()
    this.dims = nufftOp.sampling.directionZyx
    this.reconShape = nufftOp.sampling.imSize
    this.subspaceDim = subspaceDim
    const rank = this.dims.length
    if (!rank) return
    const [, , sep210] = nufftOp.separateJointDimensions(nufftOp.sampling.trajBroadcastShape.length)
    if (sep210.length > 1) throw new Error('SubspaceNonUniformFastFourierOpGramOp currently only supports a single varying separate dimension.')
    this.kernel = tidy(() => {
      let basis = subspaceBasis instanceof Tensor ? subspaceBasis : subspaceBasis.compressionMatrix.adjoint()
      if (basis.rank > 2) basis = basis.squeeze(range(basis.rank - 2))
      if (basis.rank > 2) throw new Error(`Basis cannot contain non-singleton batch dimensions; got shape [${basis.shape}].`)
      if (basis.rank === 1) basis = basis.unsqueeze(-1)
      const [flat] = flatWeight(nufftOp, weight)
      const [nTimepoints, , nSamples] = flat.shape
      if (basis.shape[0] !== nTimepoints) {
        throw new Error(`subspaceBasis has ${basis.shape[0]} time points, but the trajectory varies over ${nTimepoints}.`)
      }
      const shape = [-3, -2, -1].map((d) => (this.dims.includes(d) ? 2 * this.reconShape[this.dims.indexOf(d)] : 1))
      let kernel = zeros([basis.shape[1], basis.shape[1], ...shape], 'complex64')
      for (let t = 0; t < nTimepoints; t++) {
        // `step` frees the previous sum, so only one kernel and one term are alive
        kernel = step(kernel, (sum) => {
          const omega = nufftOp.sampling.omega.subarray(t * rank * nSamples, (t + 1) * rank * nSamples)
          const current = gramNufftKernel(flat.narrow(0, t, 1), omega, [1, rank, nSamples], this.reconShape).index(0, 0)
          const weights = basis.select(0, t).mul(nufftOp.scale)
          return sum.add(einsum('a, b, ... -> a b ...', weights.conj(), weights, current).reshape(sum.shape))
        })
      }
      return kernel
    })
  }

  /**
   * Number of compressed coefficient channels.
   *
   * @throws If there is no direction with a non-uniform transform.
   */
  get nCoefficients(): number {
    if (this.kernel === null) throw new Error('nCoefficients is undefined if there are no NUFFT axes.')
    return this.kernel.shape[0]
  }

  /** Expected shape of the image, with one for directions without transform. */
  get reconMatrix(): SpatialDimension {
    return SpatialDimension.fromZYX([-3, -2, -1].map((d) => this.reconShape[this.dims.indexOf(d)] ?? 1) as [number, number, number])
  }

  /**
   * Apply the compressed Toeplitz Gram operator.
   *
   * @param x - Subspace coefficient images with the coefficients along `subspaceDim`.
   * @returns Coefficient images of the same shape.
   * @throws If the number of coefficients of `x` differs from that of the basis.
   */
  forward(x: Tensor): Tensor {
    if (this.kernel === null) return x
    const coefficients = x.moveaxis(this.subspaceDim, 0)
    if (coefficients.shape[0] !== this.nCoefficients) {
      throw new Error(`Input has ${coefficients.shape[0]} coefficients along subspaceDim=${this.subspaceDim}, expected ${this.nCoefficients}.`)
    }
    const kernel = this.kernel
    return tidy(() => {
      const spectrum = padEnd(coefficients, this.dims, this.reconShape).fft(this.dims)
      const mixed = einsum('coeff_out coeff_in ..., coeff_in ... -> coeff_out ...', kernel.cast('complex64'), spectrum)
      return padEnd(mixed.ifft(this.dims), this.dims, this.reconShape, -1).copy().moveaxis(0, this.subspaceDim)
    })
  }

  /**
   * Apply the compressed Toeplitz Gram operator, which is self-adjoint.
   *
   * @param x - Subspace coefficient images with the coefficients along `subspaceDim`.
   * @returns Coefficient images of the same shape.
   */
  adjoint(x: Tensor): Tensor {
    return this.forward(x)
  }

  /** The adjoint, which is the operator itself. */
  override get H(): this {
    return this
  }
}
