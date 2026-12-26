import { Rotation } from '../data/Rotation.ts'
import { SpatialDimension } from '../data/SpatialDimension.ts'
import { SparseMatrix, Tensor, broadcastShapes, item, linspace, sizeOf, stack, tensor, tidy, tidyAsync } from '../tensor/index.ts'
import type { NestedArray, Own, Shape } from '../tensor/index.ts'
import { SliceProfileBase, SliceSmoothedRectangular } from '../utils/sliceProfiles.ts'
import { LinearOperator } from './LinearOperator.ts'

/** A function of one tensor, such as a slice profile evaluated at positions. */
type TensorFunction = (x: Tensor) => Tensor
/** A slice profile as a function or as a profile of `utils/sliceProfiles`. */
type SliceProfile = TensorFunction | SliceProfileBase

/** Entries of a sparse matrix: row, column and value of each entry and the shape of the matrix. */
export interface SparseEntries {
  /** Row index of each entry. */
  rows: Int32Array
  /** Column index of each entry. */
  columns: Int32Array
  /** Value of each entry. */
  values: Float32Array
  /** Number of rows and columns of the matrix. */
  shape: readonly [number, number]
}

/** Options of `SliceProjectionOp.create`. */
export interface SliceProjectionOptions {
  /** Shape of the resulting 2D slice; only y and x are used. Defaults to the largest input dimension in both. */
  outputShape?: SpatialDimension
  /** Rotation that describes the orientation of the plane. Defaults to the identity. */
  sliceRotation?: Rotation
  /**
   * Offset of the plane perpendicular to the plane from the center of the volume, in voxels. The center lies between
   * voxels for even sizes: for 4 voxels between voxel 1 and 2. Zero by default.
   */
  sliceShift?: number | Tensor
  /** Additional offset of the rotated plane in the (z, y, x) coordinates of the volume. */
  globalOffset?: SpatialDimension<Tensor | number>
  /**
   * Relative intensity of the slice profile at a position relative to the nominal center of the profile, as a function,
   * a profile of `utils/sliceProfiles` or nested arrays of those. A number is the width of a rectangular profile. By
   * default a rectangular profile with a width of 2 voxels.
   */
  sliceProfile?: NestedArray<SliceProfile> | number
  /**
   * Which products get their sparse matrix at construction: `'forward'`, `'adjoint'` or `'both'` (default). The other
   * matrix is built when it is first needed. Both matrices take more memory but make both operations fast.
   */
  optimizeFor?: 'forward' | 'adjoint' | 'both'
}

/** A slice profile as a function of the position. */
const asFunction = (profile: SliceProfile): TensorFunction => (profile instanceof SliceProfileBase ? (x) => profile.forward(x) : profile)

/** Shape of a nested array of slice profiles; empty for a single profile. */
function nestedShape(value: NestedArray<SliceProfile>): number[] {
  if (!Array.isArray(value)) return []
  return [value.length, ...nestedShape(value[0])]
}

/**
 * Slice Projection Operator.
 *
 * Samples a slice with a given rotation and shift (relative to the center of the volume) from a 3D volume
 * `(*other, z, y, x)` according to a slice profile, e.g. to describe the slice selection of a 2D sequence. The
 * projection is a sparse matrix multiplication.
 *
 * Rotation, shift, global offset and profile can have batch dimensions. These broadcast and are added in front: the
 * result is `(*batch, *other, 1, y, x)`. Different settings for different batches of the volume are not supported;
 * create several operators for that. Operators are created with the asynchronous `SliceProjectionOp.create`, as the
 * setup reads values of the slice profile back.
 */
export class SliceProjectionOp extends LinearOperator {
  /** Sparse matrix of the forward, or `null` until it is needed. */
  private matrix: SparseMatrix | null
  /** Sparse matrix of the adjoint, or `null` until it is needed. */
  private matrixAdjoint: SparseMatrix | null
  /** Shape `(*batch, 1, y, x)` of the slices without the dimensions `other`. */
  private readonly rangeShape: number[]
  /** Shape `(z, y, x)` of the volume. */
  private readonly domainShape: number[]

  /** Use `SliceProjectionOp.create`. */
  private constructor(matrix: SparseMatrix | null, matrixAdjoint: SparseMatrix | null, rangeShape: number[], domainShape: number[]) {
    super()
    this.matrix = matrix
    this.matrixAdjoint = matrixAdjoint
    this.rangeShape = rangeShape
    this.domainShape = domainShape
  }

  /**
   * Create the operator that projects a volume onto one or more planes.
   *
   * @param inputShape - The (z, y, x) shape of the 3D volume to sample from.
   * @param options - Shape, orientation, position and profile of the slices.
   * @returns The operator.
   * @throws If `optimizeFor` is unknown, or if a slice profile is not greater than `1e-6` everywhere within half a
   *   voxel of its center, i.e. is narrower than one voxel.
   */
  static create(inputShape: SpatialDimension, options: SliceProjectionOptions = {}): Promise<SliceProjectionOp> {
    return tidyAsync((own) => SliceProjectionOp.build(inputShape, options, own))
  }

  /** `create` with the tensors of the intermediate steps owned by `own`. */
  private static async build(inputShape: SpatialDimension, options: SliceProjectionOptions, own: Own): Promise<SliceProjectionOp> {
    const { sliceShift = 0, sliceProfile = 2, optimizeFor = 'both' } = options
    if (!['forward', 'adjoint', 'both'].includes(optimizeFor)) throw new Error("optimizeFor must be one of 'forward', 'adjoint', 'both'")
    const profile = typeof sliceProfile === 'number' ? new SliceSmoothedRectangular(sliceProfile, 0) : sliceProfile
    const profiles = ([profile] as unknown[]).flat(Infinity).map((p) => asFunction(p as SliceProfile))
    const { batchShape, rotation, offsets, profileIndex } = own(() => {
      const atLeast1d = (value: Tensor | number): Tensor => (value instanceof Tensor && value.rank > 0 ? value : tensor(value).reshape([1]))
      const globalOffset = options.globalOffset?.map(atLeast1d)
      const shapes: Shape[] = [atLeast1d(sliceShift).shape, nestedShape(profile)]
      if (options.sliceRotation) shapes.push(options.sliceRotation.shape)
      if (globalOffset) shapes.push(globalOffset.shape)
      const batchShape = broadcastShapes(...shapes)
      const flat = (value: Tensor): Tensor => value.expand(batchShape).flatten()
      const rotation = (options.sliceRotation ?? Rotation.identity()).expand(batchShape).reshape([sizeOf(batchShape)])
      let localOffset = new SpatialDimension<Tensor | number>(flat(atLeast1d(sliceShift)), 0, 0)
      if (globalOffset) localOffset = localOffset.add(rotation.forward(globalOffset.map(flat), true))
      const offsets = stack(
        localOffset.zyx.map((value) => tensor(value).cast('float32').expand([sizeOf(batchShape)])),
        -1,
      )
      // position of each batch element in the broadcast nested array of profiles
      const profileIndex = flat(tensor(Int32Array.from(profiles, (_, k) => k), { shape: nestedShape(profile) }))
      return { batchShape, rotation, offsets, profileIndex }
    })
    const batch = sizeOf(batchShape)
    const maxShape = Math.max(...inputShape.zyx)
    const outputShape = options.outputShape ?? new SpatialDimension(1, maxShape, maxShape)

    // figure out how far along the profile we have to consider values: clip up to 0.01 of intensity on both sides
    const findWidth = async (sliceFunction: TensorFunction): Promise<number> => {
      const testValues = Float32Array.from({ length: 4 * maxShape + 1 }, (_, k) => k / 2 - maxShape)
      const values = (await own(() => sliceFunction(tensor(testValues))).data()) as Float32Array
      const total = values.reduce((a, b) => Math.fround(a + b), 0)
      let cumulated = 0
      const cdf = Array.from(values, (v) => (cumulated = Math.fround(cumulated + v)) / total)
      const left = testValues[Math.max(0, cdf.findIndex((v) => v > 0.01))]
      const right = testValues[Math.max(0, cdf.findIndex((v) => v > 0.99))]
      return Math.trunc(Math.max(Math.abs(left), Math.abs(right))) + 1
    }
    const widths: number[] = []
    for (const sliceFunction of profiles) {
      if (!(await item(() => sliceFunction(linspace(-0.5, 0.5, 100)).gt(1e-6).all()))) {
        throw new Error('The slice profile must have a width of at least 1 voxel, i.e. the profile should be greater than 1e-6 in (-0.5, 0.5)')
      }
      widths.push(await findWidth(sliceFunction))
    }
    const profileOf = (await profileIndex.data()) as Int32Array

    const matrices: SparseEntries[] = []
    for (let b = 0; b < batch; b++) {
      const [orientation, offset] = own(() => [rotation.index(b), offsets.index(b)] as const)
      matrices.push(await SliceProjectionOp.projectionMatrix(inputShape, outputShape, orientation, offset, widths[profileOf[b]], profiles[profileOf[b]]))
    }
    const { rows, columns, values, shape } = SliceProjectionOp.joinMatrices(matrices)
    const forward = optimizeFor === 'adjoint' ? null : new SparseMatrix(rows, columns, values, shape)
    let adjoint: SparseMatrix | null = null
    if (optimizeFor === 'both') adjoint = forward!.H
    if (optimizeFor === 'adjoint') adjoint = new SparseMatrix(columns, rows, values, [shape[1], shape[0]])
    return new SliceProjectionOp(forward, adjoint, [...batchShape, 1, outputShape.y, outputShape.x], inputShape.zyx)
  }

  /**
   * Transform a 3D volume to 2D slices.
   *
   * Uses the sparse matrix given by the rotation, shift and profile of the slices.
   *
   * @param x - Volume of shape `(*other, z, y, x)`, where (z, y, x) is the `inputShape` of the operator.
   * @returns The slices of shape `(*batch, *other, 1, y, x)`, where `batch` is the broadcast shape of the slice
   *   settings (at least one dimension) and (y, x) the output shape.
   */
  forward(x: Tensor): Tensor {
    this.matrix ??= this.matrixAdjoint!.H
    const other = x.shape.slice(0, -3)
    const y = this.matrix.matvec(x.reshape([...other, -1]), -1).reshape([...other, ...this.rangeShape])
    const batch = this.rangeShape.length - 3
    const dims = y.shape.map((_, d) => d)
    return y.permute([...dims.slice(other.length, other.length + batch), ...dims.slice(0, other.length), ...dims.slice(-3)])
  }

  /**
   * Transform 2D slices back into a 3D volume, with the adjoint of the sparse projection matrix.
   *
   * @param y - Slices of shape `(*batch, *other, 1, y, x)`.
   * @returns The volume of shape `(*other, z, y, x)`.
   */
  adjoint(y: Tensor): Tensor {
    this.matrixAdjoint ??= this.matrix!.H
    const batch = this.rangeShape.length - 3
    const dims = y.shape.map((_, d) => d)
    const other = y.shape.slice(batch, -3)
    const moved = y.permute([...dims.slice(batch, -3), ...dims.slice(0, batch), ...dims.slice(-3)])
    return this.matrixAdjoint.matvec(moved.reshape([...other, -1]), -1).reshape([...other, ...this.domainShape])
  }

  /**
   * Join sparse matrices of the same shape into one matrix by stacking their rows.
   *
   * @param matrices - The entries of the matrices, all of shape `(rows, columns)`.
   * @returns The entries of the matrix of shape `(matrices.length * rows, columns)` with the matrices below each other.
   * @throws If no matrix is given or the shapes differ.
   */
  static joinMatrices(matrices: readonly SparseEntries[]): SparseEntries {
    if (matrices.length === 0) throw new Error('at least one matrix is required')
    const shape = matrices[0].shape
    if (matrices.some((m) => m.shape[0] !== shape[0] || m.shape[1] !== shape[1])) throw new Error('all matrices should have the same shape')
    const count = matrices.reduce((n, m) => n + m.rows.length, 0)
    const joined = { rows: new Int32Array(count), columns: new Int32Array(count), values: new Float32Array(count) }
    let position = 0
    matrices.forEach((m, k) => {
      joined.rows.set(
        m.rows.map((row) => row + k * shape[0]),
        position,
      )
      joined.columns.set(m.columns, position)
      joined.values.set(m.values, position)
      position += m.rows.length
    })
    return { ...joined, shape: [matrices.length * shape[0], shape[1]] }
  }

  /**
   * Create the entries of the sparse matrix that projects a volume onto a plane.
   *
   * From each pixel of the plane a ray is cast normal to the plane in both directions. The voxels around the ray are
   * weighted by the slice profile along the ray and linearly by their distance to the ray. Outside of the volume,
   * values are approximately zero padded.
   *
   * @param inputShape - Shape of the volume to sample from.
   * @param outputShape - Shape of the resulting plane; only y and x are used.
   * @param rotation - A single rotation giving the orientation of the plane.
   * @param offset - Shift of the plane from the center of the volume in the rotated coordinate system, in voxels and in
   *   the order (z, y, x), as a tensor of shape `(3,)`.
   * @param w - Number of voxels that are considered along the slice profile on both sides of the plane.
   * @param sliceFunction - The slice profile: relative intensity as a function of the position relative to the center
   *   of the profile. See `utils/sliceProfiles`.
   * @param rotationCenter - Center of the rotation in (z, y, x). Defaults to the center of the volume, which for the 4
   *   voxels `[0, 1, 2, 3]` lies between voxel 1 and 2.
   * @returns The entries of the matrix of shape `(y * x, z * y * x)`.
   */
  static async projectionMatrix(
    inputShape: SpatialDimension,
    outputShape: SpatialDimension,
    rotation: Rotation,
    offset: Tensor,
    w: number,
    sliceFunction: TensorFunction,
    rotationCenter?: readonly number[],
  ): Promise<SparseEntries> {
    const [ny, nx] = [outputShape.y, outputShape.x]
    const [startX, startY] = [Math.floor((inputShape.x - nx) / 2), Math.floor((inputShape.y - ny) / 2)]
    const center = [...(rotationCenter ?? inputShape.zyx.map((n) => n / 2 - 0.5))]
    const rays = 2 * w + 1
    const [pointsTensor, weightTensor] = tidy(() => {
      // coordinates of the output pixels in the coordinate system of the input volume, shape (y, x, 3)
      const pixels = Float32Array.from({ length: ny * nx * 3 }, (_, k) => [inputShape.z / 2 - 0.5, startY + Math.floor(k / 3 / nx), startX + (Math.floor(k / 3) % nx)][k % 3])
      const pixelCoordinates = tensor(pixels, { shape: [ny, nx, 3] }).add(offset)
      const pixelRotated = rotation.forward(pixelCoordinates.sub(tensor(center))).add(tensor(center))
      // We cast a ray from the pixel normal to the plane in both directions.
      // Points in the original volume further away than w will not be considered.
      const ray = rotation.forward(tensor(Float32Array.from({ length: rays * 3 }, (_, k) => (k % 3 === 0 ? Math.floor(k / 3) - w : 0)), { shape: [rays, 3] }))
      // For each point along the ray we consider the eight neighboring points
      // by adding all combinations of 0 and 1 to the point and flooring.
      const neighbors = tensor(Float32Array.from({ length: 24 }, (_, k) => (Math.floor(k / 3) >> (2 - (k % 3))) & 1), { shape: [8, 1, 3] })
      const pixel = pixelRotated.reshape([ny, nx, 1, 1, 3])
      const points = pixel.add(ray).add(neighbors).floor() // y x neighbors ray zyx
      // Rotating the distance back, the distance in z is the distance along the ray, which is weighted by the
      // slice profile, and the distances in y and x are those of a voxel to the ray, weighted linearly.
      const [distanceZ, distanceY, distanceX] = rotation.forward(pixel.sub(points), true).unbind(-1)
      const weightYX = distanceY.abs().neg().add(1).clamp(0).mul(distanceX.abs().neg().add(1).clamp(0))
      return [points, weightYX.mul(sliceFunction(distanceZ))]
    })
    const [points, weights] = [await pointsTensor.data(), await weightTensor.data()]
    pointsTensor.dispose()
    weightTensor.dispose()

    const perPixel = 8 * rays
    const [rows, columns, values]: number[][] = [[], [], []]
    for (let pixel = 0; pixel < ny * nx; pixel++) {
      // Sum the weights of points that the rays reach more than once and count them, to use their mean.
      const sources = new Map<number, [sum: number, count: number]>()
      let [all, inView] = [0, 0]
      for (let k = pixel * perPixel; k < (pixel + 1) * perPixel; k++) {
        const [z, y, x] = [points[3 * k], points[3 * k + 1], points[3 * k + 2]]
        const inside = z >= 0 && z < inputShape.z && y >= 0 && y < inputShape.y && x >= 0 && x < inputShape.x
        all += weights[k]
        if (!inside) continue
        inView += weights[k]
        const entry = sources.get((z * inputShape.y + y) * inputShape.x + x)
        if (entry) {
          entry[0] += weights[k]
          entry[1]++
        } else sources.set((z * inputShape.y + y) * inputShape.x + x, [weights[k], 1])
      }
      // Normalize for the slice profile, so that the sum of the weights is 1 within the volume and the weighted
      // fraction of the slice that is in view at its edge, to approximate zero padding.
      let total = 0
      for (const [sum, count] of sources.values()) total += sum / count
      const norm = inView / Math.max(all, 1e-12) / (total + 1e-6)
      for (const [source, [sum, count]] of sources) {
        rows.push(pixel)
        columns.push(source)
        values.push((sum / count) * norm)
      }
    }
    return { rows: Int32Array.from(rows), columns: Int32Array.from(columns), values: Float32Array.from(values), shape: [ny * nx, sizeOf(inputShape.zyx)] }
  }
}
