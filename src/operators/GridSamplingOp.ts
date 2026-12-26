import { SpatialDimension } from '../data/SpatialDimension.ts'
import { Tensor, arange, broadcastShapes, broadcastTensors, einsum, meshgrid, ones, onesLike, sizeOf, stack, step, tensor, tidy, tidyAsync, where } from '../tensor/index.ts'
import type { Shape } from '../tensor/index.ts'
import { LinearOperator } from './LinearOperator.ts'
import { adjointKernel, batchMap, gridSampleSpec, sampleKernel, tableKernel } from './gridSample.ts'
import type { GridSampleOptions, GridSampleSpec, GridSampleTable } from './gridSample.ts'

/** Options of `GridSamplingOp.create`: those of the sampling and the shape of the domain. */
export interface GridSamplingOptions extends GridSampleOptions {
  /**
   * The (z, y, x) shape of the domain of the operator, used in the adjoint. For a 2D grid only y and x are used.
   * Defaults to the shape of the grid.
   */
  inputShape?: SpatialDimension
}

/** The spatial shape of a grid of shape `(*batch, *spatial, dim)`. */
const spatialShape = (grid: Tensor): number[] => grid.shape.slice(-grid.shape.at(-1)! - 1, -1)

/** `values` as a tensor that varies along dimension `axis` of the last `dim` dimensions. */
const alongAxis = (values: number[], axis: number, dim: number): Tensor =>
  tensor(Float32Array.from(values), { shape: Array.from({ length: dim }, (_, d) => (d === axis ? values.length : 1)) })

/** `n` equidistant values from -1 to 1; -1 for a single value. */
const linspace = (n: number): number[] => Array.from({ length: n }, (_, i) => (n === 1 ? -1 : -1 + (2 * i) / (n - 1)))

/**
 * Grid Sampling Operator.
 *
 * Takes the values of the input `(*batch, *channels, z, y, x)` or `(*batch, *channels, y, x)` at the positions given by
 * a grid with interpolation, so that the grid decides the size of the output. The batch dimensions of the grid
 * broadcast with the leading dimensions of the input. The adjoint needs the grid and the shape of the input.
 *
 * Operators are created with the asynchronous `GridSamplingOp.create` and `GridSamplingOp.from...`, which read the grid
 * back once to prepare the adjoint. Positions outside of [-1, 1] are padded according to the padding mode.
 */
export class GridSamplingOp extends LinearOperator {
  /**
   * The adjoint is used as the backward of the forward and the other way round, so the operator is not differentiable
   * with respect to its grid.
   */
  static override adjointAsBackward = true

  /** Sampling positions with shape `(*batch, z, y, x, 3)` or `(*batch, y, x, 2)`, the last dimension is (x, y, z). */
  readonly grid: Tensor
  /** The (z, y, x) shape of the domain. z is 1 or unused for a 2D grid. */
  readonly inputShape: SpatialDimension
  /** Interpolation mode. */
  readonly interpolationMode: NonNullable<GridSampleOptions['interpolationMode']>
  /** How the input of the forward is continued outside of its extent. */
  readonly paddingMode: NonNullable<GridSampleOptions['paddingMode']>
  /** Whether the grid values -1 and 1 are the centers of the corner pixels instead of their outer edges. */
  readonly alignCorners: boolean
  /** The checked options of the sampling. */
  private readonly spec: GridSampleSpec
  /** Table of the adjoint, missing in the temporary operators of `forwardOnly`. */
  private readonly table?: GridSampleTable

  /** Use `GridSamplingOp.create` or one of the `from...` methods. */
  private constructor(grid: Tensor, inputShape: SpatialDimension, spec: GridSampleSpec, table?: GridSampleTable) {
    super()
    this.grid = grid
    this.inputShape = inputShape
    this.interpolationMode = spec.mode
    this.paddingMode = spec.padding
    this.alignCorners = spec.align
    this.spec = spec
    this.table = table
  }

  /**
   * Create the operator from the components of the sampling grid.
   *
   * @param gridZ - Z-component of the sampling grid with shape `(*batch, z, y, x)`, or `null` for a 2D interpolation
   *   along y and x. Values should be in [-1, 1].
   * @param gridY - Y-component of the sampling grid with shape `(*batch, z, y, x)`, or `(*batch, y, x)` if `gridZ` is
   *   `null`. Values should be in [-1, 1].
   * @param gridX - X-component of the sampling grid, with the shape of `gridY`. Values should be in [-1, 1].
   * @param options - Interpolation mode (`'bilinear'` by default), padding mode (`'zeros'`), `alignCorners` (`true`:
   *   the corner pixels of input and output are aligned and keep their values) and `inputShape`.
   * @returns The operator.
   * @throws If the components differ in shape or have fewer dimensions than batch and spatial dimensions.
   */
  static create(gridZ: Tensor | null, gridY: Tensor, gridX: Tensor, options: GridSamplingOptions = {}): Promise<GridSamplingOp> {
    const same = (a: Tensor, b: Tensor): boolean => a.rank === b.rank && a.shape.every((n, d) => n === b.shape[d])
    if (!same(gridY, gridX)) throw new Error('Grid y,x should have the same shape.')
    if (gridZ === null) {
      if (gridX.rank < 3) throw new Error(`For a 2D gridding, grid should have at least 3 dimensions: batch y x. Got shape [${gridX.shape}].`)
      return GridSamplingOp.fromGrid(() => stack([gridX, gridY], -1), options)
    }
    if (!same(gridZ, gridY)) throw new Error('Grid z,y,x should have the same shape.')
    if (gridX.rank < 4) throw new Error(`For a 3D gridding, grid should have at least 4 dimensions: batch z y x. Got shape [${gridX.shape}].`)
    return GridSamplingOp.fromGrid(() => stack([gridX, gridY, gridZ], -1), options)
  }

  /** An operator without adjoint for a grid as in `fromGrid`. It needs no table, so nothing is read back. */
  private static forwardOnly(grid: Tensor, options: GridSamplingOptions): GridSamplingOp {
    const spec = gridSampleSpec(grid, options)
    const [y, x] = grid.shape.slice(-3, -1)
    const inputShape = options.inputShape ?? new SpatialDimension(spec.dim === 3 ? grid.shape.at(-4)! : 1, y, x)
    return new GridSamplingOp(grid.detach(), inputShape, spec)
  }

  /**
   * Create the operator from the grid that `makeGrid` returns, of shape `(*batch, *spatial, dim)` with the components
   * (x, y, z) in the last dimension. The other tensors that `makeGrid` creates are freed.
   */
  private static fromGrid(makeGrid: () => Tensor, options: GridSamplingOptions): Promise<GridSamplingOp> {
    return tidyAsync(async (own) => {
      const { grid, inputShape, spec } = own(() => GridSamplingOp.forwardOnly(makeGrid(), options))
      const flat = own(() => grid.reshape([-1, ...grid.shape.slice(-spec.dim - 1)]))
      return new GridSamplingOp(grid, inputShape, spec, await tableKernel(flat, inputShape.zyx, spec))
    })
  }

  /**
   * Sampling grid of an affine transformation, as `torch.nn.functional.affine_grid`.
   *
   * Differentiable with respect to `affineMatrix`. The grid is not clipped to [-1, 1].
   *
   * @param affineMatrix - Affine matrix of shape `(*batch, 2, 3)` for 2D or `(*batch, 3, 4)` for 3D, acting on
   *   normalised coordinates (x, y, z, 1).
   * @param inputShape - Spatial (z, y, x) shape of the grid; for 2D only y and x are used.
   * @param alignCorners - Whether -1 and 1 are the centers of the corner pixels.
   * @returns The grid of shape `(*batch, *spatial, dim)` with the components (x, y, z) in the last dimension. A matrix
   *   without batch dimensions gives a batch of one.
   * @throws If the matrix has another shape, or a 3D matrix is given for an input with one slice.
   */
  static affineGrid(affineMatrix: Tensor, inputShape: SpatialDimension, alignCorners = true): Tensor {
    const [rows, columns] = affineMatrix.shape.slice(-2)
    if (!((rows === 2 && columns === 3) || (rows === 3 && columns === 4))) {
      throw new Error(`affineMatrix shape must end with (2,3) or (3,4), got [${affineMatrix.shape}].`)
    }
    if (rows === 3 && inputShape.z <= 1) throw new Error('Affine matrix for 2D input should have shape (2,3).')
    const shape = inputShape.zyx.slice(-rows)
    const axes = shape.map((n) => {
      if (alignCorners && n > 1) return tensor(linspace(n))
      return arange(n).mul(2).add(1).div(n).sub(1)
    })
    // homogeneous coordinates (x, y, z, 1) of each voxel
    const coordinates = stack([...meshgrid(...axes).reverse(), ones(shape)], -1)
    const equation = rows === 3 ? 'batch component k, z y x k -> batch z y x component' : 'batch component k, y x k -> batch y x component'
    const grid = einsum(equation, affineMatrix.reshape([-1, rows, columns]), coordinates)
    const batch = affineMatrix.shape.slice(0, -2)
    return grid.reshape([...(batch.length ? batch : [1]), ...shape, rows])
  }

  /**
   * Create the operator from an affine matrix.
   *
   * @param affineMatrix - Affine matrix of shape `(*batch, 2, 3)` for 2D or `(*batch, 3, 4)` for 3D.
   * @param inputShape - Spatial (z, y, x) shape of input and output; for 2D only y and x are used.
   * @param options - Interpolation mode, padding mode and `alignCorners`.
   * @returns The operator.
   */
  static fromAffine(affineMatrix: Tensor, inputShape: SpatialDimension, options: GridSampleOptions = {}): Promise<GridSamplingOp> {
    return GridSamplingOp.fromGrid(() => GridSamplingOp.affineGrid(affineMatrix, inputShape, options.alignCorners ?? true), { ...options, inputShape })
  }

  /**
   * Dense displacement in voxels from cubic B-spline control points. See `fromBspline`.
   *
   * Differentiable with respect to the control points. A warning is logged if the number of control points along an
   * axis is not `floor((n - 1) / spacing) + 4`: positions are then clamped at the boundary or control points stay
   * unused.
   *
   * @param controlPointsZ - Z-component of the control points with shape `(*batch, zc, yc, xc)`, or `null` for 2D.
   * @param controlPointsY - Y-component of the control points with shape `(*batch, zc, yc, xc)` for 3D or
   *   `(*batch, yc, xc)` for 2D.
   * @param controlPointsX - X-component of the control points, as `controlPointsY`.
   * @param inputShape - Spatial (z, y, x) shape of the displacement. For 2D set z to 1.
   * @param controlPointSpacing - Spacing of the control points in voxels in (z, y, x). For 2D the z-spacing is not
   *   used.
   * @returns The displacement of shape `(dim, *batch, *spatial)` with the components in the order (z,) y, x.
   * @throws If the control points have fewer dimensions than batch and spatial dimensions.
   */
  static bsplineDisplacement(
    controlPointsZ: Tensor | null,
    controlPointsY: Tensor,
    controlPointsX: Tensor,
    inputShape: SpatialDimension,
    controlPointSpacing: SpatialDimension,
  ): Tensor {
    const components = controlPointsZ === null ? [controlPointsY, controlPointsX] : [controlPointsZ, controlPointsY, controlPointsX]
    const dim = components.length
    if (components.some((points) => points.rank < dim + 1)) {
      throw new Error(
        `For ${dim}D B-spline, control points should have at least ${dim + 1} dimensions: batch ${dim === 3 ? 'z y x' : 'y x'}. ` +
          `Got shapes ${components.map((points) => `[${points.shape}]`).join(', ')}.`,
      )
    }
    const controlPoints = stack(broadcastTensors(...components), -dim - 1)
    const shape = inputShape.zyx.slice(-dim)
    const spacing = controlPointSpacing.zyx.slice(-dim)
    const controlShape = controlPoints.shape.slice(-dim)
    if (shape.some((n, d) => controlShape[d] !== Math.floor((n - 1) / spacing[d]) + 4 && n > 1)) {
      console.warn(
        'Control point does not match the expected shape for cubic B-spline; boundary clamping will occur and can create ' +
          'repeated/striped regions, or points will be unused. Use floor((n-1)/spacing)+4 control points along each axis.',
      )
    }
    // The spline is separable: interpolate one axis after the other.
    // See https://en.wikipedia.org/wiki/B-spline#Cubic_B-splines for the basis.
    let displacement = controlPoints
    shape.forEach((n, d) => {
      const scaled = Array.from({ length: n }, (_, i) =>
        Math.min(Math.max(Math.fround(Math.fround(i / spacing[d]) + 1), 1), Math.fround(controlShape[d] - 2 - 1e-6)),
      )
      const index = scaled.map((s) => Math.floor(s) - 1)
      const t = scaled.map((s) => Math.min(Math.max(Math.fround(s - Math.floor(s)), 0), Math.fround(1 - 1e-6)))
      const basis = [
        t.map((v) => (1 - v) ** 3 / 6),
        t.map((v) => (3 * v ** 3 - 6 * v ** 2 + 4) / 6),
        t.map((v) => (-3 * v ** 3 + 3 * v ** 2 + 3 * v + 1) / 6),
        t.map((v) => v ** 3 / 6),
      ]
      const points = displacement
      const terms = basis.map((weights, offset) =>
        points.indexSelect(
          d - dim,
          index.map((j) => j + offset),
        ).mul(alongAxis(weights, d, dim)),
      )
      displacement = terms.reduce((a, b) => a.add(b))
    })
    return displacement.moveaxis(-dim - 1, 0)
  }

  /**
   * Create the operator from cubic B-spline control points.
   *
   * The control points hold displacements in voxels. Use `bsplineDisplacement` for the dense displacement of the
   * operator, which Python returns with `return_displacement`.
   *
   * @param controlPointsZ - Z-component of the control points with shape `(*batch, zc, yc, xc)`, or `null` for 2D.
   * @param controlPointsY - Y-component of the control points with shape `(*batch, zc, yc, xc)` for 3D or
   *   `(*batch, yc, xc)` for 2D.
   * @param controlPointsX - X-component of the control points, as `controlPointsY`.
   * @param inputShape - Spatial (z, y, x) shape of input and output. For 2D set z to 1.
   * @param controlPointSpacing - Spacing of the control points in voxels in (z, y, x).
   * @param options - Interpolation mode and padding mode.
   * @returns The operator.
   */
  static fromBspline(
    controlPointsZ: Tensor | null,
    controlPointsY: Tensor,
    controlPointsX: Tensor,
    inputShape: SpatialDimension,
    controlPointSpacing: SpatialDimension,
    options: Pick<GridSampleOptions, 'interpolationMode' | 'paddingMode'> = {},
  ): Promise<GridSamplingOp> {
    const grid = (): Tensor => {
      const displacement = GridSamplingOp.bsplineDisplacement(controlPointsZ, controlPointsY, controlPointsX, inputShape, controlPointSpacing).unbind(0)
      return GridSamplingOp.displacementGrid(displacement.at(-3) ?? null, displacement.at(-2)!, displacement.at(-1)!)
    }
    return GridSamplingOp.fromGrid(grid, { interpolationMode: options.interpolationMode, paddingMode: options.paddingMode, alignCorners: true })
  }

  /**
   * Sampling grid of a displacement in voxels for `alignCorners = true`. See `fromDisplacement`.
   *
   * Differentiable with respect to the displacement. The grid is not clipped to [-1, 1].
   *
   * @param displacementZ - Z-component of the displacement with shape `(*batch, z, y, x)`, or `null` for 2D.
   * @param displacementY - Y-component of the displacement with shape `(*batch, z, y, x)` or `(*batch, y, x)`.
   * @param displacementX - X-component of the displacement, as `displacementY`.
   * @returns The grid of shape `(*batch, *spatial, dim)` with the components (x, y, z) in the last dimension.
   * @throws If the components have fewer dimensions than batch and spatial dimensions.
   */
  static displacementGrid(displacementZ: Tensor | null, displacementY: Tensor, displacementX: Tensor): Tensor {
    const components = displacementZ === null ? [displacementY, displacementX] : [displacementZ, displacementY, displacementX]
    const dim = components.length
    if (components.some((displacement) => displacement.rank < dim + 1)) {
      throw new Error(
        `For a ${dim}D displacement, displacement should have at least ${dim + 1} dimensions: batch ${dim === 3 ? 'z y x' : 'y x'}. ` +
          `Got shapes ${components.map((displacement) => `[${displacement.shape}]`).join(', ')}.`,
      )
    }
    const shape = broadcastShapes(...components.map((displacement) => displacement.shape))
    const grids = components.map((displacement, d) => {
      const n = shape.at(d - dim)!
      const scale = n === 1 ? 0 : 2 / (n - 1)
      return alongAxis(linspace(n), d, dim).add(displacement.mul(scale)).expand(shape)
    })
    return stack(grids.reverse(), -1)
  }

  /**
   * Create the operator from a displacement.
   *
   * The displacement describes a pull operation in voxel units: for an input image `i(y, x)` and the displacements
   * `dY(y, x)` and `dX(y, x)` the output image is `o(y, x) = i(y + dY(y, x), x + dX(y, x))`.
   *
   * @param displacementZ - Z-component of the displacement in voxels with shape `(*batch, z, y, x)`, or `null` for a 2D
   *   interpolation along y and x.
   * @param displacementY - Y-component of the displacement in voxels with shape `(*batch, z, y, x)`, or
   *   `(*batch, y, x)` if `displacementZ` is `null`.
   * @param displacementX - X-component of the displacement in voxels, as `displacementY`.
   * @param options - Interpolation mode and padding mode.
   * @returns The operator, with the shape of the displacement as shape of input and output.
   */
  static fromDisplacement(
    displacementZ: Tensor | null,
    displacementY: Tensor,
    displacementX: Tensor,
    options: Pick<GridSampleOptions, 'interpolationMode' | 'paddingMode'> = {},
  ): Promise<GridSamplingOp> {
    const grid = (): Tensor => GridSamplingOp.displacementGrid(displacementZ, displacementY, displacementX)
    return GridSamplingOp.fromGrid(grid, { interpolationMode: options.interpolationMode, paddingMode: options.paddingMode, alignCorners: true })
  }

  /**
   * Create a diffeomorphic transform from a stationary velocity field.
   *
   * Uses scaling-and-squaring integration as in VoxelMorph: the velocity is divided by `2^squaringSteps` and the
   * resulting displacement is composed with itself `squaringSteps` times.
   *
   * @param velocityZ - Z-component of the stationary velocity in voxel units, or `null` for 2D.
   * @param velocityY - Y-component of the stationary velocity in voxel units.
   * @param velocityX - X-component of the stationary velocity in voxel units.
   * @param options - Interpolation mode, padding mode (`'border'` by default) and `squaringSteps`, the number of
   *   squaring steps (7 by default).
   * @returns The operator of the integrated displacement.
   * @throws If `squaringSteps` is negative.
   */
  static async fromStationaryVelocity(
    velocityZ: Tensor | null,
    velocityY: Tensor,
    velocityX: Tensor,
    options: Pick<GridSampleOptions, 'interpolationMode' | 'paddingMode'> & { squaringSteps?: number } = {},
  ): Promise<GridSamplingOp> {
    const { squaringSteps = 7, interpolationMode, paddingMode = 'border' } = options
    if (squaringSteps < 0) throw new Error(`squaringSteps must be non-negative, got ${squaringSteps}.`)
    const velocity = [velocityZ, velocityY, velocityX].filter((v) => v !== null)
    const dim = velocity.length
    const components = (stacked: Tensor): [Tensor | null, Tensor, Tensor] => {
      const parts = stacked.unbind(-dim - 1)
      return [parts.at(-3) ?? null, parts.at(-2)!, parts.at(-1)!]
    }
    const displacement = tidy(() => {
      let displacement = stack(broadcastTensors(...velocity), -dim - 1).div(2 ** squaringSteps)
      for (let k = 0; k < squaringSteps; k++) {
        // the displacement is extrapolated as constant
        const grid = GridSamplingOp.displacementGrid(...components(displacement))
        const transform = GridSamplingOp.forwardOnly(grid, { interpolationMode, paddingMode: 'border', alignCorners: true })
        displacement = displacement.add(transform.forward(displacement))
      }
      return components(displacement)
    })
    const operator = await GridSamplingOp.fromDisplacement(...displacement, { interpolationMode, paddingMode })
    step(displacement, () => undefined)
    return operator
  }

  /**
   * Compose two grid samplings into one: the operator `x -> this(other(x))` as a single sampling with a composed grid.
   *
   * This is what `@` of two GridSamplingOp does in Python; it is a separate asynchronous method here, because the new
   * operator has to prepare its adjoint. `compose` gives the generic composition. With zero padding, points more than
   * half a voxel outside of the image stay outside.
   *
   * @param other - The sampling that is applied first. A 2D sampling can be composed with a 3D one, and is then applied
   *   to each slice.
   * @returns The composed operator.
   * @throws If the operators differ in `alignCorners`, interpolation mode or padding mode, or if the output of `other`
   *   does not have the input shape of this operator.
   */
  composeGrid(other: GridSamplingOp): Promise<GridSamplingOp> {
    const [dim, dimOther] = [this.spec.dim, other.spec.dim]
    if (this.alignCorners !== other.alignCorners) throw new Error('Cannot compose GridSamplingOp with different alignCorners.')
    if (this.interpolationMode !== other.interpolationMode) throw new Error('Cannot compose GridSamplingOp with different interpolationMode.')
    if (this.paddingMode !== other.paddingMode) throw new Error('Cannot compose GridSamplingOp with different paddingMode.')
    const inPlane = Math.min(dim, dimOther)
    const [expected, got] = [this.inputShape.zyx.slice(-inPlane), spatialShape(other.grid).slice(-inPlane)]
    if (expected.some((n, d) => n !== got[d])) throw new Error(`Cannot compose operators with mismatched shape: expected [${expected}], got [${got}].`)
    const lifted = dim === 3 && dimOther === 2
    const inputShape = lifted ? new SpatialDimension(this.inputShape.z, other.inputShape.y, other.inputShape.x) : other.inputShape
    const grid = (): Tensor => {
      // Move coordinate channels next to batch dims so we can sample the grid as an image.
      let components = other.grid.moveaxis(-1, -dimOther - 1)
      if (lifted) {
        components = components.unsqueeze(-3)
        components = components.expand([...components.shape.slice(0, -3), this.inputShape.z, ...components.shape.slice(-2)])
      }
      // interpolate the coordinates, and for zero padding move points outside of the image far away
      const interpolate = (coordinates: Tensor): Tensor => {
        if (this.paddingMode !== 'zeros') return this.forward(coordinates)
        const border = new GridSamplingOp(this.grid, this.inputShape, { ...this.spec, padding: 'border' })
        return where(this.forward(onesLike(coordinates)).lt(0.5), 1e3, border.forward(coordinates))
      }
      let jointGrid = interpolate(components).moveaxis(-Math.max(dim, dimOther) - 1, -1)
      if (lifted) jointGrid = stack([jointGrid.select(-1, 0), jointGrid.select(-1, 1), this.grid.select(-1, 2)], -1)
      return jointGrid
    }
    const { interpolationMode, paddingMode, alignCorners } = this
    return GridSamplingOp.fromGrid(grid, { inputShape, interpolationMode, paddingMode, alignCorners })
  }

  /**
   * Convert the normalised sampling grid to a displacement in voxel units.
   *
   * @returns The displacement with shape `(*batch, dim, *spatial)`, where `dim` is 2 or 3 and the components are in the
   *   order (z,) y, x.
   */
  toDisplacement(): Tensor {
    const dim = this.spec.dim
    const displacements = spatialShape(this.grid).map((n, d) => {
      const scale = this.alignCorners ? (n - 1) / 2 : n / 2
      const voxel = Array.from({ length: n }, (_, i) => i - (n - 1) / 2)
      return this.grid
        .select(-1, dim - 1 - d)
        .mul(scale)
        .sub(alongAxis(voxel, d, dim))
    })
    return stack(displacements, -dim - 1)
  }

  /** Flatten batch and channel dimensions, sample or apply the adjoint, and restore the dimensions. */
  private reshapeWrapper(x: Tensor, adjoint: boolean): Tensor {
    const dim = this.spec.dim
    if (x.rank < dim + 2) {
      throw new Error(`For a ${dim}D sampling operation, x should have at least have ${dim + 2} dimensions: batch channel ${dim === 3 ? 'z y x' : 'y x'}.`)
    }
    const gridBatch: Shape = this.grid.shape.slice(0, -dim - 1)
    const xBatch = x.shape.slice(0, gridBatch.length)
    const batch = broadcastShapes(xBatch, gridBatch)
    const channels = x.shape.slice(gridBatch.length, -dim)
    const flat = x.reshape([sizeOf(xBatch), sizeOf(channels), ...x.shape.slice(-dim)])
    const grid = this.grid.reshape([sizeOf(gridBatch), ...this.grid.shape.slice(-dim - 1)])
    const maps: [number[], number[]] = [batchMap(xBatch, batch), batchMap(gridBatch, batch)]
    const sampled = adjoint ? adjointKernel(flat, grid, this.table!, ...maps, this.spec) : sampleKernel(flat, grid, ...maps, this.spec)
    return sampled.reshape([...batch, ...channels, ...sampled.shape.slice(-dim)])
  }

  /**
   * Apply the grid sampling.
   *
   * Samples `x` at the locations of the grid, whose coordinates are normalised to [-1, 1]. The spatial shape of the
   * output is that of the grid. Values between the pixels of the input are interpolated.
   *
   * @param x - Input of shape `(*batch, *channels, z, y, x)` or, for a 2D grid, `(*batch, *channels, y, x)`, with the
   *   spatial shape `inputShape`. A different spatial shape only logs a warning.
   * @returns The sampled values with shape `(*batch, *channels, *grid shape)`.
   * @throws If `x` has fewer dimensions than batch, channel and spatial dimensions.
   */
  forward(x: Tensor): Tensor {
    const [z, y, width] = x.shape.slice(-3)
    if (width !== this.inputShape.x || y !== this.inputShape.y || (z !== this.inputShape.z && this.spec.dim === 3)) {
      console.warn('Mismatch between x.shape and input shape. Adjoint on the result will return the wrong shape.')
    }
    return this.reshapeWrapper(x, false)
  }

  /**
   * Apply the adjoint of the grid sampling.
   *
   * Distributes the values of `y`, which lives on the grid, back to the domain of the forward, with the same grid and
   * interpolation.
   *
   * @param y - Tensor of shape `(*batch, *channels, *grid shape)`, as returned by `forward`.
   * @returns Tensor of shape `(*batch, *channels, *inputShape)`.
   * @throws If `y` has fewer dimensions than batch, channel and spatial dimensions.
   */
  adjoint(y: Tensor): Tensor {
    return this.reshapeWrapper(y, true)
  }
}
