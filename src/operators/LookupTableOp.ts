import { Tensor, broadcastTensors, linspace, meshgrid, ones, stack, tensor } from '../tensor/index.ts'
import { normalizeIndex, unsqueezeRight } from '../utils/reshape.ts'
import { asFunction } from './DictionaryMatchOp.ts'
import type { GeneratingFunction } from './DictionaryMatchOp.ts'
import { Operator } from './Operator.ts'

/**
 * Interpolated lookup table of a tensor-valued generating function, as a surrogate of an expensive signal model such as
 * a sequence-specific MRF simulation.
 *
 * The function is sampled on a regular rectangular grid and evaluated by multilinear interpolation; parameters outside
 * of the grid are clamped to it. A scaling parameter is excluded from the grid: the table is built for unit scale and
 * the interpolated result is multiplied by the scaling parameter.
 */
export class LookupTableOp extends Operator<Tensor[]> {
  /** `[minimum, maximum, steps]` of the grid per parameter of the table. */
  private readonly ranges: readonly (readonly [minimum: number, maximum: number, steps: number])[]
  /** Knots of the grid per parameter of the table. */
  private readonly gridAxes: Tensor[]
  /** Samples with shape `(grid points, *value)`. */
  private readonly lut: Tensor
  /** Steps of the flat grid index per parameter. */
  private readonly gridStrides: Tensor
  /** Offsets in the flat grid index of the corners of a grid cell, ordered with the last parameter fastest. */
  private readonly cornerOffsets: Tensor
  /** Shape of the value of the generating function for one point of the grid. */
  private readonly valueShape: number[]
  /** Position of the scaling parameter among all parameters, or `null` if there is none. */
  private readonly scalingPosition: number | null

  /**
   * @param generatingFunction - Function or operator that maps the parameters to one tensor of shape
   *   `(*value, *parameters)`, i.e. whose output broadcasts over the grid as its last dimensions.
   * @param parameterRanges - `[minimum, maximum, steps]` of the grid for each parameter except the scaling parameter.
   *   The knots are `steps` equidistant values from `minimum` to `maximum`, at least two.
   * @param options.indexOfScalingParameter - Position of a multiplicative scaling parameter among all parameters. If
   *   given, the table is built for unit scale and `forward` multiplies the interpolated result with the scaling
   *   tensor.
   * @throws If no range is given, if a range has fewer than two steps, or if the output of the function does not have
   *   the grid as its last dimensions.
   */
  constructor(
    generatingFunction: GeneratingFunction,
    parameterRanges: readonly (readonly [minimum: number, maximum: number, steps: number])[],
    options: { indexOfScalingParameter?: number | null } = {},
  ) {
    super()
    if (!parameterRanges.length) throw new Error('parameterRanges must not be empty.')
    if (parameterRanges.some(([, , steps]) => steps < 2)) throw new Error('Each parameter range must contain at least two grid points.')
    this.ranges = parameterRanges
    const nLookup = parameterRanges.length
    const index = options.indexOfScalingParameter ?? null
    this.scalingPosition = index === null ? null : normalizeIndex(nLookup + 1, index)
    const gridSizes = parameterRanges.map(([, , steps]) => steps)
    this.gridAxes = parameterRanges.map(([minimum, maximum, steps]) => linspace(minimum, maximum, steps))
    const functionArgs = meshgrid(...this.gridAxes)
    if (this.scalingPosition !== null) functionArgs.splice(this.scalingPosition, 0, ones([]))
    const lut = asFunction(generatingFunction)(...functionArgs)
    const valueNdim = lut.rank - nLookup
    if (valueNdim < 0 || gridSizes.some((n, k) => lut.shape[valueNdim + k] !== n)) {
      throw new Error(
        `LookupTableOp expects the generatingFunction output to broadcast over the lookup grid as trailing dimensions [${gridSizes}], got shape [${lut.shape}].`,
      )
    }
    this.valueShape = lut.shape.slice(0, valueNdim)
    const gridFirst = lut.permute([...gridSizes.map((_, k) => valueNdim + k), ...this.valueShape.map((_, k) => k)])
    this.lut = gridFirst.reshape([-1, ...this.valueShape])
    const strides = gridSizes.map((_, k) => gridSizes.slice(k + 1).reduce((a, b) => a * b, 1))
    const corners = Array.from({ length: 2 ** nLookup }, (_, corner) =>
      strides.reduce((offset, stride, k) => offset + ((corner >> (nLookup - 1 - k)) & 1) * stride, 0),
    )
    this.gridStrides = tensor(Int32Array.from(strides))
    this.cornerOffsets = tensor(Int32Array.from(corners))
  }

  /**
   * Evaluate the interpolated lookup table.
   *
   * The result is differentiable in the parameters.
   *
   * @param parameters - The parameters of the generating function, including the scaling parameter at its position.
   *   They broadcast to a common shape `(...)`.
   * @returns The interpolated value with shape `(*value, ...)`.
   * @throws If the number of parameters is not that of the generating function.
   */
  forward(...parameters: Tensor[]): Tensor {
    const nTotal = this.ranges.length + Number(this.scalingPosition !== null)
    if (parameters.length !== nTotal) throw new Error(`LookupTableOp expects ${nTotal} input parameters, got ${parameters.length}.`)
    const broadcast = broadcastTensors(...parameters)
    const batchShape = broadcast[0].shape
    const queries = broadcast.filter((_, k) => k !== this.scalingPosition).map((p) => p.reshape([-1]))

    // per parameter the index of the lower knot of the grid cell and the weight of the upper knot
    const brackets = queries.map((query, k) => {
      const [minimum, maximum, steps] = this.ranges[k]
      const axis = this.gridAxes[k]
      const clamped = query.clamp(Math.fround(minimum), Math.fround(maximum))
      const upperKnots = axis.narrow(0, 1, steps - 1)
      // the axis is uniform: a parameter on a knot belongs to the cell below it, as with a sorted search
      const position = clamped.sub(Math.fround(minimum)).mul((steps - 1) / (maximum - minimum))
      const lower = position.ceil().sub(1).clamp(0, steps - 2).cast('int32')
      const x0 = axis.indexSelect(0, lower)
      const x1 = upperKnots.indexSelect(0, lower)
      return { lower, weight: clamped.sub(x0).div(x1.sub(x0)) }
    })
    const lowerIndices = brackets.map(({ lower }) => lower)
    const cell = stack(lowerIndices, 1).mul(this.gridStrides).sum(1)
    let corners = this.lut.indexSelect(0, cell.unsqueeze(-1).add(this.cornerOffsets))
    corners = corners.reshape([cell.size, ...queries.map(() => 2), ...this.valueShape])
    for (const { weight } of brackets) {
      const [lower, upper] = [corners.select(1, 0), corners.select(1, 1)]
      corners = lower.add(unsqueezeRight(weight, lower.rank - 1).mul(upper.sub(lower)))
    }
    if (this.scalingPosition !== null) {
      const scale = broadcast[this.scalingPosition].reshape([-1])
      corners = unsqueezeRight(scale, this.valueShape.length).mul(corners)
    }
    const result = corners.reshape([...batchShape, ...this.valueShape])
    const valueDims = this.valueShape.map((_, k) => k)
    return result.moveaxis(
      valueDims.map((k) => k - valueDims.length),
      valueDims,
    )
  }
}
