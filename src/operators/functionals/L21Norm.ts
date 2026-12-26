import { Tensor, broadcastShapes, expand, normalizeDim, sizeOf, tensor, where } from '../../tensor/index.ts'
import type { Shape } from '../../tensor/index.ts'
import { vectorNorm } from '../../utils/vectorNorm.ts'
import { ElementaryProximableFunctional, throwIfNegativeOrComplex } from '../Functional.ts'
import type { ElementaryFunctionalOptions } from '../Functional.ts'

/** Require one value of `value` per group: it broadcasts to `shape` and has size one along `group`. */
function checkGroupScalar(value: Shape, shape: Shape, group: number[], name: string): void {
  if (broadcastShapes(value, shape).some((n, d) => n !== shape[d])) throw new Error(`${name} must broadcast to the input shape`)
  if (group.some((d) => (value[d - shape.length + value.length] ?? 1) !== 1)) {
    throw new Error(`${name} must have singleton sizes along groupDims`)
  }
}

/**
 * L2,1 norm: sum or mean over `dims` of the Euclidean norms of `weight * (x - target)` over `groupDims`.
 *
 * `f(x) = sum_g || W_g (x_g - b_g) ||_2` for the groups `g` that `groupDims` span. `dims` defaults to all dimensions
 * that are not group dimensions. `weight` and `sigma` hold one value per group: they broadcast to the input and have
 * size one along `groupDims`.
 */
export class L21Norm extends ElementaryProximableFunctional {
  /** Dimensions over which the Euclidean norm is taken. */
  readonly groupDims: number[]

  /**
   * @param options - The parameters of an elementary functional and `groupDims`, the dimension or dimensions that form
   *   a group. `dims` are the dimensions over which the norms of the groups are summed, or with `divideByN` averaged.
   * @throws If `groupDims` is empty.
   */
  constructor(options: ElementaryFunctionalOptions & { groupDims: number | number[] }) {
    super(options)
    this.groupDims = [options.groupDims].flat()
    if (!this.groupDims.length) throw new Error('groupDims must be nonempty')
  }

  /** The broadcast `x - target`, the group and outer dimensions and the weights `|weight| / n`. */
  private prepare(x: Tensor): { diff: Tensor; group: number[]; outer: number[]; radius: Tensor } {
    const difference = x.sub(this.target)
    const diff = expand(difference, broadcastShapes(difference.shape, this.weight.shape))
    const group = this.groupDims.map((d) => normalizeDim(d, diff.rank))
    const outer = this.dims?.map((d) => normalizeDim(d, diff.rank)) ?? diff.shape.map((_, d) => d).filter((d) => !group.includes(d))
    if (new Set([...group, ...outer]).size !== group.length + outer.length) throw new Error('dims and groupDims must be unique and disjoint')
    checkGroupScalar(this.weight.shape, diff.shape, group, 'weight')
    const count = this.divideByN ? sizeOf(outer.map((d) => diff.shape[d])) : 1
    if (count === 0) throw new Error('Cannot average over zero outer groups')
    return { diff, group, outer, radius: this.weight.abs().div(count) }
  }

  /**
   * Compute the L2,1 norm.
   *
   * @param x - Input tensor.
   * @returns The sum, or with `divideByN` the mean, over `dims` of the Euclidean norms over `groupDims`. Group and
   *   outer dimensions are removed, or kept with size one with `keepdim`.
   * @throws If `dims` and `groupDims` overlap, or if the weight does not hold one value per group.
   */
  forward(x: Tensor): Tensor {
    const { diff, group, outer } = this.prepare(x)
    let value = vectorNorm(this.weight.mul(diff), group, true)
    if (outer.length && this.divideByN) value = value.mean(outer, true)
    else if (outer.length) value = value.sum(outer, true)
    if (!this.keepdim) value = value.squeeze([...group, ...outer])
    return value
  }

  /**
   * Apply the proximal mapping: shrink the norm of each group of `x - target` by `sigma * |weight| / n`, where `n` is
   * the number of groups with `divideByN` and one otherwise.
   *
   * @param x - Input tensor, which must already have the broadcast shape of `x`, `target` and `weight`.
   * @param sigma - Scaling factor, real and positive, with one value per group.
   * @returns `target + (x - target) * max(1 - threshold / ||x_g - target_g||_2, 0)`.
   * @throws If `sigma` is a negative number or a complex tensor, if it has more than one value per group, or if the
   *   shape of `x` would be expanded.
   */
  prox(x: Tensor, sigma: number | Tensor = 1): Tensor {
    throwIfNegativeOrComplex(sigma)
    const { diff, group, radius } = this.prepare(x)
    if (diff.shape.join() !== x.shape.join()) throw new Error('Proximal mappings cannot expand the input shape')
    checkGroupScalar(tensorShape(sigma), diff.shape, group, 'sigma')
    const norm = vectorNorm(diff, group, true)
    const threshold = radius.mul(sigma)
    const factor = where(norm.gt(threshold), threshold.div(where(norm.gt(0), norm, 1)).neg().add(1), 0)
    return where(threshold.eq(0), x, this.target.add(diff.mul(factor)))
  }

  /**
   * Apply the proximal mapping of the convex conjugate: project the groups of `x - sigma * target` onto Euclidean balls
   * of radius `|weight| / n`.
   *
   * @param x - Input tensor, which must already have the broadcast shape of `x`, `target` and `weight`.
   * @param sigma - Scaling factor, real and positive, with one value per group. Where it is zero, `x` is returned.
   * @returns The projected tensor in the shape of `x`.
   * @throws If `sigma` is a negative number or a complex tensor, if it has more than one value per group, or if the
   *   shape of `x` would be expanded.
   */
  override proxConvexConj(x: Tensor, sigma: number | Tensor = 1): Tensor {
    throwIfNegativeOrComplex(sigma)
    const { diff, group, radius } = this.prepare(x)
    if (diff.shape.join() !== x.shape.join()) throw new Error('Proximal mappings cannot expand the input shape')
    checkGroupScalar(tensorShape(sigma), diff.shape, group, 'sigma')
    const shifted = x.sub(this.target.mul(sigma))
    const denominator = vectorNorm(shifted, group, true).maximum(radius)
    const factor = radius.div(where(denominator.gt(0), denominator, 1))
    const step = sigma instanceof Tensor ? sigma : tensor(sigma)
    return where(step.eq(0), x, shifted.mul(factor))
  }
}

/** The shape of a tensor; empty for a number. */
const tensorShape = (value: number | Tensor): Shape => (value instanceof Tensor ? value.shape : [])
