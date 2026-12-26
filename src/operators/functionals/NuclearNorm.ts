import { eigh, expand, noGrad, normalizeDim, record, sizeOf, svd, tensor, where } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { ElementaryProximableFunctional, throwIfNegativeOrComplex } from '../Functional.ts'

/** Singular values `(*other, k)` of `x`, with the derivative `U diag(g) Vh`. */
function singularValues(x: Tensor): Tensor {
  return record(noGrad(() => svd(x)[1]), [x], (g) => {
    const [u, , vh] = noGrad(() => svd(x))
    return [u.mul(g.unsqueeze(-2)).matmul(vh)]
  })
}

/**
 * `U diag(s * factor(s)) Vh` for the singular value decomposition `U diag(s) Vh` of `x`.
 *
 * `factor` maps the singular values `(*other, k)`, which are zero or positive, to their scaling and must be finite
 * at zero. Calculated as `x V diag(factor(s)) V^H` from the eigenvectors of the smaller Gram matrix, which is
 * differentiable.
 */
function scaleSingularValues(x: Tensor, factor: (s: Tensor) => Tensor): Tensor {
  const wide = x.shape.at(-2)! < x.shape.at(-1)!
  const tall = wide ? x.adjoint() : x
  const [eigenvalues, v] = eigh(tall.adjoint().matmul(tall))
  const positive = eigenvalues.gt(0)
  const s = where(positive, where(positive, eigenvalues, 1).sqrt(), 0)
  const scaled = tall.matmul(v.mul(factor(s).unsqueeze(-2)).matmul(v.adjoint()))
  return wide ? scaled.adjoint() : scaled
}

/**
 * Weighted nuclear norm: the sum of the singular values of the matrices in the last two dimensions of `x - target`,
 * times `|weight|`, summed or averaged over `dims` (by default all leading dimensions).
 *
 * `weight` and `sigma` hold one value per matrix, broadcastable to `(*other, 1, 1)`. The functional is differentiable.
 */
export class NuclearNorm extends ElementaryProximableFunctional {
  /** The outer dimensions, the weights `|weight| / n` of shape `(*other, 1, 1)` and the broadcast target. */
  private prepare(x: Tensor): { outer: number[]; weight: Tensor; target: Tensor } {
    if (x.rank < 2) throw new Error('NuclearNorm requires at least two input dimensions')
    const outer = this.dims?.map((d) => normalizeDim(d, x.rank)) ?? x.shape.slice(2).map((_, d) => d)
    if (outer.some((d) => d >= x.rank - 2)) throw new Error('dim must exclude the last two matrix dimensions')
    let weight = expand(this.weight.abs(), [...x.shape.slice(0, -2), 1, 1])
    if (this.divideByN) {
      const count = sizeOf(outer.map((d) => x.shape[d]))
      if (count === 0) throw new Error('Cannot average over zero matrices')
      weight = weight.div(count)
    }
    return { outer, weight, target: expand(this.target, x.shape) }
  }

  /**
   * Compute the weighted nuclear norm.
   *
   * @param x - Matrices of shape `(*other, n, m)`.
   * @returns The sum, or with `divideByN` the mean, over `dims` of `|weight|` times the sum of the singular values of
   *   each matrix. With `keepdim` the reduced and the two matrix dimensions are kept with size one.
   * @throws If `x` has fewer than two dimensions or if `dims` contains one of the two matrix dimensions.
   */
  forward(x: Tensor): Tensor {
    const { outer, weight, target } = this.prepare(x)
    let value = singularValues(x.sub(target)).sum(-1).mul(weight.squeeze([-2, -1]))
    if (outer.length) value = value.sum(outer, this.keepdim)
    if (this.keepdim) value = value.index('...', 'new', 'new')
    return value
  }

  /**
   * Apply the proximal mapping: soft thresholding of the singular values of `x - target` by `sigma * |weight| / n`,
   * where `n` is the number of matrices along `dims` with `divideByN` and one otherwise.
   *
   * @param x - Matrices of shape `(*other, n, m)`.
   * @param sigma - Scaling factor, real and positive, broadcastable to `(*other, 1, 1)`.
   * @returns `target + U diag(max(s - threshold, 0)) Vh` for the singular value decomposition `U diag(s) Vh` of
   *   `x - target`.
   * @throws If `sigma` is a negative number or a complex tensor.
   */
  prox(x: Tensor, sigma: number | Tensor = 1): Tensor {
    throwIfNegativeOrComplex(sigma)
    const { weight, target } = this.prepare(x)
    const threshold = weight.mul(expand(tensor(sigma), weight.shape))
    const level = threshold.squeeze(-1)
    const shrink = (s: Tensor): Tensor => where(s.gt(level), level.div(where(s.gt(0), s, 1)).neg().add(1), 0)
    return where(threshold.eq(0), x, scaleSingularValues(x.sub(target), shrink).add(target))
  }

  /**
   * Apply the proximal mapping of the convex conjugate: the projection of `x - sigma * target` onto the ball of radius
   * `|weight| / n` of the spectral norm, which clips the singular values.
   *
   * @param x - Matrices of shape `(*other, n, m)`.
   * @param sigma - Scaling factor, real and positive, broadcastable to `(*other, 1, 1)`. Where it is zero, `x` is
   *   returned.
   * @returns `U diag(min(s, radius)) Vh` for the singular value decomposition `U diag(s) Vh` of `x - sigma * target`.
   * @throws If `sigma` is a negative number or a complex tensor.
   */
  override proxConvexConj(x: Tensor, sigma: number | Tensor = 1): Tensor {
    throwIfNegativeOrComplex(sigma)
    const { weight: radius, target } = this.prepare(x)
    const step = expand(tensor(sigma), radius.shape)
    const level = radius.squeeze(-1)
    const clip = (s: Tensor): Tensor => where(s.gt(level), level.div(where(s.gt(0), s, 1)), 1)
    return where(step.eq(0), x, scaleSingularValues(x.sub(step.mul(target)), clip))
  }
}
