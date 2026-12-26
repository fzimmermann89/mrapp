import { cg } from '../../algorithms/optimizers/cg.ts'
import type { CsmData } from '../../data/CsmData.ts'
import { KData } from '../../data/KData.ts'
import type { LinearOperator } from '../../operators/LinearOperator.ts'
import { SensitivityOp } from '../../operators/SensitivityOp.ts'
import { item, tensor, tidyAsync } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'

export interface ConjugateGradientDCOptions {
  /** Tolerance of the residual relative to the norm of the right hand side. Default 1e-6. */
  tolerance?: number
  /** Maximum number of iterations. Default 100. */
  maxIterations?: number
}

/**
 * Conjugate gradient data consistency.
 *
 * Solves `min_x ||A x - y||_2^2 + w ||x - image||_2^2` for the acquisition operator `A`, the k-space data `y` and
 * the regularization weight `w`, i.e. `(A^H A + w) x = A^H y + w image`. The iteration starts from `image`.
 */
export class ConjugateGradientDC {
  /** Logarithm of the regularization weight, as trained by the Python module. */
  logWeight: Tensor
  tolerance: number
  maxIterations: number

  /** `regularizationWeight` is a positive scalar, the exponential of the trained `log_weight`. */
  constructor(regularizationWeight: number | Tensor, options: ConjugateGradientDCOptions = {}) {
    if (typeof regularizationWeight === 'number' && !(regularizationWeight > 0)) throw new Error('Regularization weight must be positive')
    const weight = tensor(regularizationWeight)
    if (weight.rank !== 0) throw new Error('Regularization weight must be a scalar')
    this.logWeight = weight.log()
    this.tolerance = options.tolerance ?? 1e-6
    this.maxIterations = options.maxIterations ?? 100
  }

  /**
   * Apply the data consistency to the current image estimate.
   *
   * `fourierOp` matches the k-space `data`; it may be any linear acquisition operator. With `csm` the image is a
   * coil-combined image with a singleton coil dimension, and so is the result. An `image` that broadcasts to the
   * shape of the result is expanded.
   */
  forward(image: Tensor, data: KData | Tensor, fourierOp: LinearOperator, csm?: Tensor | CsmData): Promise<Tensor> {
    return tidyAsync((own) => {
      const [gram, zeroFilled] = own(() => {
        let acquisition = fourierOp
        if (csm !== undefined) acquisition = fourierOp.compose(new SensitivityOp(csm))
        return [acquisition.gram, acquisition.adjoint(data instanceof KData ? data.data : data)]
      })
      return this.solve(image, zeroFilled, gram)
    })
  }

  /**
   * `forward` for the adjoint of the acquisition operator applied to the data, `zeroFilled`, and the `gram` of the
   * acquisition operator, which an unrolled network calculates once for all its iterations.
   */
  solve(image: Tensor, zeroFilled: Tensor, gram: LinearOperator): Promise<Tensor> {
    return tidyAsync(async (own) => {
      const [operator, rightHandSide] = own(() => {
        const weight = this.logWeight.exp()
        return [gram.add(weight), zeroFilled.add(image.mul(weight))]
      })
      // without a tolerance nothing is read back; the norm is clipped in case the right hand side is zero
      let tolerance = 0
      if (this.tolerance > 0) tolerance = this.tolerance * Math.max(await item(() => rightHandSide.norm()), 1e-6)
      const initialValue = own(() => image.expand(rightHandSide.shape).cast(rightHandSide.dtype))
      return cg(operator, rightHandSide, { initialValue, tolerance, maxIterations: this.maxIterations })
    })
  }
}
