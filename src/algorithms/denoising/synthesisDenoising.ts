import { IData } from '../../data/IData.ts'
import { L1Norm } from '../../operators/functionals/L1Norm.ts'
import { L2NormSquared } from '../../operators/functionals/L2NormSquared.ts'
import { IdentityOp } from '../../operators/LinearOperator.ts'
import type { LinearOperator } from '../../operators/LinearOperator.ts'
import { Generator, Tensor, isComplex, isFloating, item, tidy, tidyAsync, zeros } from '../../tensor/index.ts'
import { cg } from '../optimizers/cg.ts'
import { pgd } from '../optimizers/pgd.ts'
import type { PGDStatus } from '../optimizers/pgd.ts'
import { coefficientWeight } from './analysisDenoising.ts'

export interface SynthesisDenoisingOptions {
  /** Initial coefficients of the shape of the adjoint of the operator applied to the image, by default zero. */
  initialCodes?: Tensor
  /** Maximum number of accelerated PGD iterations. */
  maxIterations?: number
  /** Tolerance of the relative change of the coefficients. Zero disables early stopping. */
  tolerance?: number
  /** Maps images to a penalty that defines a smooth baseline, e.g. a scaled `FiniteDifferenceOp`. */
  lowPassOperator?: LinearOperator
  /** Maximum number of CG iterations for the baseline. */
  maxIterationsLowPass?: number
  /** Absolute tolerance of the residual norm of CG for the baseline. */
  toleranceLowPass?: number
}

/**
 * Denoise by synthesis sparse coding with backtracked accelerated PGD.
 *
 * Solves `c* = argmin_c 1/2 ||D c - y||^2 + sum_i w_i |c_i|` for the synthesis operator `D`, which maps
 * coefficients to images, and returns `D c*`. Complex coefficients are penalised by their magnitude.
 *
 * With a low pass operator `B` the baseline `b = argmin_b 1/2 ||b - y||^2 + 1/2 ||B b||^2` is computed first
 * with CG, then the residual `y - b` is coded and `b + D c*` is returned.
 *
 * PGD starts with the step 0.9 divided by the estimated squared norm of `D`. The result has the type and shape
 * of `idata`, a tensor or an `IData`, whose header is kept.
 */
export async function synthesisDenoising<Image extends Tensor | IData>(
  idata: Image,
  synthesisOperator: LinearOperator,
  regularizationWeight: number | Tensor,
  options: SynthesisDenoisingOptions = {},
): Promise<Image> {
  const { initialCodes, maxIterations = 100, tolerance = 0, lowPassOperator, maxIterationsLowPass = 32, toleranceLowPass = 1e-6 } = options
  if (maxIterations < 1) throw new Error('maxIterations must be positive')
  if (!Number.isFinite(tolerance) || tolerance < 0) throw new Error('tolerance must be finite and nonnegative')
  if (maxIterationsLowPass < 1) throw new Error('maxIterationsLowPass must be positive')
  if (!Number.isFinite(toleranceLowPass) || toleranceLowPass <= 0) throw new Error('toleranceLowPass must be finite and positive')
  const image = idata instanceof Tensor ? idata : idata.data
  if (!isFloating(image.dtype) || image.size === 0) throw new Error('image must be a nonempty floating point or complex tensor')
  const reference = tidy(() => synthesisOperator.adjoint(image))
  const { shape, dtype } = reference
  reference.dispose()
  const weight = await coefficientWeight(regularizationWeight, shape)
  let codes = zeros(shape, dtype)
  if (initialCodes) {
    if (initialCodes.shape.join() !== shape.join()) throw new Error('initial value must have exactly the expected shape')
    if (isComplex(initialCodes.dtype) && !isComplex(dtype)) throw new Error('initial value must not introduce a complex dtype')
    codes = initialCodes.cast(dtype)
  }
  let baseline = zeros(image.shape, image.dtype)
  if (lowPassOperator) {
    const options = { initialValue: image, maxIterations: maxIterationsLowPass, tolerance: toleranceLowPass }
    baseline = await cg(new IdentityOp().add(lowPassOperator.gram), image, options)
  }
  const normSquared = await tidyAsync(async (own) => {
    const norm = own(await synthesisOperator.operatorNorm(own(() => new Generator(0).randn(shape, dtype))))
    return own(() => norm.square()).item()
  })
  const stepsize = normSquared > 0 ? 0.9 / normSquared : 1

  let previous = codes.detach()
  const stop = async ({ solution: [current] }: PGDStatus): Promise<boolean> => {
    const proceed = await item(() => current.sub(previous).norm().gt(current.norm().mul(tolerance)))
    previous.dispose()
    previous = current.detach()
    return proceed !== 0
  }
  codes = await pgd(new L2NormSquared({ target: image.sub(baseline) }).compose(synthesisOperator).rmul(0.5), new L1Norm({ weight }), codes, {
    maxIterations,
    stepsize,
    backtrackFactor: 0.5,
    convergentIteratesVariant: true,
    callback: tolerance ? stop : undefined,
  })
  previous.dispose()
  const result = tidy(() => synthesisOperator.forward(codes).add(baseline))
  return (idata instanceof Tensor ? result : new IData(result, idata.header)) as Image
}
