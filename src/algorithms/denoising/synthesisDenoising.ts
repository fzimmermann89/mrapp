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

/** Options of {@link synthesisDenoising}. */
export interface SynthesisDenoisingOptions {
  /**
   * Initial coefficients of exactly the shape of the adjoint of the synthesis operator applied to the image.
   * Default: zeros with the dtype of that adjoint.
   */
  initialCodes?: Tensor
  /** Maximum number of accelerated PGD iterations, at least 1. Default 100. */
  maxIterations?: number
  /** Nonnegative tolerance of the relative change of the coefficients. Default 0, which disables early stopping. */
  tolerance?: number
  /**
   * Map from images to a penalty that defines the smooth baseline, including its strength and its boundaries, e.g.
   * a `FiniteDifferenceOp` along the last two dimensions scaled by `sqrt(beta)`. By default there is no baseline.
   */
  lowPassOperator?: LinearOperator
  /** Maximum number of CG iterations for the baseline, at least 1. Default 32. */
  maxIterationsLowPass?: number
  /**
   * Positive absolute tolerance of the residual norm of CG for the baseline; choose it according to the scale of
   * the image. Default 1e-6.
   */
  toleranceLowPass?: number
}

/**
 * Denoise by synthesis sparse coding with backtracked accelerated PGD.
 *
 * Without a low-pass operator, solves `c* = argmin_c 1/2 ||D c - y||_2^2 + sum_i w_i |c_i|` with {@link pgd} and
 * returns `D c*`. Complex coefficients are penalized by their magnitude.
 *
 * For convolutional denoising, use a `ConvolutionOp` that maps coefficient channels to one output channel,
 * followed by a `RearrangeOp('1 ... -> ...')` that removes that channel. Alternatively use the adjoint of an
 * operator from images to coefficients; that paired model can differ from a forward convolution in the
 * conventions for kernel and boundary.
 *
 * With a low-pass operator `B`, first the baseline `b = argmin_b 1/2 ||b - y||_2^2 + 1/2 ||B b||_2^2` is computed
 * with {@link cg} on `(I + B^H B) b = y`. Then the residual `y - b` is coded with the objective above and
 * `b + D c*` is returned. This is an explicit two-stage model, in general different from analysis denoising.
 *
 * PGD starts with the stepsize 0.9 divided by the estimated squared norm of `D`, or 1 if the norm is zero, with
 * backtracking by a factor of 0.5 as a safeguard.
 *
 * @param idata - Noisy image, as a tensor or an `IData`.
 * @param synthesisOperator - Linear map `D` from coefficients to images, with a true adjoint. The adjoint applied
 *   to the image determines shape and dtype of the coefficients.
 * @param regularizationWeight - Nonnegative finite scalar, or a map that broadcasts to the shape of the coefficients
 *   without expanding it.
 * @param options - See {@link SynthesisDenoisingOptions}.
 * @returns Denoised image of the type and shape of `idata`. For an `IData` the header is kept.
 * @throws If an option, the image, the weight or the initial coefficients are invalid.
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
