import { Tensor, broadcastTensors, cat, complex, einsum, eye, isComplex, jvp, noGrad, solve } from '../tensor/index.ts'
import { ones, onesLike, promote, stack, tensor, tidy, zerosLike } from '../tensor/index.ts'
import { normalizeIndex } from '../utils/reshape.ts'
import { asFunction, extendDictionary } from './DictionaryMatchOp.ts'
import type { GeneratingFunction } from './DictionaryMatchOp.ts'
import { Operator } from './Operator.ts'

/** Prior of the parameters for `DifferentiableDictionaryMatchOp`. */
export interface DictionaryMatchOptions {
  /** Prior means, one per returned parameter, broadcastable to the shape `(...)` of the batch. */
  prior?: Tensor[]
  /** Diagonal prior precisions, one per returned parameter or one for all; finite, real and not negative. */
  priorPrecision?: Tensor[] | Tensor
  /** Also return the approximation of the signal. */
  returnSignal?: boolean
}

/**
 * Dictionary matching followed by one Gauss-Newton step, for example for magnetic resonance fingerprinting.
 *
 * Finds the dictionary entry `d` that maximises the absolute normalised dot product `|d / |d| . y / |y||` with
 * the signal `y` and uses its parameters as support point of a linear approximation of the signal model, whose
 * Jacobians are computed in `append`. The refinement is differentiable in the signal; the lookup is not.
 */
export class DifferentiableDictionaryMatchOp extends Operator<[Tensor], Tensor[]> {
  /** Parameters of the entries, each of shape `(entries)`, without the scaling parameter. */
  x: Tensor[] = []
  /** Normalised signals of the entries with shape `(m, entries)`. */
  y?: Tensor
  /** Derivatives of the signals with respect to each parameter in `x`, each of shape `(m, entries)`. */
  partials: Tensor[] = []
  normY?: Tensor
  batchSize: number
  private readonly f: (...x: Tensor[]) => Tensor
  private readonly indexOfScalingParameter: number | null

  /**
   * `generatingFunction` is a signal model with n inputs.
   *
   * Matching is insensitive to the scale of the signal. If the model has a scaling parameter, such as `m0` of
   * `InversionRecovery`, give its position as `indexOfScalingParameter` and it is computed after the matching;
   * otherwise the value returned for it is meaningless. `batchSize` is the number of signals matched at once.
   */
  constructor(generatingFunction: GeneratingFunction, options: { indexOfScalingParameter?: number | null; batchSize?: number } = {}) {
    super()
    this.f = asFunction(generatingFunction)
    this.indexOfScalingParameter = options.indexOfScalingParameter ?? null
    this.batchSize = options.batchSize ?? 64 * 1024
  }

  /** Add the signals of the model at the points `x` to the dictionary. The n tensors broadcast. */
  append(...x: Tensor[]): this {
    const [xList, partials, y, normY] = tidy(() => {
      let scalingPosition: number | null = null
      let primals = x
      if (this.indexOfScalingParameter !== null) {
        scalingPosition = normalizeIndex(x.length, this.indexOfScalingParameter)
        primals = x.with(scalingPosition, ones([], x[scalingPosition].dtype))
      }
      const stored = x.filter((_, k) => k !== scalingPosition)
      const zeros = primals.map(zerosLike)
      const derivatives = primals
        .map((p, k) => zeros.with(k, onesLike(p)))
        .filter((_, k) => k !== scalingPosition)
        .map((tangents) => jvp(this.f, primals, tangents))
      const partials = derivatives.map(([, [dy]]) => dy.reshape([dy.shape[0], -1]))
      const [[signal]] = derivatives[0]
      const xList = broadcastTensors(...stored).map((t) => t.reshape([-1]))
      const y = signal.reshape([signal.shape[0], -1])
      const normY = y.norm(0)
      return [xList, partials, y.div(normY), normY] as const
    })
    this.x = xList.map((added, k) => extendDictionary(this.x[k], added))
    this.partials = partials.map((added, k) => extendDictionary(this.partials[k], added))
    this.y = extendDictionary(this.y, y)
    this.normY = extendDictionary(this.normY, normY)
    return this
  }

  /**
   * Match signals of shape `(m, ...)`, optionally with a prior, and refine the parameters of the best entries
   * with one Gauss-Newton step.
   *
   * Returns the parameters, each of shape `(...)`, and with `returnSignal` the tuple of the parameters and the
   * approximation of the signal. Real parameters get real updates; complex parameters, including the scaling
   * parameter, are refined in their real and imaginary direction.
   */
  forward(inputSignal: Tensor, options?: DictionaryMatchOptions & { returnSignal?: false }): Tensor[]
  forward(inputSignal: Tensor, options: DictionaryMatchOptions & { returnSignal: true }): [Tensor[], Tensor]
  forward(inputSignal: Tensor, options: DictionaryMatchOptions = {}): Tensor[] | [Tensor[], Tensor] {
    const dictionary = this.y
    if (!dictionary || !this.normY) throw new Error('No keys in the dictionary. Please first add some x values using `append`.')
    const { prior, priorPrecision } = options
    const dtype = promote(inputSignal.dtype, dictionary.dtype)
    let nX = this.x.length
    let scalingPosition: number | null = null
    if (this.indexOfScalingParameter !== null) {
      nX += 1
      scalingPosition = normalizeIndex(nX, this.indexOfScalingParameter)
    }
    const normY = this.normY
    const normYSq = normY.square()
    const batchShape = inputSignal.shape.slice(1)
    let priorFlat: Tensor[] = []
    let precisionFlat: Tensor[] = []

    if ((prior === undefined) !== (priorPrecision === undefined)) {
      throw new Error('prior and priorPrecision must either both be provided or both be undefined.')
    }
    if (prior !== undefined && priorPrecision !== undefined) {
      if (prior.length !== nX) throw new Error('Prior must be an array of tensors matching the number of parameters.')
      const precisions = priorPrecision instanceof Tensor ? prior.map(() => priorPrecision) : priorPrecision
      if (precisions.length !== nX || precisions.some((lam) => isComplex(lam.dtype))) {
        throw new Error('priorPrecision must be an array of real tensors matching the number of parameters.')
      }
      const isReal = this.x.map((xK) => !isComplex(xK.dtype))
      if (scalingPosition !== null) isReal.splice(scalingPosition, 0, false)
      if (prior.some((p, k) => isComplex(p.dtype) && isReal[k])) throw new Error('Priors of real-valued parameters must be real.')
      priorFlat = prior.map((p) => p.expand(batchShape).reshape([-1]))
      precisionFlat = precisions.map((lam) => lam.expand(batchShape).cast('float32').reshape([-1]))
    }

    const signal = inputSignal.reshape([inputSignal.shape[0], -1]).transpose().cast(dtype)
    const chunks: Tensor[] = []
    for (let start = 0; start < signal.shape[0]; start += this.batchSize) {
      const chunk = (t: Tensor): Tensor => t.narrow(0, start, Math.min(this.batchSize, signal.shape[0] - start))
      const scores = (): Tensor => {
        const similarity = einsum('batch m, m idx -> batch idx', chunk(signal), dictionary.conj())
        let priorStored = priorFlat.map((p) => chunk(p).unsqueeze(-1))
        let precisionStored = precisionFlat.map((lam) => chunk(lam).unsqueeze(-1))
        let result = similarity.abs().square()
        if (priorFlat.length && scalingPosition !== null) {
          const scalePrecision = precisionStored[scalingPosition]
          const numerator = similarity.mul(normY).add(scalePrecision.mul(priorStored[scalingPosition]))
          result = numerator.abs().square().div(normYSq.add(scalePrecision))
          priorStored = priorStored.filter((_, k) => k !== scalingPosition)
          precisionStored = precisionStored.filter((_, k) => k !== scalingPosition)
        }
        priorStored.forEach((p, k) => (result = result.sub(precisionStored[k].mul(this.x[k].sub(p).abs().square()))))
        return result.argmax(1)
      }
      chunks.push(tidy(() => noGrad(scores)))
    }
    const idx = cat(chunks)

    let y = dictionary.indexSelect(1, idx).mul(normY.indexSelect(0, idx)).transpose()
    const x = this.x.map((xK) => xK.indexSelect(0, idx))
    let jCols = this.partials.map((p) => p.indexSelect(1, idx).transpose())
    if (scalingPosition !== null) {
      let scale = y.conj().mul(signal).sum(1)
      let weight = normYSq.indexSelect(0, idx)
      if (priorFlat.length) {
        scale = scale.add(precisionFlat[scalingPosition].mul(priorFlat[scalingPosition]))
        weight = weight.add(precisionFlat[scalingPosition])
      }
      scale = scale.div(weight)
      jCols = jCols.map((col) => col.mul(scale.unsqueeze(-1)))
      x.splice(scalingPosition, 0, scale)
      jCols.splice(scalingPosition, 0, y)
      y = y.mul(scale.unsqueeze(-1))
    }
    const j = stack(jCols, 2)
    const residual = signal.sub(y)
    let lhs = einsum('batch m row, batch m col -> batch row col', j.conj(), j)
    let rhs = einsum('batch m row, batch m -> batch row', j.conj(), residual)
    if (priorFlat.length) {
      const lam = stack(precisionFlat, 1)
      lhs = lhs.add(lam.unsqueeze(-1).mul(eye(nX)))
      rhs = rhs.add(
        lam.mul(
          stack(
            priorFlat.map((p, k) => p.sub(x[k])),
            1,
          ),
        ),
      )
    }

    // real unknowns: one per real parameter, two (directions 1 and i) per complex parameter
    const index = x.flatMap((xK, k) => (isComplex(xK.dtype) ? [k, k] : [k]))
    const direction = tensor(x.flatMap((xK) => (isComplex(xK.dtype) ? [1, complex(0, 1)] : [1])))
    lhs = direction.conj().unsqueeze(-1).mul(lhs.indexSelect(1, index).indexSelect(2, index)).mul(direction).real()
    rhs = direction.conj().mul(rhs.indexSelect(1, index)).real()
    const delta = solve(lhs, rhs.unsqueeze(-1)).squeeze(-1).mul(direction).indexAdd(1, index, nX)
    const params = x.map((xK, k) => {
      let d = delta.select(1, k)
      if (!isComplex(xK.dtype)) d = d.real()
      return xK.add(d).reshape(batchShape)
    })
    if (!options.returnSignal) return params
    const yApprox = y.add(einsum('batch m col, batch col -> batch m', j, delta))
    return [params, yApprox.transpose().reshape(inputSignal.shape)]
  }
}
