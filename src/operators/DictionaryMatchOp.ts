import { Tensor, broadcastTensors, cat, einsum, keep, ones, step, tidy } from '../tensor/index.ts'
import { normalizeIndex } from '../utils/reshape.ts'
import { Operator } from './Operator.ts'

/** A signal model given as an operator or as a function returning the signal. */
export type GeneratingFunction = Operator<Tensor[]> | ((...x: Tensor[]) => Tensor)

/** Largest number of similarities, signals times entries, that `DictionaryMatchOp` computes at once. */
const MAX_SIMILARITIES = 2 ** 25

export const asFunction = (f: GeneratingFunction): ((...x: Tensor[]) => Tensor) => (f instanceof Operator ? (...x) => f.forward(...x) : f)

/**
 * The entries `added` joined to the kept entries `old` of a dictionary along the last dimension, as a kept tensor.
 * Both arguments are disposed: `step` and `tidy` leave kept tensors alone.
 */
export function extendDictionary(old: Tensor | undefined, added: Tensor): Tensor {
  if (!old) return keep(added)
  const joined = keep(cat([old, added], -1))
  for (const replaced of [old, added]) replaced.dispose()
  return joined
}

/**
 * Dictionary matching, for example for magnetic resonance fingerprinting.
 *
 * Finds the dictionary entry `d` that maximises the absolute normalised dot product `|d / |d| . y / |y||` with
 * the signal `y` and returns the parameters `x` of the signal model that generated it, `d = d(x)`.
 * Entries are added with `append`. The operator is not differentiable.
 */
export class DictionaryMatchOp extends Operator<[Tensor], Tensor[]> {
  /** Parameters of the entries, each of shape `(entries)`, without the scaling parameter. */
  x: Tensor[] = []
  /** Normalised signals of the entries with shape `(m, entries)`. */
  y?: Tensor
  inverseNormY?: Tensor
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
    this.batchSize = options.batchSize ?? 1024 * 1024
  }

  /**
   * Add the signals of the model at the points `x` to the dictionary. The n tensors broadcast.
   *
   * Throws if a signal has a norm that is zero or not finite, and then leaves the dictionary unchanged. The check
   * reads a value back, so this is async.
   */
  async append(...x: Tensor[]): Promise<this> {
    const [xList, y, inverseNormY, valid] = tidy(() => {
      let args = x
      let stored = x
      if (this.indexOfScalingParameter !== null) {
        const scalingPosition = normalizeIndex(x.length, this.indexOfScalingParameter)
        args = x.with(scalingPosition, ones([], x[scalingPosition].dtype))
        stored = x.filter((_, k) => k !== scalingPosition)
      }
      const signal = this.f(...args)
      const xList = broadcastTensors(...stored).map((t) => t.reshape([-1]))
      const y = signal.reshape([signal.shape[0], -1])
      const inverseNormY = y.norm(0).reciprocal()
      return [xList, y.mul(inverseNormY), inverseNormY, inverseNormY.isFinite().logicalAnd(inverseNormY.gt(0)).all()] as const
    })
    const isValid = await valid.item()
    valid.dispose()
    if (!isValid) {
      step([xList, y, inverseNormY], () => undefined)
      throw new Error('Dictionary signals must have finite, positive inverse norms.')
    }
    this.x = xList.map((added, k) => extendDictionary(this.x[k], added))
    this.y = extendDictionary(this.y, y)
    if (this.indexOfScalingParameter !== null) this.inverseNormY = extendDictionary(this.inverseNormY, inverseNormY)
    else inverseNormY.dispose()
    return this
  }

  /**
   * Parameters of the best matching entries for signals of shape `(m, ...)`; each has shape `(...)`.
   *
   * With `indexOfScalingParameter` the scaling parameter is estimated and inserted at its position. The signals
   * are matched in chunks of at most `batchSize`, and of fewer if the similarities of a chunk with all entries
   * would exceed `MAX_SIMILARITIES` values.
   */
  forward(inputSignal: Tensor): Tensor[] {
    const dictionary = this.y
    if (!dictionary) throw new Error('No keys in the dictionary. Please first add some x values using `append`.')
    if (inputSignal.requiresGrad) {
      throw new Error('DictionaryMatchOp is not differentiable. Acknowledge by detaching the input signal.')
    }
    const batchShape = inputSignal.shape.slice(1)
    const signal = inputSignal.reshape([inputSignal.shape[0], -1]).transpose()
    const batchSize = Math.max(1, Math.min(this.batchSize, Math.floor(MAX_SIMILARITIES / dictionary.shape[1])))
    const conjugate = dictionary.conj()
    const matches: Tensor[][] = []
    for (let start = 0; start < signal.shape[0]; start += batchSize) {
      matches.push(
        tidy(() => {
          const chunk = signal.narrow(0, start, Math.min(batchSize, signal.shape[0] - start))
          const similarity = einsum('batch m, m idx -> batch idx', chunk, conjugate)
          const idx = similarity.abs().argmax(1)
          const match = this.x.map((x) => x.indexSelect(0, idx))
          if (this.indexOfScalingParameter !== null) {
            // the similarity with the matched entry is the inner product that gives the scale
            const scale = similarity.takeAlongDim(idx.unsqueeze(1), 1).squeeze(1).mul(this.inverseNormY!.indexSelect(0, idx))
            match.splice(normalizeIndex(match.length + 1, this.indexOfScalingParameter), 0, scale)
          }
          return match
        }),
      )
    }
    if (conjugate !== dictionary) conjugate.dispose()
    return step(matches, () => matches[0].map((_, k) => cat(matches.map((match) => match[k])).reshape(batchShape)))
  }
}
