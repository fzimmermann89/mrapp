import { Tensor, broadcastTensors, cat, einsum, keep, ones, step, tidy } from '../tensor/index.ts'
import { normalizeIndex } from '../utils/reshape.ts'
import { Operator } from './Operator.ts'

/** A signal model given as an operator or as a function returning the signal. */
export type GeneratingFunction = Operator<Tensor[]> | ((...x: Tensor[]) => Tensor)

/** Largest number of similarities, signals times entries, that `DictionaryMatchOp` computes at once. */
const MAX_SIMILARITIES = 2 ** 25

/**
 * A signal model as a function of its parameters that returns the signal.
 *
 * @param f - An operator, whose `forward` is called, or a function, which is returned as it is.
 * @returns The function.
 */
export const asFunction = (f: GeneratingFunction): ((...x: Tensor[]) => Tensor) => (f instanceof Operator ? (...x) => f.forward(...x) : f)

/**
 * Join new entries to the kept entries of a dictionary along the last dimension.
 *
 * Both arguments are disposed: `step` and `tidy` leave kept tensors alone.
 *
 * @param old - The kept entries, or `undefined` for an empty dictionary.
 * @param added - The entries to add.
 * @returns The joined entries as a kept tensor.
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
 * Performs absolute normalised dot product matching: finds the dictionary entry `d` that maximises
 * `|d / |d| . y / |y||` for the signal `y` and returns the parameters `x` of the signal model that generated it,
 * `d = d(x)`.
 *
 * The operator is constructed with a signal model. Entries are then added with `append`, which evaluates the model at
 * the given parameters. `forward` matches signals and returns the parameters of the matching entries. The operator is
 * not differentiable, and the signal to match must not require gradients.
 */
export class DictionaryMatchOp extends Operator<[Tensor], Tensor[]> {
  /** Parameters of the entries, each of shape `(entries)`, without the scaling parameter. */
  x: Tensor[] = []
  /** Normalised signals of the entries with shape `(m, entries)`. */
  y?: Tensor
  /**
   * Reciprocal norms of the signals of the entries before normalisation, with shape `(entries)`. Only stored with a
   * scaling parameter.
   */
  inverseNormY?: Tensor
  /** Number of signals matched at once. Reduce it to save memory. */
  batchSize: number
  /** The signal model as a function. */
  private readonly f: (...x: Tensor[]) => Tensor
  /** Position of the scaling parameter among the parameters of the model, or `null`. */
  private readonly indexOfScalingParameter: number | null

  /**
   * @param generatingFunction - Signal model with n inputs that returns a signal of shape `(m, ...)`.
   * @param options.indexOfScalingParameter - Position of a scaling parameter among the parameters of the model.
   *   Normalised dot product matching is insensitive to the scale of the signal. If the model has a scaling parameter,
   *   such as the equilibrium magnetization `m0` of `InversionRecovery` with the parameters `[m0, t1]` and the index 0,
   *   give its position and it is computed after the matching; otherwise the value returned for it is meaningless.
   * @param options.batchSize - Number of signals matched at once, `1024 * 1024` by default. Reduce it to save memory.
   */
  constructor(generatingFunction: GeneratingFunction, options: { indexOfScalingParameter?: number | null; batchSize?: number } = {}) {
    super()
    this.f = asFunction(generatingFunction)
    this.indexOfScalingParameter = options.indexOfScalingParameter ?? null
    this.batchSize = options.batchSize ?? 1024 * 1024
  }

  /**
   * Add entries to the dictionary: the signals of the model at the points `x`.
   *
   * The check of the norms reads a value back, so this is async.
   *
   * @param x - The points at which the model is evaluated: n tensors for a model with n inputs. They broadcast. The
   *   value given for a scaling parameter is ignored.
   * @returns This operator.
   * @throws If a signal has a norm that is zero or not finite. The dictionary is then left unchanged.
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
   * Match signals to the dictionary by the absolute normalised dot product.
   *
   * For each signal the entry of the dictionary with the highest similarity is found and the parameters that generated
   * it are returned. With `indexOfScalingParameter` the scaling parameter is estimated and inserted at its position.
   * The signals are matched in chunks of at most `batchSize`, and of fewer if the similarities of a chunk with all
   * entries would exceed `MAX_SIMILARITIES` values.
   *
   * @param inputSignal - Signals of shape `(m, ...)`, where `m` is the signal dimension, e.g. the number of time
   *   points, and `(...)` are batch dimensions.
   * @returns The parameters of the best matching entries, one tensor of shape `(...)` per parameter of the model.
   * @throws If the dictionary is empty or if `inputSignal` requires gradients.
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
