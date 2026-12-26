import { isFloating, stack, tidy } from '../tensor/index.ts'
import type { Index, Tensor } from '../tensor/index.ts'
import { normalizeIndices } from './reshape.ts'

/**
 * Replace dimensions along which all values are equal by singletons.
 *
 * Values count as equal if they differ by at most `tol`, for complex tensors in real and imaginary part; integers and
 * booleans are compared exactly. The values have to be read back to decide, so unlike the Python function this is
 * asynchronous. Returns a copy if dimensions were reduced, as a view would keep the memory of `x` alive, and a view if
 * nothing was reduced or broadcasted dimensions remain.
 *
 * @param x - Input tensor.
 * @param tol - Tolerance.
 * @param dims - Dimensions to try to reduce to singletons. By default all.
 * @returns A tensor that broadcasts to `x`, with the same number of dimensions.
 */
export async function reduceRepeat(x: Tensor, tol = 1e-6, dims?: readonly number[]): Promise<Tensor> {
  const candidates = dims === undefined ? x.shape.map((_, d) => d) : normalizeIndices(x.rank, dims, false)
  const singleton = x.shape.map((n, d) => candidates.includes(d) && (n === 1 || x.strides[d] === 0))
  const undecided = [...new Set(candidates)].filter((d) => !singleton[d])
  if (undecided.length && x.size) {
    const repeats = tidy(() => {
      // the comparison does not need gradients
      let values = x.detach()
      if (x.dtype === 'complex64') values = values.viewAsReal()
      if (x.dtype === 'bool') values = values.cast('int32')
      // if the distance between maximum and minimum is at most the tolerance, all values are the same
      const close = (high: Tensor, low: Tensor): Tensor => (isFloating(values.dtype) ? high.sub(low).le(tol) : high.eq(low))
      return stack(undecided.map((d) => close(values.max(d), values.min(d)).all()))
    })
    const constant = await repeats.data()
    repeats.dispose()
    undecided.forEach((d, k) => (singleton[d] = constant[k] !== 0))
  }
  return tidy(() => {
    const reduced = x.index(...singleton.map((s): Index => (s ? [0, 1] : null)))
    const broadcasted = reduced.shape.some((n, d) => n > 1 && reduced.strides[d] === 0)
    if (broadcasted || reduced.size === x.size) return reduced
    return reduced.copy()
  })
}
