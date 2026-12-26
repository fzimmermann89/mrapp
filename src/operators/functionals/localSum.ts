import { conv, ones } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'

/**
 * The window of size `windowSize` along the last three dimensions of `shape`, with size one where the dimension has
 * size one.
 *
 * @param shape - Shape of a volume `(*other, z, y, x)`.
 * @param windowSize - Size of the window along dimensions with more than one element.
 * @returns The three sizes of the window.
 */
export const windowOf = (shape: readonly number[], windowSize: number): number[] => shape.slice(-3).map((n) => (n > 1 ? windowSize : 1))

/**
 * Sums over all windows of size `window` that lie inside the last `window.length` dimensions.
 *
 * @param x - Tensor of shape `(*other, n_1, ..., n_d)`.
 * @param window - Size of the window along each of the last `d` dimensions.
 * @returns The sums with shape `(*other, n_1 - window_1 + 1, ..., n_d - window_d + 1)`.
 * @throws If a window is larger than its dimension.
 */
export function localSum(x: Tensor, window: number[]): Tensor {
  window.forEach((w, k) => {
    const d = k - window.length
    if (w === 1) return
    if (x.shape.at(d)! < w) throw new Error(`A window of size ${w} does not fit into a dimension of size ${x.shape.at(d)}`)
    x = conv(x, ones([w]), { dims: [d] })
  })
  return x
}

/**
 * Largest values of all windows of size `window` that lie inside the last `window.length` dimensions.
 *
 * @param x - Real tensor of shape `(*other, n_1, ..., n_d)`.
 * @param window - Size of the window along each of the last `d` dimensions.
 * @returns The maxima with shape `(*other, n_1 - window_1 + 1, ..., n_d - window_d + 1)`.
 */
export function localMax(x: Tensor, window: number[]): Tensor {
  window.forEach((w, k) => {
    const d = x.rank - window.length + k
    const m = x.shape[d] - w + 1
    const shifted = Array.from({ length: w }, (_, shift) => x.narrow(d, shift, m))
    x = shifted.reduce((a, b) => a.maximum(b))
  })
  return x
}
