import { padNd } from '../tensor/index.ts'
import type { PadMode, Tensor } from '../tensor/index.ts'
import { normalizeIndex } from './reshape.ts'

/**
 * Change the shape of `data` by cropping or padding, preserving the fftshift centre at `size // 2`.
 *
 * `newShape` gives the sizes of the dimensions `dims`, or of the last dimensions if `dims` is not given.
 * `mode` is the padding mode and `value` the value of constant padding.
 */
export function padOrCrop(data: Tensor, newShape: readonly number[], dims?: readonly number[], mode: PadMode = 'constant', value = 0): Tensor {
  if (newShape.length > data.rank) throw new Error('length of new shape should not exceed dimensions of data')
  if (dims !== undefined && newShape.length !== dims.length) throw new Error('length of shape should match length of dim')
  const axes = dims?.map((d) => normalizeIndex(data.rank, d)) ?? newShape.map((_, k) => data.rank - newShape.length + k)
  if (axes.length !== new Set(axes).size) throw new Error('repeated values are not allowed in dims')
  const pad = axes.map((d, k): [number, number] => {
    const before = (newShape[k] >> 1) - (data.shape[d] >> 1)
    return [before, newShape[k] - data.shape[d] - before]
  })
  if (!pad.flat().some(Boolean)) return data
  return padNd(data, pad, { dims: axes, mode, value })
}
