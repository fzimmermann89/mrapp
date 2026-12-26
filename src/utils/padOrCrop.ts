import { padNd } from '../tensor/index.ts'
import type { PadMode, Tensor } from '../tensor/index.ts'
import { normalizeIndex } from './reshape.ts'

/**
 * Change the shape of `data` by center cropping or symmetric padding.
 *
 * The fftshift centre at `size // 2` of each dimension stays the centre: element `oldSize // 2` of the data ends up at
 * `newSize // 2`.
 *
 * @param data - Data to pad or crop.
 * @param newShape - Desired sizes of the dimensions `dims`.
 * @param dims - Dimensions that `newShape` corresponds to. By default the last `newShape.length` dimensions.
 * @param mode - Mode to use for padding.
 * @param value - Value to use for constant padding.
 * @returns Data padded or cropped to the shape, or `data` itself if it has the shape already.
 * @throws If `newShape` has more entries than `data` has dimensions or not as many as `dims`, or if `dims` has repeated
 *   values.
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
