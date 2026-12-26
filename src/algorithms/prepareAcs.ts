import { DcfData } from '../data/DcfData.ts'
import type { KData } from '../data/KData.ts'
import { SpatialDimension } from '../data/SpatialDimension.ts'
import { TrajType } from '../data/enums.ts'
import { FastFourierOp } from '../operators/FastFourierOp.ts'
import { FourierOp } from '../operators/FourierOp.ts'
import { sizeOf, stack, tidy, tidyAsync } from '../tensor/index.ts'
import type { Tensor } from '../tensor/index.ts'

type Size3 = [number, number, number]

/** Start of a centered crop from `old` to `size` elements that keeps the zero frequency at `size // 2`. */
const cropStart = (old: number, size: number): number => (old >> 1) - (size >> 1)

/** Round to the nearest integer, and halves to the even one. */
const roundHalfEven = (value: number): number => {
  const rounded = Math.round(value)
  return rounded - value === 0.5 && rounded % 2 !== 0 ? rounded - 1 : rounded
}

/** Expand scalar widths on active axes and validate explicit extents. */
function requestedShape(size: number | SpatialDimension<number>, encoded: Size3): Size3 {
  if (typeof size !== 'number' && !(size instanceof SpatialDimension)) throw new Error('ACS size must be an integer or SpatialDimension of integers.')
  const shape = typeof size === 'number' ? (encoded.map((n) => (n > 1 ? size : 1)) as Size3) : size.zyx
  if (shape.some((n, d) => !Number.isInteger(n) || n < 1 || n > encoded[d])) {
    throw new Error('ACS size must contain positive integer widths no larger than the encoding matrix.')
  }
  if (typeof size === 'number' && size < 1) throw new Error('ACS size must be a positive integer.')
  return shape
}

/**
 * Choose one centered box supported by every batch.
 *
 * `available` marks for each batch the supported points of the centered `window`; without `size` the largest
 * supported square or cube is chosen.
 */
function selectShape(available: Uint8Array, window: Size3, encoded: Size3, size?: number | SpatialDimension<number>): Size3 {
  const active = encoded.filter((n) => n > 1)
  const widths = active.length ? Array.from({ length: Math.min(...active) }, (_, k) => Math.min(...active) - k) : [1]
  const candidates = size !== undefined ? [requestedShape(size, encoded)] : widths.map((width) => requestedShape(width, encoded))
  const nWindow = sizeOf(window)
  const supported = candidates.find((shape) => {
    const [z0, y0, x0] = shape.map((n, d) => cropStart(window[d], n))
    for (let first = 0; first < available.length; first += nWindow) {
      for (let z = z0; z < z0 + shape[0]; z++) {
        for (let y = y0; y < y0 + shape[1]; y++) {
          const row = first + (z * window[1] + y) * window[2]
          if (available.subarray(row + x0, row + x0 + shape[2]).includes(0)) return false
        }
      }
    }
    return true
  })
  if (!supported) throw new Error('No adequately covered centered ACS region of the requested size is available.')
  return supported
}

/**
 * For each batch the number of points of `coords` whose nearest bin is a given bin of the centered `window`, and
 * for each point the flat index of its bin, `-1` outside the window.
 *
 * `coords` holds the three coordinates of the points of all batches one after the other.
 */
function binPoints(coords: Float32Array, window: Size3, nBatches: number): [counts: Int32Array, bins: Int32Array] {
  const nPoints = coords.length / 3
  const counts = new Int32Array(nBatches * sizeOf(window))
  const bins = new Int32Array(nPoints).fill(-1)
  for (let i = 0; i < nPoints; i++) {
    const offset = window.map((n, d) => roundHalfEven(coords[d * nPoints + i]) + (n >> 1))
    if (offset.every((o, d) => o >= 0 && o < window[d])) {
      bins[i] = (offset[0] * window[1] + offset[1]) * window[2] + offset[2]
      counts[Math.floor(i / (nPoints / nBatches)) * sizeOf(window) + bins[i]]++
    }
  }
  return [counts, bins]
}

/**
 * Prepare centered Cartesian calibration k-space.
 *
 * Cartesian samples are extracted exactly and have to cover the region exactly once. Non-Cartesian samples are
 * gridded approximately with a density compensated adjoint on the encoding grid followed by an FFT. A single
 * Voronoi density calculation supplies the weights of the adjoint of the full trajectory.
 *
 * The automatic size for non-Cartesian data rounds the samples to the nearest bin of the encoding grid and
 * chooses the largest centered square or cube without empty bins in any batch of the trajectory. Repeated samples
 * do not improve the occupancy. This heuristic is sensitive to the alignment of the samples and can underestimate
 * the useful calibration size; it does not guarantee the quality of the calibration. An explicit size for
 * non-Cartesian data skips this estimate and is only checked against the encoding matrix.
 *
 * @param kdata - Acquired data and trajectory, in units of the encoding grid. The samples have to be in the coil
 *   basis intended for the reconstruction, including any prewhitening. Batches are processed separately and are
 *   never averaged.
 * @param size - Calibration widths in z, y, x. A number requests a square or cube on the active encoding axes, with
 *   singleton axes unchanged. If omitted, the largest centered square or cube supported in every batch is used.
 * @returns Centered Cartesian calibration data, shape `(..., coils, kz, ky, kx)`. The frequency spacing corresponds
 *   to the encoding FOV, not to the reconstruction matrix.
 * @throws If the size or the trajectory is invalid, the automatic sizing finds no covered centre, or an explicit
 *   Cartesian block has missing or repeated samples.
 */
export async function prepareAcs(kdata: KData, size?: number | SpatialDimension<number>): Promise<Tensor> {
  const encoded = kdata.header.encodingMatrix.zyx
  if (size !== undefined) requestedShape(size, encoded)
  const acquisitionShape = kdata.shape
  const [nCoils, ...acquired] = acquisitionShape.slice(-4)
  const cartesian = (await kdata.traj.typeAlongKzyx()).every((type) => type & TrajType.ONGRID)
  // broadcast trajectory batches stay compact for the non-Cartesian coverage check
  const trajectoryShape = cartesian ? [...acquisitionShape.slice(0, -4), 1, ...acquired] : kdata.traj.shape
  const nPoints = sizeOf(trajectoryShape.slice(-3))
  const nBatches = sizeOf(trajectoryShape) / nPoints
  const stacked = tidy(() => stack([kdata.traj.kz, kdata.traj.ky, kdata.traj.kx].map((k) => k.expand(trajectoryShape))))
  const coords = (await stacked.data()) as Float32Array
  stacked.dispose()
  if (!coords.every(Number.isFinite)) throw new Error('ACS preparation requires finite trajectory coordinates.')
  const active = encoded.filter((n) => n > 1)
  const maxWindow = requestedShape(active.length ? Math.min(...active) : 1, encoded)

  if (cartesian) {
    const window = size === undefined ? maxWindow : requestedShape(size, encoded)
    const [counts] = binPoints(coords, window, nBatches)
    const shape = selectShape(Uint8Array.from(counts, (count) => Number(count === 1)), window, encoded, size)
    // sort the samples inside the selected block into the grids of all batches
    const [, bins] = binPoints(coords, shape, nBatches)
    const selected = Array.from(bins.keys()).filter((i) => bins[i] >= 0)
    const target = selected.map((i) => Math.floor(i / nPoints) * sizeOf(shape) + bins[i])
    return tidy(() =>
      kdata.data
        .expand(acquisitionShape)
        .reshape([nBatches, nCoils, nPoints])
        .moveaxis(1, 0)
        .flatten(1)
        .indexSelect(1, selected)
        .indexAdd(1, target, nBatches * sizeOf(shape))
        .reshape([nCoils, nBatches, ...shape])
        .moveaxis(0, 1)
        .reshape([...acquisitionShape.slice(0, -4), nCoils, ...shape]),
    )
  }

  let shape: Size3
  if (size === undefined) {
    const [counts] = binPoints(coords, maxWindow, nBatches)
    shape = selectShape(Uint8Array.from(counts, Math.sign), maxWindow, encoded)
  } else {
    shape = requestedShape(size, encoded)
  }
  // the encoded image grid keeps the frequency spacing and FOV consistent with the ACS
  const fourier = await FourierOp.fromKData(kdata, kdata.header.encodingMatrix)
  return tidyAsync(async (own) => {
    const dcf = own(await DcfData.fromTrajVoronoi(kdata.traj))
    return own(() => {
      const coilImages = fourier.adjoint(dcf.asOperator().forward(kdata.data.expand(acquisitionShape)))
      const grid = new FastFourierOp({ dims: [-3, -2, -1] }).forward(coilImages)
      return grid.index('...', ...shape.map((n, d): [number, number] => [cropStart(grid.shape.at(d - 3)!, n), cropStart(grid.shape.at(d - 3)!, n) + n]))
    })
  })
}
