import { KData } from '../data/KData.ts'
import { KTrajectory } from '../data/KTrajectory.ts'
import { broadcastTensors, einsum, lstsq, polar, stack, svdvals, tensor, tidy, tidyAsync } from '../tensor/index.ts'
import type { Tensor } from '../tensor/index.ts'

/** Options of {@link Ring.create}. */
export interface RingOptions {
  /** Number of partner spokes used for each spoke. The spokes closest to orthogonal are chosen. Default 1. */
  nIntersections?: number
  /**
   * Maximum distance of an intersection from the nominal k-space center along a spoke, in units of the
   * trajectory. Should be larger than the expected shifts. Default 1.
   */
  searchRadius?: number
  /** Target spacing of the fine grid along each spoke, in units of the trajectory. Default 0.01. */
  resolution?: number
  /** Fraction of the field-of-view along the readout that is kept by the low-pass filter. Default 0.6. */
  cropFactor?: number
}

/**
 * Gradient delay correction of 2D radial acquisitions with RING.
 *
 * Gradient delays shift each radial spoke by `S n`, where `n` is the unit vector along the readout direction of
 * the spoke and `S` is a symmetric matrix. In radial spoke intersections for gradient delay estimation (RING)
 * [ROS2019], `S` is estimated from the intersection points of (nearly) orthogonal spokes:
 *
 * - Each spoke is low-pass filtered and interpolated to a fine grid around the nominal k-space center.
 * - For each spoke and its partner spokes, the pair of samples with the most similar signal in all coils is
 *   considered as the intersection of both spokes.
 * - As both spokes are at the same true k-space position at the intersection, each intersection gives two linear
 *   equations for `S`, which are solved in the least squares sense.
 *
 * All readouts of the k-space data are used to estimate a single `S`. The readouts have to be straight,
 * equidistantly sampled lines within the same kx-ky plane passing close to the k-space center and should have the
 * same contrast. Few spokes are sufficient [ROS2019], but the signal has to differ between the coils. The estimate
 * can be inaccurate for single-coil data.
 *
 * `await Ring.create(kdata)` estimates the delays and `correct` returns a copy of k-space data or of a trajectory
 * with the corrected trajectory. The estimate can be obtained from a subset of the readouts and applied to all.
 *
 * References:
 * - [ROS2019] Rosenzweig S, Holme HCM, Uecker M (2019) Simple auto-calibrated gradient delay estimation from few
 *   spokes using Radial Intersections (RING). MRM 81(3) https://doi.org/10.1002/mrm.27506
 */
export class Ring {
  /** Symmetric matrix `S` of shape `(2, 2)` with the elements `((Syy, Sxy), (Sxy, Sxx))`, in units of the trajectory. */
  readonly delay: Tensor

  /**
   * Wrap a known delay matrix. Use {@link Ring.create} to estimate it from data.
   *
   * @param delay - Symmetric matrix `S` of shape `(2, 2)` with the elements `((Syy, Sxy), (Sxy, Sxx))`.
   */
  constructor(delay: Tensor) {
    this.delay = delay
  }

  /**
   * Estimate the gradient delays.
   *
   * @param kdata - K-space data of a 2D radial acquisition with the nominal trajectory.
   * @param options - See {@link RingOptions}.
   * @returns The estimate. A warning is logged if an intersection is at the border of the search region.
   * @throws If the readouts are not straight, equidistantly sampled lines within one kx-ky plane, if they do not
   *   cover the search region around the k-space center, or if the intersecting spokes have less than three
   *   different directions.
   */
  static async create(kdata: KData, options: RingOptions = {}): Promise<Ring> {
    const { nIntersections = 1, searchRadius = 1.0, resolution = 0.01, cropFactor = 0.6 } = options
    const nK0 = kdata.data.shape.at(-1)!
    const nCoils = kdata.data.shape.at(-4)!
    const nSpokes = kdata.data.size / (nCoils * nK0)
    const trajShape = [...kdata.data.shape.slice(0, -4), 1, ...kdata.data.shape.slice(-3)]
    const stacked = tidy(() => stack([kdata.traj.kz, kdata.traj.ky, kdata.traj.kx].map((k) => k.expand(trajShape))))
    const coords = (await stacked.data()) as Float32Array
    stacked.dispose()
    const at = (axis: number, spoke: number, k0: number): number => coords[(axis * nSpokes + spoke) * nK0 + k0]
    if (coords.subarray(0, nSpokes * nK0).some((kz) => !(Math.abs(kz - coords[0]) <= 1e-8 + 1e-5 * Math.abs(coords[0])))) {
      throw new Error('RING requires all readouts to be within the same kx-ky plane.')
    }

    // nominal positions of each spoke are offset + spacing * (k0 - centerIdx) * direction, as (y, x)
    const spokes = Array.from({ length: nSpokes }, (_, spoke) => {
      const first = [at(1, spoke, 0), at(2, spoke, 0)]
      const difference = first.map((start, axis) => at(axis + 1, spoke, nK0 - 1) - start)
      const length = Math.hypot(...difference)
      const spacing = length / (nK0 - 1)
      const direction = difference.map((d) => d / Math.max(length, 1e-12))
      const centerIdx = -(first[0] * direction[0] + first[1] * direction[1]) / spacing
      const offset = first.map((start, axis) => start + spacing * centerIdx * direction[axis])
      return { spacing, direction, centerIdx, offset }
    })
    const tolerance = 1e-2 * Math.min(...spokes.map(({ spacing }) => spacing))
    const straight = spokes.every(({ spacing, direction, centerIdx, offset }, spoke) =>
      direction.every((d, axis) => {
        for (let k0 = 0; k0 < nK0; k0++) {
          const nominal = offset[axis] + spacing * (k0 - centerIdx) * d
          if (!(Math.abs(at(axis + 1, spoke, k0) - nominal) <= tolerance + 1e-5 * Math.abs(nominal))) return false
        }
        return true
      }),
    )
    if (!straight) throw new Error('RING requires readouts that are straight, equidistantly sampled lines.')

    // fine grid along each spoke around the nominal k-space center
    const nFine = 2 * Math.round(searchRadius / resolution) + 1
    const fineK = Array.from({ length: nFine }, (_, f) => -searchRadius + (2 * searchRadius * f) / (nFine - 1))
    if (spokes.some(({ spacing, centerIdx }) => centerIdx - searchRadius / spacing < 0 || centerIdx + searchRadius / spacing > nK0 - 1)) {
      throw new Error('The search region around the k-space center is not covered by all readouts.')
    }

    // the intersection of each spoke with its most orthogonal partners is at the most similar fine samples
    const pairs = spokes.flatMap(({ direction }, i) => {
      const sine = spokes.map((other) => Math.abs(direction[0] * other.direction[1] - direction[1] * other.direction[0]))
      const partners = Array.from(sine.keys()).sort((a, b) => sine[b] - sine[a])
      return partners.slice(0, nIntersections).flatMap((j) => (sine[j] > 1e-3 ? [[i, j]] : []))
    })
    if (pairs.length < 2) throw new Error('RING requires intersecting spokes with at least three different directions.')
    const [spokeI, spokeJ] = [0, 1].map((side) => pairs.map((pair) => pair[side]))

    const closest = tidy(() => {
      // low-pass filter by cropping the 1D projections and interpolate the spokes to the fine grid
      const nCrop = Math.round(cropFactor * nK0)
      const x = Array.from({ length: nCrop }, (_, k) => k - (nCrop >> 1))
      const projection = kdata.data
        .moveaxis(-4, -2)
        .reshape([nSpokes, nCoils, nK0])
        .ifft(-1)
        .indexSelect(
          -1,
          x.map((k) => (k + nK0) % nK0),
        )
      const phase = tensor(Float32Array.from(x, (k) => ((2 * Math.PI) / nK0) * k)).unsqueeze(-1)
      const fineIdx = tensor(Float32Array.from(spokes.flatMap(({ spacing, centerIdx }) => fineK.map((k) => centerIdx + k / spacing))), { shape: [nSpokes, 1, nFine] })
      const fine = einsum('spokes coils x, spokes x fine -> spokes coils fine', projection, polar(1, phase.mul(fineIdx).neg()))
      const energy = fine.abs().square().sum(1)
      const cross = einsum('pairs coils fineI, pairs coils fineJ -> pairs fineI fineJ', fine.indexSelect(0, spokeI), fine.indexSelect(0, spokeJ).conj())
      const squaredDifference = energy.indexSelect(0, spokeI).unsqueeze(-1).add(energy.indexSelect(0, spokeJ).unsqueeze(-2)).sub(cross.real().mul(2))
      return squaredDifference.flatten(1).argmin(-1)
    })
    const fineIJ = Array.from(await closest.data(), (flat) => [Math.floor(flat / nFine), flat % nFine])
    closest.dispose()
    if (fineIJ.flat().some((f) => f === 0 || f === nFine - 1)) {
      console.warn('Intersections found at the border of the search region. Increase searchRadius.')
    }

    // at the intersection: position_i + S direction_i = position_j + S direction_j, solved for (Syy, Sxx, Sxy)
    const position = (spoke: number, fine: number, axis: number): number => spokes[spoke].offset[axis] + fineK[fine] * spokes[spoke].direction[axis]
    const lhs = pairs.map(([i, j]) => spokes[i].direction.map((d, axis) => d - spokes[j].direction[axis]))
    const rhs = [0, 1].flatMap((axis) => pairs.map(([i, j], pair) => position(j, fineIJ[pair][1], axis) - position(i, fineIJ[pair][0], axis)))
    return tidyAsync(async (own) => {
      const matrix = own(() => tensor([...lhs.map(([y, x]) => [y, 0, x]), ...lhs.map(([y, x]) => [0, x, y])]))
      const singularValues = await own(() => svdvals(matrix)).data()
      if (singularValues.filter((s) => s > 1e-3 * singularValues[0]).length < 3) {
        throw new Error('RING requires intersecting spokes with at least three different directions.')
      }
      return new Ring(own(() => lstsq(matrix, tensor(rhs).unsqueeze(-1)).indexSelect(0, [0, 2, 2, 1]).reshape([2, 2])))
    })
  }

  /**
   * Correct the trajectory for the gradient delays.
   *
   * Each readout is shifted by `S n`, with the unit vector `n` from its first to its last sample in the kx-ky
   * plane.
   *
   * @param kdataOrTraj - K-space data, or a trajectory, of a 2D radial acquisition with the nominal trajectory.
   * @returns A copy with the corrected trajectory. For k-space data the header is cloned and the data tensor is
   *   shared with the input.
   */
  correct<T extends KData | KTrajectory>(kdataOrTraj: T): T {
    if (kdataOrTraj instanceof KData) return new KData(kdataOrTraj.header.clone(), kdataOrTraj.data, this.correct(kdataOrTraj.traj)) as T
    const traj: KTrajectory = kdataOrTraj
    return tidy(() => {
      const ends = broadcastTensors(traj.ky, traj.kx).map((k) => k.narrow(-1, k.shape.at(-1)! - 1, 1).sub(k.narrow(-1, 0, 1)))
      const direction = stack(ends)
      const [shiftY, shiftX] = einsum('shift yx, yx ... -> shift ...', this.delay, direction.div(direction.norm(0, true).clamp(1e-12))).unbind(0)
      return new KTrajectory(traj.kz, traj.ky.add(shiftY), traj.kx.add(shiftX), {
        gridDetectionTolerance: traj.gridDetectionTolerance,
        repeatDetectionTolerance: traj.repeatDetectionTolerance,
      }) as T
    })
  }
}
