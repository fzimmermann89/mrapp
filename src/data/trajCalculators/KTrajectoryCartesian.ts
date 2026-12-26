import { Generator, arange, tensor } from '../../tensor/index.ts'
import { unsqueezeTensorsLeft } from '../../utils/reshape.ts'
import { KTrajectory } from '../KTrajectory.ts'
import { SpatialDimension } from '../SpatialDimension.ts'
import { KTrajectoryCalculator } from './KTrajectoryCalculator.ts'
import type { TrajectoryArguments } from './KTrajectoryCalculator.ts'

/**
 * Indices in `[low, high)` drawn without replacement with a Gaussian weighting of full width at half maximum
 * `fwhm` around zero. The indices `alwaysSample` are always part of the `nSamples` sorted indices.
 */
function gaussianVariableDensitySamples(rng: Generator, nSamples: number, low: number, high: number, fwhm: number, alwaysSample: number[]): number[] {
  if (nSamples > high - low) throw new Error('nSamples must be <= (high - low)')
  const nRandom = nSamples - alwaysSample.length
  if (nRandom < 0) throw new Error('more always sampled points requested than total number of samples')
  const pdf = Array.from({ length: high - low }, (_, i) => Math.exp(-Math.LN2 * ((2 * (low + i)) / fwhm) ** 2))
  for (const index of alwaysSample) pdf[index - low] = 0
  const samples = [...alwaysSample]
  for (let n = 0; n < nRandom; n++) {
    let remaining = rng.next() * pdf.reduce((a, b) => a + b, 0)
    let pick = pdf.findIndex((p) => p > 0 && (remaining -= p) < 0)
    if (pick < 0) pick = pdf.findLastIndex((p) => p > 0)
    pdf[pick] = 0
    samples.push(pick + low)
  }
  return samples.sort((a, b) => a - b)
}

/** Cartesian trajectory. */
export class KTrajectoryCartesian extends KTrajectoryCalculator {
  /** Trajectory with kx along the readout, ky from the k1 indices and kz from the k2 indices. */
  calculate(args: Omit<TrajectoryArguments, 'encodingMatrix'>): Promise<KTrajectory> {
    const kx = this.readout(args.nK0, args.k0Center, args.reversedReadoutMask)
    const ky = args.k1Idx.sub(args.k1Center).cast('float32')
    const kz = args.k2Idx.sub(args.k2Center).cast('float32')
    const [z, y, x] = unsqueezeTensorsLeft([kz, ky, kx], 5)
    return KTrajectory.create(z, y, x)
  }

  /** Fully sampled Cartesian trajectory for the given encoding matrix. */
  static fullysampled(encodingMatrix: SpatialDimension<number>): Promise<KTrajectory> {
    return new KTrajectoryCartesian().calculate({
      nK0: encodingMatrix.x,
      k0Center: Math.floor(encodingMatrix.x / 2),
      k1Idx: arange(encodingMatrix.y, undefined, 1, 'int32').reshape([-1, 1]),
      k1Center: Math.floor(encodingMatrix.y / 2),
      k2Idx: arange(encodingMatrix.z, undefined, 1, 'int32').reshape([-1, 1, 1]),
      k2Center: Math.floor(encodingMatrix.z / 2),
    })
  }

  /**
   * 2D Cartesian trajectory with Gaussian weighted variable density undersampling along k1.
   *
   * `nCenter` lines in the center are always sampled. `fwhmRatio` is the full width at half maximum of the
   * Gaussian relative to the matrix size. `nOther` is the shape of the other dimensions, each with its own
   * random pattern.
   */
  static gaussianVariableDensity(
    encodingMatrix: SpatialDimension<number> | number,
    options: { acceleration?: number; nCenter?: number; fwhmRatio?: number; nOther?: readonly number[]; seed?: number } = {},
  ): Promise<KTrajectory> {
    const { acceleration = 2, nCenter = 10, fwhmRatio = 1, nOther, seed } = options
    let matrix = encodingMatrix
    if (typeof matrix === 'number') matrix = new SpatialDimension(1, matrix, matrix)
    else if (matrix.z > 1) throw new Error('Only 2D trajectories can be created this way.')
    return KTrajectoryCartesian.gaussianVariableDensityNd(matrix, new SpatialDimension(1, acceleration, 1), {
      nCenter: new SpatialDimension(1, nCenter, 1),
      fwhmRatio: new SpatialDimension(1, fwhmRatio, 1),
      nOther,
      seed,
    })
  }

  /** Cartesian trajectory with Gaussian weighted variable density undersampling along each direction with acceleration above one. */
  static gaussianVariableDensityNd(
    encodingMatrix: SpatialDimension<number>,
    acceleration: SpatialDimension<number>,
    options: { nCenter?: SpatialDimension<number> | number; fwhmRatio?: SpatialDimension<number> | number; nOther?: readonly number[]; seed?: number } = {},
  ): Promise<KTrajectory> {
    const { nOther = [1], seed } = options
    const spatial = (value: SpatialDimension<number> | number): SpatialDimension<number> =>
      value instanceof SpatialDimension ? value : new SpatialDimension(value, value, value)
    const nCenter = spatial(options.nCenter ?? 10)
    const fwhmRatio = spatial(options.fwhmRatio ?? 1)
    const names = ['z', 'y', 'x'] as const
    for (const name of names) {
      const [n, acc, center] = [encodingMatrix[name], acceleration[name], nCenter[name]]
      if (acc <= 0) throw new Error(`acceleration.${name} must be > 0, got ${acc}.`)
      if (center < 0 || center > n) throw new Error(`nCenter.${name} must be in [0, ${n}], got ${center}.`)
      const nKeep = Math.min(Math.trunc(n / acc), n)
      if (acc > 1 && center > nKeep) throw new Error(`Number of center lines in ${name} (${center}) exceeds number of lines to keep (${nKeep}).`)
    }
    const rng = new Generator(seed ?? Math.floor(Math.random() * 2 ** 32))
    const batch = nOther.reduce((a, b) => a * b, 1)
    const [kz, ky, kx] = names.map((name, k) => {
      const [n, acc, center] = [encodingMatrix[name], acceleration[name], nCenter[name]]
      const low = -Math.floor(n / 2)
      const shape = [1, 1, 1, 1]
      if (acc <= 1) {
        shape[k + 1] = n
        return arange(low, low + n).reshape(shape)
      }
      const nKeep = Math.min(Math.trunc(n / acc), n)
      const always = Array.from({ length: center }, (_, i) => i - Math.floor(center / 2))
      const samples = Array.from({ length: batch }, () => gaussianVariableDensitySamples(rng, nKeep, low, low + n, fwhmRatio[name] * n, always))
      shape[k + 1] = nKeep
      return tensor(Float32Array.from(samples.flat()), { shape: [...nOther, ...shape] })
    })
    return KTrajectory.create(...(unsqueezeTensorsLeft([kz, ky, kx], 5) as [typeof kz, typeof ky, typeof kx]))
  }

  /**
   * 2D Cartesian trajectory where every `acceleration`-th line along k1 is sampled, and `nCenter` lines in the
   * center in addition.
   */
  static uniformUndersampling(encodingMatrix: SpatialDimension<number> | number, options: { acceleration?: number; nCenter?: number } = {}): Promise<KTrajectory> {
    const { acceleration = 2, nCenter = 10 } = options
    let [nK1, nK0] = [0, 0]
    if (typeof encodingMatrix === 'number') [nK1, nK0] = [encodingMatrix, encodingMatrix]
    else if (encodingMatrix.z > 1) throw new Error('Only 2D trajectories can be created this way.')
    else [nK1, nK0] = [encodingMatrix.y, encodingMatrix.x]
    if (acceleration < 1 || !Number.isInteger(acceleration)) throw new Error(`acceleration must be an integer >= 1, got ${acceleration}.`)
    if (!(nCenter >= 0 && nCenter <= nK1)) throw new Error(`nCenter must be in [0, ${nK1}], got ${nCenter}.`)
    const lines = new Set<number>()
    for (let line = -Math.floor(nK1 / 2); line < nK1 - Math.floor(nK1 / 2); line += acceleration) lines.add(line)
    for (let line = -Math.floor(nCenter / 2); line < nCenter - Math.floor(nCenter / 2); line++) lines.add(line)
    const k1Idx = Int32Array.from([...lines].sort((a, b) => a - b))
    return new KTrajectoryCartesian().calculate({
      nK0,
      k0Center: Math.floor(nK0 / 2),
      k1Idx: tensor(k1Idx, { shape: [1, 1, k1Idx.length, 1] }),
      k1Center: 0,
      k2Idx: tensor(new Int32Array(1), { shape: [] }),
      k2Center: 0,
    })
  }
}
