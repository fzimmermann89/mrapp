import { tensor, zeros } from '../../tensor/index.ts'
import { unsqueezeTensorsLeft } from '../../utils/reshape.ts'
import { GYROMAGNETIC_RATIO_PROTON } from '../../utils/unitConversion.ts'
import { KTrajectory } from '../KTrajectory.ts'
import type { SpatialDimension } from '../SpatialDimension.ts'
import { KTrajectoryCalculator } from './KTrajectoryCalculator.ts'
import type { TrajectoryArguments } from './KTrajectoryCalculator.ts'

export interface KTrajectorySpiral2DOptions {
  /** Field of view [m], which has to be square. Default 0.5. */
  fov?: SpatialDimension<number> | number
  /** Angle in radians between interleaves. Default is the golden angle 2.39996. */
  angle?: number
  /** Acceleration of a single interleave: an acceleration of 4 needs 4 interleaves to sample k-space fully. Default 20. */
  accelerationPerInterleave?: number
  /** Density factor alpha: 1 is a uniform density, larger values sample the center more densely. Default 1. */
  densityFactor?: number
  /** Gyromagnetic ratio [Hz/T]. */
  gamma?: number
  /** Maximum gradient amplitude [T/m]. Default 0.1. */
  maxGradient?: number
  /** Maximum slew rate [T/m/s]. Default 100. */
  maxSlewrate?: number
}

/** Variable density spiral trajectory (Kim et al., MRM 50, 2003) with slew rate and gradient amplitude limits. */
export class KTrajectorySpiral2D extends KTrajectoryCalculator {
  densityFactor: number
  maxGradientGamma: number
  maxSlewrateGamma: number
  accelerationPerInterleave: number
  angle: number
  fov: number

  constructor(options: KTrajectorySpiral2DOptions = {}) {
    super()
    const { fov = 0.5, gamma = GYROMAGNETIC_RATIO_PROTON } = options
    this.densityFactor = options.densityFactor ?? 1
    this.maxGradientGamma = (options.maxGradient ?? 0.1) * gamma
    this.maxSlewrateGamma = (options.maxSlewrate ?? 100) * gamma
    this.accelerationPerInterleave = options.accelerationPerInterleave ?? 20
    this.angle = options.angle ?? 2.39996
    if (typeof fov !== 'number' && fov.x !== fov.y) throw new Error('Only square FOV is supported.')
    this.fov = typeof fov === 'number' ? fov : fov.x
    if (this.fov <= 0) throw new Error('FOV must be positive.')
    if (this.accelerationPerInterleave <= 0) throw new Error('Acceleration per interleave must be positive.')
    if (this.maxGradientGamma <= 0) throw new Error('Max gradient must be positive.')
    if (this.maxSlewrateGamma <= 0) throw new Error('Max slew rate must be positive.')
    if (this.densityFactor <= 0) throw new Error('Density factor alpha must be positive.')
  }

  calculate(args: Pick<TrajectoryArguments, 'nK0' | 'k1Idx' | 'encodingMatrix'>): Promise<KTrajectory> {
    const { nK0, k1Idx, encodingMatrix } = args
    if (encodingMatrix.x !== encodingMatrix.y) throw new Error('Only square encoding matrices are supported.')
    if (encodingMatrix.z !== 1) throw new Error('Only 2D trajectories are supported.')
    const alpha = this.densityFactor
    const lam = 0.5 * (encodingMatrix.x / this.fov)
    const nTurns = 1 / (1 - (1 - (2 * this.accelerationPerInterleave) / encodingMatrix.x) ** (1 / alpha))
    const maxAngle = 2 * Math.PI * nTurns
    const endTimeAmplitude = (lam * maxAngle) / (this.maxGradientGamma * (alpha + 1))
    const endTimeSlew = ((lam / this.maxSlewrateGamma) ** 0.5 * maxAngle) / (alpha / 2 + 1)
    const transition = ((endTimeSlew ** ((alpha + 1) / (alpha / 2 + 1)) * (alpha / 2 + 1)) / endTimeAmplitude / (alpha + 1)) ** (1 + 2 / alpha)
    const hasAmplitudePhase = transition < endTimeSlew
    // the time of both phases starts at zero, so the amplitude phase is delayed to continue where the slew phase ends
    const delay = transition - endTimeAmplitude * (transition / endTimeSlew) ** ((alpha + 1) / (alpha / 2 + 1))
    const endTime = hasAmplitudePhase ? endTimeAmplitude + delay : endTimeSlew
    /** Normalized time: slew rate limited at the beginning, then gradient amplitude limited. */
    const tau = (t: number): number => {
      if (!hasAmplitudePhase || t <= transition) return (t / endTimeSlew) ** (1 / (alpha / 2 + 1))
      return (Math.max(t - delay, 0) / endTimeAmplitude) ** (1 / (alpha + 1))
    }
    const tauT = Array.from({ length: nK0 }, (_, i) => tau(nK0 === 1 ? 0 : (i * endTime) / (nK0 - 1)))
    // in the grid units of KTrajectory, not in 1/m
    const radius = tensor(Float32Array.from(tauT, (v) => lam * this.fov * v ** alpha))
    const phase = tensor(Float32Array.from(tauT, (v) => maxAngle * v)).add(k1Idx.mul(this.angle))
    const [kz, ky, kx] = unsqueezeTensorsLeft([zeros([1]), radius.mul(phase.sin()), radius.mul(phase.cos())], 5)
    return KTrajectory.create(kz, ky, kx)
  }
}
