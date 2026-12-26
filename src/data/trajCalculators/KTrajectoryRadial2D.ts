import { zeros } from '../../tensor/index.ts'
import { unsqueezeTensorsLeft } from '../../utils/reshape.ts'
import { KTrajectory } from '../KTrajectory.ts'
import { KTrajectoryCalculator } from './KTrajectoryCalculator.ts'
import type { TrajectoryArguments } from './KTrajectoryCalculator.ts'

/**
 * Radial 2D trajectory with a fixed angle between consecutive spokes, by default the golden angle.
 *
 * The spoke with index `k1` has the angle `k1 * angle` to the kx axis; the readout runs through the k-space
 * center.
 */
export class KTrajectoryRadial2D extends KTrajectoryCalculator {
  /** Angle in radians between two radial lines. */
  angle: number

  /**
   * @param angle - Angle in radians between two radial lines. Default: the golden angle `pi * 0.618034`.
   */
  constructor(angle = Math.PI * 0.618034) {
    super()
    this.angle = angle
  }

  /**
   * Calculate the radial trajectory.
   *
   * @param args - Number of samples, readout center, the spoke indices `k1Idx` and the reversed readouts.
   * @returns Radial 2D trajectory with `kz` zero.
   */
  calculate(args: Pick<TrajectoryArguments, 'nK0' | 'k0Center' | 'k1Idx' | 'reversedReadoutMask'>): Promise<KTrajectory> {
    const radial = this.readout(args.nK0, args.k0Center, args.reversedReadoutMask)
    const angle = args.k1Idx.mul(this.angle)
    const [kz, ky, kx] = unsqueezeTensorsLeft([zeros([1]), radial.mul(angle.sin()), radial.mul(angle.cos())], 5)
    return KTrajectory.create(kz, ky, kx)
  }
}
