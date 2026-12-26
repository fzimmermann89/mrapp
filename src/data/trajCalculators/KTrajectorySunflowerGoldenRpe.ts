import { Tensor, tensor, tidy, where } from '../../tensor/index.ts'
import { unsqueezeTensorsLeft } from '../../utils/reshape.ts'
import { KTrajectory } from '../KTrajectory.ts'
import { KTrajectoryCalculator } from './KTrajectoryCalculator.ts'
import type { TrajectoryArguments } from './KTrajectoryCalculator.ts'

/** The golden ratio. */
const GOLDEN_RATIO = 0.5 * (5 ** 0.5 + 1)

/**
 * Radial phase encoding trajectory with a sunflower pattern.
 *
 * The radial lines are a golden angle apart and shifted along the radial direction by a golden ratio sequence in
 * the order of their angles.
 */
export class KTrajectorySunflowerGoldenRpe extends KTrajectoryCalculator {
  /** Angle in radians between two radial phase encoding lines: the golden angle. */
  angle = Math.PI * 0.618034

  /** Shift each radial line by the golden ratio sequence value of the rank of its angle among the different angles. */
  private async applySunflowerShiftBetweenRpeLines(radial: Tensor, angles: Tensor): Promise<Tensor> {
    const values = await angles.data()
    const rank = new Map([...new Set(values)].sort((a, b) => a - b).map((angle, k) => [angle, k]))
    return tidy(() => radial.add(tensor(Float32Array.from(values, (angle) => ((rank.get(angle)! * GOLDEN_RATIO) % 1) - 0.5)).reshape(angles.shape)))
  }

  /**
   * Calculate the radial phase encoding trajectory. Reads values back.
   *
   * @param args - Readout parameters, the indices `k1Idx` of the points on a radial line with their center
   *   `k1Center`, and the indices `k2Idx` of the radial lines.
   * @returns Trajectory with the line `k2` at the angle `k2 * angle` modulo pi to the ky axis. Points with a
   *   `k1Idx` of zero are placed in the k-space center.
   */
  async calculate(args: Pick<TrajectoryArguments, 'nK0' | 'k0Center' | 'k1Idx' | 'k1Center' | 'k2Idx' | 'reversedReadoutMask'>): Promise<KTrajectory> {
    const angles = args.k2Idx.mul(this.angle).remainder(Math.PI)
    let radial = args.k1Idx.sub(args.k1Center).cast('float32')
    radial = await this.applySunflowerShiftBetweenRpeLines(radial, angles)
    radial = where(args.k1Idx.eq(0), 0, radial)
    const kx = this.readout(args.nK0, args.k0Center, args.reversedReadoutMask)
    const [z, y, x] = unsqueezeTensorsLeft([radial.mul(angles.sin()), radial.mul(angles.cos()), kx], 5)
    return KTrajectory.create(z, y, x)
  }
}
