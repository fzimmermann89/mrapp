import { zeros } from '../../tensor/index.ts'
import { unsqueezeTensorsLeft } from '../../utils/reshape.ts'
import { KTrajectory } from '../KTrajectory.ts'
import { KTrajectoryCalculator } from './KTrajectoryCalculator.ts'
import type { TrajectoryArguments } from './KTrajectoryCalculator.ts'

/** Radial 2D trajectory with a fixed angle between consecutive spokes, by default the golden angle. */
export class KTrajectoryRadial2D extends KTrajectoryCalculator {
  /** Angle in radians between two radial lines. */
  angle: number

  constructor(angle = Math.PI * 0.618034) {
    super()
    this.angle = angle
  }

  calculate(args: Pick<TrajectoryArguments, 'nK0' | 'k0Center' | 'k1Idx' | 'reversedReadoutMask'>): Promise<KTrajectory> {
    const radial = this.readout(args.nK0, args.k0Center, args.reversedReadoutMask)
    const angle = args.k1Idx.mul(this.angle)
    const [kz, ky, kx] = unsqueezeTensorsLeft([zeros([1]), radial.mul(angle.sin()), radial.mul(angle.cos())], 5)
    return KTrajectory.create(kz, ky, kx)
  }
}
