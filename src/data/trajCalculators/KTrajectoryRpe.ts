import { Tensor, tensor, where } from '../../tensor/index.ts'
import { unsqueezeTensorsLeft } from '../../utils/reshape.ts'
import { KTrajectory } from '../KTrajectory.ts'
import { KTrajectoryCalculator } from './KTrajectoryCalculator.ts'
import type { TrajectoryArguments } from './KTrajectoryCalculator.ts'

/**
 * Radial phase encoding trajectory: Cartesian readout along kx, radial lines in the ky-kz plane.
 *
 * Consecutive radial lines are shifted along the radial direction by `shiftBetweenRpeLines`, used cyclically,
 * to sample the center of k-space more evenly.
 */
export class KTrajectoryRpe extends KTrajectoryCalculator {
  /** Angle in radians between two radial phase encoding lines. */
  angle: number
  shiftBetweenRpeLines: number[]

  constructor(angle: number, shiftBetweenRpeLines: readonly number[] = [0, 0.5, 0.25, 0.75]) {
    super()
    this.angle = angle
    this.shiftBetweenRpeLines = [...shiftBetweenRpeLines]
  }

  /** Shift the radial positions of line `idx` by its shift, except in the k-space center. */
  private applyShiftsBetweenRpeLines(radial: Tensor, idx: Tensor): Tensor {
    const n = this.shiftBetweenRpeLines.length
    const shift = tensor(Float32Array.from(this.shiftBetweenRpeLines)).indexSelect(0, idx.remainder(n).cast('int32'))
    return radial.add(where(radial.abs().le(1e-8), 0, shift))
  }

  calculate(args: Pick<TrajectoryArguments, 'nK0' | 'k0Center' | 'k1Idx' | 'k1Center' | 'k2Idx' | 'reversedReadoutMask'>): Promise<KTrajectory> {
    const angles = args.k2Idx.mul(this.angle)
    const radial = this.applyShiftsBetweenRpeLines(args.k1Idx.sub(args.k1Center).cast('float32'), args.k2Idx)
    const kx = this.readout(args.nK0, args.k0Center, args.reversedReadoutMask)
    const [z, y, x] = unsqueezeTensorsLeft([radial.mul(angles.sin()), radial.mul(angles.cos()), kx], 5)
    return KTrajectory.create(z, y, x)
  }
}
