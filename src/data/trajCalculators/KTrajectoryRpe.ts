import { Tensor, tensor, where } from '../../tensor/index.ts'
import { unsqueezeTensorsLeft } from '../../utils/reshape.ts'
import { KTrajectory } from '../KTrajectory.ts'
import { KTrajectoryCalculator } from './KTrajectoryCalculator.ts'
import type { TrajectoryArguments } from './KTrajectoryCalculator.ts'

/**
 * Radial phase encoding trajectory.
 *
 * Frequency encoding along kx is carried out in a standard Cartesian way. The phase encoding points along ky and
 * kz are positioned along radial lines [1, 2]. Consecutive radial lines are shifted along the radial direction by
 * `shiftBetweenRpeLines`, used cyclically, to sample the center of k-space more evenly.
 *
 * References:
 * - [1] Boubertakh R, Schaeffter T (2009) Whole-heart imaging using undersampled radial phase encoding (RPE) and
 *   iterative sensitivity encoding (SENSE) reconstruction. MRM 62(5) https://doi.org/10.1002/mrm.22102
 * - [2] Kolbitsch C, Schaeffter T (2014) A 3D MR-acquisition scheme for nonrigid bulk motion correction in
 *   simultaneous PET-MR. Medical Physics 41(8) https://doi.org/10.1118/1.4890095
 */
export class KTrajectoryRpe extends KTrajectoryCalculator {
  /** Angle in radians between two radial phase encoding lines. */
  angle: number
  /** Shifts of the radial lines along the radial direction, in units of the distance between two points. */
  shiftBetweenRpeLines: number[]

  /**
   * @param angle - Angle in radians between two radial phase encoding lines.
   * @param shiftBetweenRpeLines - Shifts between radial phase encoding lines along the radial direction. The
   *   line with index `k2` is shifted by the entry `k2` modulo the number of shifts. Default
   *   `[0, 0.5, 0.25, 0.75]`.
   */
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

  /**
   * Calculate the radial phase encoding trajectory.
   *
   * @param args - Readout parameters, the indices `k1Idx` of the points on a radial line with their center
   *   `k1Center`, and the indices `k2Idx` of the radial lines.
   * @returns Trajectory with the line `k2` at the angle `k2 * angle` to the ky axis.
   */
  calculate(args: Pick<TrajectoryArguments, 'nK0' | 'k0Center' | 'k1Idx' | 'k1Center' | 'k2Idx' | 'reversedReadoutMask'>): Promise<KTrajectory> {
    const angles = args.k2Idx.mul(this.angle)
    const radial = this.applyShiftsBetweenRpeLines(args.k1Idx.sub(args.k1Center).cast('float32'), args.k2Idx)
    const kx = this.readout(args.nK0, args.k0Center, args.reversedReadoutMask)
    const [z, y, x] = unsqueezeTensorsLeft([radial.mul(angles.sin()), radial.mul(angles.cos()), kx], 5)
    return KTrajectory.create(z, y, x)
  }
}
