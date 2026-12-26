import { tensor } from '../../tensor/index.ts'
import { KTrajectory } from '../KTrajectory.ts'
import type { SpatialDimension } from '../SpatialDimension.ts'
import type { IsmrmrdAcquisitions } from '../ismrmrd/readIsmrmrd.ts'

/** The parts of ISMRMRD acquisitions that hold the trajectory. */
export type AcquisitionTrajectories = Pick<IsmrmrdAcquisitions, 'length' | 'traj' | 'discard_pre' | 'discard_post' | 'number_of_samples' | 'trajectory_dimensions'>

/** Use the trajectory stored in the acquisitions of an ISMRMRD raw data file. */
export class KTrajectoryIsmrmrd {
  /** Rescale the trajectory to the range of the encoding matrix. */
  normalize: boolean

  constructor(normalize = false) {
    this.normalize = normalize
  }

  /** The trajectory of the acquisitions with shape `(acquisitions, 1, 1, 1, k0)`. Missing dimensions of 2D trajectories are zero. */
  calculate(acquisitions: AcquisitionTrajectories, encodingMatrix: SpatialDimension<number>): Promise<KTrajectory> {
    const nK0 = acquisitions.number_of_samples[0] - acquisitions.discard_pre[0] - acquisitions.discard_post[0]
    const dimensions = acquisitions.trajectory_dimensions[0]
    if (!acquisitions.length || !dimensions || !nK0) throw new Error('No trajectory information available in the ISMRMD file.')
    const traj = new Float32Array(acquisitions.length * nK0 * 3)
    for (let a = 0; a < acquisitions.length; a++) {
      const samples = acquisitions.number_of_samples[a] - acquisitions.discard_pre[a] - acquisitions.discard_post[a]
      if (acquisitions.trajectory_dimensions[a] !== dimensions || samples !== nK0) throw new Error('The trajectories of the acquisitions differ in shape.')
      const start = acquisitions.discard_pre[a] * dimensions
      for (let i = 0; i < nK0; i++) {
        for (let d = 0; d < Math.min(dimensions, 3); d++) traj[(a * nK0 + i) * 3 + d] = acquisitions.traj[a][start + i * dimensions + d]
      }
    }
    const scalingMatrix = this.normalize ? encodingMatrix : undefined
    return KTrajectory.fromTensor(tensor(traj, { shape: [acquisitions.length, 1, 1, 1, nK0, 3] }), { stackDim: -1, axesOrder: 'xyz', scalingMatrix })
  }
}
