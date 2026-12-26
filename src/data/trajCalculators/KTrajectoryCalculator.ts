import { Tensor, arange, broadcastShapes, tensor, where, zeros } from '../../tensor/index.ts'
import { KTrajectory } from '../KTrajectory.ts'
import type { SpatialDimension } from '../SpatialDimension.ts'

/** Information about the acquisitions a trajectory is calculated for. Index tensors have at least five dimensions. */
export interface TrajectoryArguments {
  /** Number of samples in a readout. */
  nK0: number
  /** Position of the k-space center in a readout, a number or a tensor `(*other, coils=1, k2, k1, 1)`. */
  k0Center: number | Tensor
  /** Indices of the first phase encoding, shape `(*other, coils=1, k2, k1, 1)`. */
  k1Idx: Tensor
  /** Index of the k-space center in the first phase encoding. */
  k1Center: number | Tensor
  /** Indices of the second phase encoding, shape `(*other, coils=1, k2, k1, 1)`. */
  k2Idx: Tensor
  /** Index of the k-space center in the second phase encoding. */
  k2Center: number | Tensor
  /** Encoding matrix, used by calculators whose trajectory depends on the matrix size. */
  encodingMatrix: SpatialDimension<number>
  /** True for readouts that are acquired in reversed direction, shape `(*other, coils=1, k2, k1)`. */
  reversedReadoutMask?: Tensor
}

/**
 * Base class of k-space trajectory calculators.
 *
 * A calculator computes the k-space positions of the samples from the information in the acquisition headers,
 * as indices of the phase encoding steps. Pass one to `KData.fromFile` to obtain the trajectory of the data.
 * `calculate` is asynchronous, because dimensions along which the trajectory repeats are detected by value.
 */
export abstract class KTrajectoryCalculator {
  /**
   * Calculate the trajectory for the given acquisition information.
   *
   * @param args - See {@link TrajectoryArguments}. A calculator may use only some of the fields.
   * @returns The trajectory, broadcastable to `(*other, coils=1, k2, k1, k0)`, in units of the encoded grid.
   */
  abstract calculate(args: TrajectoryArguments): Promise<KTrajectory>

  /**
   * The trajectory along one readout (k0 dimension): the sample index relative to the k-space center.
   *
   * @param nK0 - Number of samples in a readout.
   * @param k0Center - Position of the k-space center in a readout.
   * @param reversedReadoutMask - True for readouts acquired in reversed direction, which get the positions
   *   `-k0 - 1`. Shape `(*other, coils=1, k2, k1)`.
   * @returns Positions of shape `(*other, coils=1, k2, k1, k0)`, or `(k0)` for a number as center and no mask.
   * @throws If a tensor `k0Center` has less than 5 dimensions.
   */
  protected readout(nK0: number, k0Center: number | Tensor, reversedReadoutMask?: Tensor): Tensor {
    let center = k0Center
    if (!(center instanceof Tensor)) center = tensor([center]).reshape([1, 1, 1, 1, 1])
    else if (center.rank < 5) throw new Error(`Expected k0Center to have at least 5 dimensions, got ${center.rank}.`)
    const k0 = arange(nK0).sub(center)
    if (!reversedReadoutMask) return k0
    return where(reversedReadoutMask.unsqueeze(-1), k0.neg().sub(1), k0)
  }

  /** The name of the class. */
  toString(): string {
    return `${this.constructor.name}()`
  }
}

/** Trajectory calculator for tests that returns a fixed pattern unrelated to the acquisition. */
export class DummyTrajectory extends KTrajectoryCalculator {
  /**
   * Trajectory with kz counting along k0, ky zero and kx counting over all readouts.
   *
   * @param args - Number of samples and the indices k1 and k2, of which only the shapes are used.
   * @returns The trajectory.
   */
  calculate(args: Pick<TrajectoryArguments, 'nK0' | 'k1Idx' | 'k2Idx'>): Promise<KTrajectory> {
    const shape = broadcastShapes(args.k1Idx.shape, args.k2Idx.shape)
    const kx = arange(shape.reduce((a, b) => a * b, 1)).reshape(shape)
    return KTrajectory.create(arange(args.nK0).reshape([1, 1, 1, args.nK0]), zeros(shape), kx)
  }
}
