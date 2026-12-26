/** Cardiac MR Fingerprinting signal model (EPG). */
import { broadcastShapes, stack } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { degToRad } from '../../utils/unitConversion.ts'
import { SignalModel } from '../SignalModel.ts'
import { DelayBlock, EPGSequence, FispBlock, InversionBlock, Parameters, T2PrepBlock } from './EPG.ts'

/** Largest flip angle of each of the 15 blocks in degrees. */
const MAX_FLIP_ANGLES_DEG = [12.5, 18.75, 25, 25, 25, 12.5, 18.75, 25, 25.0, 25, 12.5, 18.75, 25, 25, 25]
/** Inversion time of the inversion blocks in s. */
const INVERSION_TIME = 0.02
/** Number of acquisitions in each block. */
const N_ACQUISITIONS_PER_BLOCK = 47

/**
 * Cardiac MR Fingerprinting signal model.
 *
 * Simulates the cardiac MR fingerprinting sequence of [HAMI2017] and [HAMI2020] with the extended phase graph (EPG)
 * formalism. It is a three-fold repetition of
 *
 *      Block 0          Block 1          Block 2          Block 3          Block 4
 *      R-peak           R-peak           R-peak           R-peak           R-peak
 *      |----------------|----------------|----------------|----------------|----------------
 *       [INV 30ms][ACQ]           [ACQ]   [T2-prep][ACQ]   [T2-prep][ACQ]  [T2-prep][ACQ]
 *
 * The model is on purpose not flexible in all design choices. Write a `SignalModel` based on this implementation to
 * simulate a different sequence.
 *
 * References:
 * - [HAMI2017] Hamilton, J. I. et al. (2017) MR fingerprinting for rapid quantification of myocardial T1, T2, and
 *   proton spin density. Magn. Reson. Med. 77 http://doi.wiley.com/10.1002/mrm.26216
 * - [HAMI2020] Hamilton, J.I. et al. (2020) Simultaneous Mapping of T1 and T2 Using Cardiac Magnetic Resonance
 *   Fingerprinting in a Cohort of Healthy Subjects at 1.5T. J Magn Reson Imaging, 52: 1044-1052.
 *   https://doi.org/10.1002/jmri.27155
 */
export class CardiacFingerprinting extends SignalModel<[m0: Tensor, t1: Tensor, t2: Tensor]> {
  /** The simulated sequence: 15 blocks with their preparations and the delays between them. */
  readonly sequence: EPGSequence
  /** Number of EPG states that are simulated. */
  readonly nStates: number

  /**
   * @param options.acquisitionTimes - Times of the acquisitions in s: either 15 values (the first acquisition of each
   *   block) or 705 values for all acquisitions. In both cases only the time of the first acquisition of each block is
   *   used to calculate the delays. By default 0, 1, ..., 14, i.e. one block per second.
   * @param options.echoTime - Echo time in s, 0.0015 by default.
   * @param options.repetitionTime - Repetition time in s, 0.005 by default.
   * @param options.t2PrepEchoTimes - Echo times of the three T2 preparation blocks in s, `[0.03, 0.05, 0.08]` by
   *   default.
   * @param options.nStates - Number of EPG states to simulate, 20 by default. Truncating the number of states speeds up
   *   the simulation at the cost of accuracy.
   * @throws If the number of acquisition times is neither 15 nor 705, or if a block would start before the previous one
   *   has finished.
   */
  constructor(
    options: {
      acquisitionTimes?: ArrayLike<number>
      echoTime?: number
      repetitionTime?: number
      t2PrepEchoTimes?: readonly [number, number, number]
      nStates?: number
    } = {},
  ) {
    super()
    const { echoTime = 0.0015, repetitionTime = 0.005, t2PrepEchoTimes = [0.03, 0.05, 0.08], nStates = 20 } = options
    const acquisitionTimes = Array.from(options.acquisitionTimes ?? MAX_FLIP_ANGLES_DEG.keys())
    if (acquisitionTimes.length !== 15 && acquisitionTimes.length !== 705) {
      throw new Error(`Invalid number of acquisition times: ${acquisitionTimes.length}. Must be 15 or 705.`)
    }
    const blockTime = acquisitionTimes.filter((_, i) => acquisitionTimes.length === 15 || i % N_ACQUISITIONS_PER_BLOCK === 0)
    const preparationTimes = [INVERSION_TIME, 0, ...t2PrepEchoTimes]
    const sequence = new EPGSequence()
    for (let i = 0; i < 15; i++) {
      const block = new EPGSequence()
      if (i % 5 === 0) block.append(new InversionBlock(INVERSION_TIME))
      if (i % 5 >= 2) block.append(new T2PrepBlock(t2PrepEchoTimes[(i % 5) - 2]))
      const max = MAX_FLIP_ANGLES_DEG[i]
      const flipAnglesDeg = Array.from({ length: N_ACQUISITIONS_PER_BLOCK }, (_, k) => Math.min(max, 4 + (k * (max - 4)) / 15))
      block.append(new FispBlock(degToRad(flipAnglesDeg), 0, echoTime, repetitionTime))
      if (i > 0) {
        const duration = preparationTimes[i % 5] + N_ACQUISITIONS_PER_BLOCK * repetitionTime
        const delay = blockTime[i] - blockTime[i - 1] - duration
        if (delay < 0) throw new Error(`Block ${i} would start before the previous block finished. `)
        sequence.append(new DelayBlock(delay))
      }
      sequence.append(block)
    }
    this.sequence = sequence
    this.nStates = nStates
  }

  /**
   * Simulate the cardiac MR fingerprinting signal.
   *
   * @param m0 - Equilibrium signal / proton density (complex), with shape `(...)`, for example
   *   `(*other, coils, z, y, x)` or `(samples)`.
   * @param t1 - Longitudinal relaxation time T1 in s, with shape `(...)`.
   * @param t2 - Transversal relaxation time T2 in s, with shape `(...)`.
   * @returns The simulated signal with shape `(acquisitions, ...)`, for example
   *   `(acquisitions, *other, coils, z, y, x)` or `(acquisitions, samples)`, with 705 acquisitions.
   */
  forward(m0: Tensor, t1: Tensor, t2: Tensor): Tensor {
    const [, signals] = this.sequence.call(new Parameters(m0, t1, t2), this.nStates)
    return stack(signals, 0).expand([signals.length, ...broadcastShapes(m0.shape, t1.shape, t2.shape)])
  }
}
