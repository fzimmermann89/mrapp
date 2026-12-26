/** Cardiac MR Fingerprinting signal model (EPG). */
import { broadcastShapes, stack } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { degToRad } from '../../utils/unitConversion.ts'
import { SignalModel } from '../SignalModel.ts'
import { DelayBlock, EPGSequence, FispBlock, InversionBlock, Parameters, T2PrepBlock } from './EPG.ts'

const MAX_FLIP_ANGLES_DEG = [12.5, 18.75, 25, 25, 25, 12.5, 18.75, 25, 25.0, 25, 12.5, 18.75, 25, 25, 25]
const INVERSION_TIME = 0.02
const N_ACQUISITIONS_PER_BLOCK = 47

/**
 * Cardiac MR Fingerprinting signal model.
 *
 * Simulates the sequence of Hamilton et al. (MRM 77, 2017 and JMRI 52, 2020) with the extended phase graph
 * formalism. It is a three-fold repetition of
 *
 *     Block 0          Block 1          Block 2          Block 3          Block 4
 *     R-peak           R-peak           R-peak           R-peak           R-peak
 *     |----------------|----------------|----------------|----------------|----------------
 *      [INV 30ms][ACQ]           [ACQ]   [T2-prep][ACQ]   [T2-prep][ACQ]  [T2-prep][ACQ]
 *
 * The model is on purpose not flexible in all design choices. Write a `SignalModel` based on this implementation
 * to simulate a different sequence.
 */
export class CardiacFingerprinting extends SignalModel<[m0: Tensor, t1: Tensor, t2: Tensor]> {
  readonly sequence: EPGSequence
  readonly nStates: number

  /**
   * `acquisitionTimes` are the times of the acquisitions in s, either 15 values (the first acquisition of each
   * block) or 705 values for all acquisitions. Only the time of the first acquisition of each block is used to
   * calculate the delays. `echoTime`, `repetitionTime` and the three `t2PrepEchoTimes` are in s. Truncating the
   * number `nStates` of EPG states speeds up the simulation at the cost of accuracy.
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
   * Simulate the signal for the equilibrium signal `m0` (complex) and the relaxation times `t1` and `t2` in s,
   * all of shape `(...)`, e.g. `(*other, coils, z, y, x)`. Returns shape `(acquisitions, ...)`.
   */
  forward(m0: Tensor, t1: Tensor, t2: Tensor): Tensor {
    const [, signals] = this.sequence.call(new Parameters(m0, t1, t2), this.nStates)
    return stack(signals, 0).expand([signals.length, ...broadcastShapes(m0.shape, t1.shape, t2.shape)])
  }
}
