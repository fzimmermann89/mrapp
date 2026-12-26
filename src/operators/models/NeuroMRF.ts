/** NeuroMRF (EPG) signal model. */
import { stack } from '../../tensor/index.ts'
import type { Tensor, TensorLike } from '../../tensor/index.ts'
import { degToRad } from '../../utils/unitConversion.ts'
import { SignalModel } from '../SignalModel.ts'
import { EPGSequence, FispBlock, InversionBlock, Parameters } from './EPG.ts'

/** Flip angles of the DeliCS dataset in rad. */
function delicsFlipAngles(): number[] {
  const triangularSegment = (nRise: number, nFlat: number, nFall: number, peak: number): number[] => [
    ...Array.from({ length: nRise }, (_, i) => (peak * (i + 1)) / nRise),
    ...new Array<number>(nFlat).fill(peak),
    ...Array.from({ length: nFall }, (_, i) => peak - (peak * (i + 1)) / nFall),
  ]
  const seg1 = triangularSegment(84, 40, 84, 25.0)
  const seg2 = triangularSegment(84, 0, 84, 75.0)
  const seg3 = new Array<number>(500 - (seg1.length + seg2.length)).fill(8.3333)
  return degToRad([...seg1, ...seg2, ...seg3])
}

export const DELICS_FLIP_ANGLES: readonly number[] = delicsFlipAngles()

/**
 * A fingerprinting signal model with inversion preparation.
 *
 * An extended phase graph simulation of a single inversion prepared FISP block with varying flip angles.
 * Matches the signal model of DeliCS (Schauman et al., MAGMA 38, 2025; raw data at
 * https://zenodo.org/records/7697373).
 *
 * The model is on purpose not flexible in all design choices. Write a `SignalModel` based on this implementation
 * to simulate a different sequence.
 */
export class NeuroMRF extends SignalModel<[m0: Tensor, t1: Tensor, t2: Tensor] | [m0: Tensor, t1: Tensor, t2: Tensor, relativeB1: Tensor]> {
  readonly sequence: EPGSequence
  readonly nStates: number

  /**
   * `flipAngles` of the RF pulses are in rad; their number is the number of acquisitions. `echoTime`,
   * `repetitionTime` and `inversionTime` are in s. Truncating the number `nStates` of EPG states speeds up the
   * simulation at the cost of accuracy.
   */
  constructor(
    options: { flipAngles?: TensorLike; echoTime?: number; repetitionTime?: number; inversionTime?: number; nStates?: number } = {},
  ) {
    super()
    const { flipAngles = [...DELICS_FLIP_ANGLES], echoTime = 0.0007, repetitionTime = 0.012, inversionTime = 0.02, nStates = 64 } = options
    this.sequence = new EPGSequence([new InversionBlock(inversionTime), new FispBlock(flipAngles, 0, echoTime, repetitionTime)])
    this.nStates = nStates
  }

  /**
   * Simulate the signal for the equilibrium signal `m0` (complex), the relaxation times `t1` and `t2` in s and
   * optionally the relative B1 amplitude `relativeB1`, all of shape `(...)`, e.g. `(*other, coils, z, y, x)`.
   * Returns shape `(acquisitions, ...)`.
   */
  forward(m0: Tensor, t1: Tensor, t2: Tensor, relativeB1?: Tensor): Tensor {
    const parameters = new Parameters(m0, t1, t2, relativeB1)
    const [, signals] = this.sequence.call(parameters, this.nStates)
    return stack(signals, 0).expand([signals.length, ...parameters.shape])
  }
}
