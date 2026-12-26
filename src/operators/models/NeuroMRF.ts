/** NeuroMRF (EPG) signal model. */
import { stack } from '../../tensor/index.ts'
import type { Tensor, TensorLike } from '../../tensor/index.ts'
import { degToRad } from '../../utils/unitConversion.ts'
import { SignalModel } from '../SignalModel.ts'
import { EPGSequence, FispBlock, InversionBlock, Parameters } from './EPG.ts'

/**
 * Generate the flip angles of the DeliCS dataset in rad: two triangular trains up to 25° and 75° followed by a constant
 * flip angle, 500 in total.
 */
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

/** The 500 flip angles of the DeliCS dataset in rad, the default of `NeuroMRF`. */
export const DELICS_FLIP_ANGLES: readonly number[] = delicsFlipAngles()

/**
 * A fingerprinting signal model with inversion preparation.
 *
 * An extended phase graph (EPG) simulation of a single inversion prepared FISP block with varying flip angles. Matches
 * the signal model of [DeliCS] (raw k-space data available at [zenodo]).
 *
 * The model is on purpose not flexible in all design choices. Write a `SignalModel` based on this implementation to
 * simulate a different sequence.
 *
 * References:
 * - [DeliCS] Schauman, S.S., Iyer, S.S., Sandino, C.M. et al. Deep learning initialized compressed sensing (Deli-CS) in
 *   volumetric spatio-temporal subspace reconstruction. Magn Reson Mater Phy 38 (2025).
 *   https://doi.org/10.1007/s10334-024-01222-w
 * - [zenodo] https://zenodo.org/records/7697373
 */
export class NeuroMRF extends SignalModel<[m0: Tensor, t1: Tensor, t2: Tensor] | [m0: Tensor, t1: Tensor, t2: Tensor, relativeB1: Tensor]> {
  /** The simulated sequence: an inversion followed by one FISP block. */
  readonly sequence: EPGSequence
  /** Number of EPG states that are simulated. */
  readonly nStates: number

  /**
   * @param options.flipAngles - Flip angles of the RF pulses in rad. Their number is the number of acquisitions. By
   *   default `DELICS_FLIP_ANGLES`.
   * @param options.echoTime - Echo time in s, 0.0007 by default.
   * @param options.repetitionTime - Repetition time in s, 0.012 by default.
   * @param options.inversionTime - Inversion time in s, 0.02 by default.
   * @param options.nStates - Number of EPG states to simulate, 64 by default. Truncating the number of states speeds up
   *   the simulation at the cost of accuracy.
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
   * Simulate the NeuroMRF signal.
   *
   * @param m0 - Equilibrium signal / proton density (complex), with shape `(...)`, for example
   *   `(*other, coils, z, y, x)` or `(samples)`.
   * @param t1 - Longitudinal relaxation time T1 in s, with shape `(...)`.
   * @param t2 - Transversal relaxation time T2 in s, with shape `(...)`.
   * @param relativeB1 - Relative B1 amplitude scaling factor, with shape `(...)`. Without it no B1 inhomogeneity is
   *   applied.
   * @returns The simulated fingerprinting signal with shape `(acquisitions, ...)`, for example
   *   `(acquisitions, *other, coils, z, y, x)` or `(acquisitions, samples)`, with one entry per acquisition of the
   *   sequence.
   */
  forward(m0: Tensor, t1: Tensor, t2: Tensor, relativeB1?: Tensor): Tensor {
    const parameters = new Parameters(m0, t1, t2, relativeB1)
    const [, signals] = this.sequence.call(parameters, this.nStates)
    return stack(signals, 0).expand([signals.length, ...parameters.shape])
  }
}
