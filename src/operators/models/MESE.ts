/** Multi-echo spin echo (MESE) signal model (EPG). */
import { stack } from '../../tensor/index.ts'
import type { Tensor, TensorLike } from '../../tensor/index.ts'
import { SignalModel } from '../SignalModel.ts'
import { EPGSequence, Parameters, TseBlock } from './EPG.ts'

/**
 * Multi-echo spin echo (MESE) signal model.
 *
 * Simulates an excitation pulse followed by a train of refocusing pulses, each producing a spin echo [Meiboom], with
 * the extended phase graph (EPG) formalism:
 *
 *      Excitation    α₁                    α₂
 *         | --TE/2-- | --TE/2-- | --TE/2-- | --TE/2-- | ...
 *                  Echo 1                Echo 2
 *
 * If all refocusing flip angles are 180° and `relativeB1 = 1`, the echo amplitudes follow a pure T2 decay. If the
 * effective flip angles deviate from 180° (reduced flip angles or B1 inhomogeneity), stimulated echo pathways arise and
 * the signal depends on both T1 and T2.
 *
 * References:
 * - [Meiboom] Meiboom S, Gill D. Modified spin-echo method for measuring nuclear relaxation times. Rev Sci Instrum.
 *   1958
 */
export class MultiEchoSpinEcho extends SignalModel<[m0: Tensor, t1: Tensor, t2: Tensor] | [m0: Tensor, t1: Tensor, t2: Tensor, relativeB1: Tensor]> {
  /** The simulated sequence: one turbo spin echo block. */
  readonly sequence: EPGSequence
  /** Number of EPG states that are simulated. */
  readonly nStates: number

  /**
   * @param flipAngles - Flip angles of the refocusing pulses in rad, with shape `(echoes,)`.
   * @param rfPhases - RF phases of the refocusing pulses in rad, with shape `(echoes,)`.
   * @param options.echoTime - Echo time in s, 0.02 by default.
   * @param options.nStates - Number of EPG states to simulate, 32 by default. Truncating the number of states speeds up
   *   the simulation at the cost of accuracy.
   */
  constructor(flipAngles: TensorLike, rfPhases: TensorLike, options: { echoTime?: number; nStates?: number } = {}) {
    super()
    this.sequence = new EPGSequence([new TseBlock(flipAngles, rfPhases, options.echoTime ?? 0.02)])
    this.nStates = options.nStates ?? 32
  }

  /**
   * Simulate the multi-echo spin echo signal.
   *
   * All inputs broadcast to the shape `(...)` of the result.
   *
   * @param m0 - Equilibrium magnetization / proton density, with shape `(...)`, for example `(*other, coils, z, y, x)`
   *   or `(samples)`.
   * @param t1 - Longitudinal relaxation time T1 in s, with shape `(...)`.
   * @param t2 - Transversal relaxation time T2 in s, with shape `(...)`.
   * @param relativeB1 - Relative B1 amplitude scaling factor, with shape `(...)`. Without it no B1 inhomogeneity is
   *   applied.
   * @returns The simulated signal with shape `(echoes, ...)`, for example `(echoes, *other, coils, z, y, x)` or
   *   `(echoes, samples)`, with one entry per refocusing pulse of the echo train.
   */
  forward(m0: Tensor, t1: Tensor, t2: Tensor, relativeB1?: Tensor): Tensor {
    const parameters = new Parameters(m0, t1, t2, relativeB1)
    const [, signals] = this.sequence.call(parameters, this.nStates)
    return stack(signals, 0).expand([signals.length, ...parameters.shape])
  }
}
