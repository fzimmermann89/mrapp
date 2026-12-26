/** Multi-echo spin echo (MESE) signal model (EPG). */
import { stack } from '../../tensor/index.ts'
import type { Tensor, TensorLike } from '../../tensor/index.ts'
import { SignalModel } from '../SignalModel.ts'
import { EPGSequence, Parameters, TseBlock } from './EPG.ts'

/**
 * Multi-echo spin echo (MESE) signal model.
 *
 * Simulates an excitation pulse followed by a train of refocusing pulses, each producing a spin echo
 * (Meiboom and Gill, Rev Sci Instrum 1958), with the extended phase graph formalism:
 *
 *     Excitation    α₁                    α₂
 *        | --TE/2-- | --TE/2-- | --TE/2-- | --TE/2-- | ...
 *                 Echo 1                Echo 2
 *
 * If all refocusing flip angles are 180° and `relativeB1 = 1`, the echo amplitudes follow a pure T2 decay.
 * If the effective flip angles deviate from 180°, stimulated echo pathways arise and the signal depends on both
 * T1 and T2.
 */
export class MultiEchoSpinEcho extends SignalModel<[m0: Tensor, t1: Tensor, t2: Tensor] | [m0: Tensor, t1: Tensor, t2: Tensor, relativeB1: Tensor]> {
  readonly sequence: EPGSequence
  readonly nStates: number

  /**
   * `flipAngles` and `rfPhases` of the refocusing pulses are in rad and have shape `(echoes,)`, `echoTime` is
   * in s. Truncating the number `nStates` of EPG states speeds up the simulation at the cost of accuracy.
   */
  constructor(flipAngles: TensorLike, rfPhases: TensorLike, options: { echoTime?: number; nStates?: number } = {}) {
    super()
    this.sequence = new EPGSequence([new TseBlock(flipAngles, rfPhases, options.echoTime ?? 0.02)])
    this.nStates = options.nStates ?? 32
  }

  /**
   * Simulate the signal for the equilibrium magnetization `m0`, the relaxation times `t1` and `t2` in s and
   * optionally the relative B1 amplitude `relativeB1`, all of shape `(...)`, e.g. `(*other, coils, z, y, x)`.
   * Returns shape `(echoes, ...)`.
   */
  forward(m0: Tensor, t1: Tensor, t2: Tensor, relativeB1?: Tensor): Tensor {
    const parameters = new Parameters(m0, t1, t2, relativeB1)
    const [, signals] = this.sequence.call(parameters, this.nStates)
    return stack(signals, 0).expand([signals.length, ...parameters.shape])
  }
}
