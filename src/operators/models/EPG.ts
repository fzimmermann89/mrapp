/** Extended phase graph (EPG) signal models. */
import { defineKernels, kernelHead, perDevice, run } from '../../backend/device.ts'
import {
  MAX_RANK,
  META_INPUTS,
  Tensor,
  broadcastShapes,
  broadcastTensors,
  checkpoint,
  complex,
  einsum,
  keep,
  onesLike,
  padNd,
  polar,
  promote,
  record,
  stack,
  stridedMeta,
  stridedPositions,
  sub,
  tensor,
  tidy,
} from '../../tensor/index.ts'
import type { DType, TensorLike } from '../../tensor/index.ts'
import { reduceView, unsqueezeRight, unsqueezeTensorsRight } from '../../utils/reshape.ts'

/** Convert a number, array or tensor to a float32 tensor. */
const asTensor = (x: TensorLike): Tensor => tensor(x, { dtype: 'float32' })

/** Values of `x` if they are known on the host. Values given as tensors live on the GPU and are not validated. */
function hostValues(x: TensorLike): number[] | undefined {
  if (x instanceof Tensor) return undefined
  return (ArrayBuffer.isView(x) ? Array.from(x) : ([x] as unknown[]).flat(Infinity)) as number[]
}

/** Throw an error starting with `message` if a value of `x` that is known on the host is negative. */
function assertNotNegative(x: TensorLike, message: string): void {
  const values = hostValues(x)
  if (values?.some((v) => v < 0)) throw new Error(`${message} (${Math.min(...values)}) not allowed.`)
}

/**
 * Tissue parameters for EPG simulation.
 *
 * The parameters broadcast with each other. Their broadcast shape `(...)` is the shape of the batch dimensions of the
 * EPG states.
 */
export class Parameters {
  /** Steady state magnetization (complex) */
  readonly m0: Tensor
  /** T1 relaxation time [s] */
  readonly t1: Tensor
  /** T2 relaxation time [s] */
  readonly t2: Tensor
  /** Relative B1 scaling factor (complex) */
  readonly relativeB1?: Tensor
  /** T1 rho relaxation time [s] */
  readonly t1Rho?: Tensor

  /**
   * @param m0 - Steady state magnetization (complex).
   * @param t1 - Longitudinal relaxation time T1 in s.
   * @param t2 - Transversal relaxation time T2 in s.
   * @param relativeB1 - Relative B1 scaling factor (complex). Its magnitude scales the flip angles, its angle is added
   *   to the RF phases.
   * @param t1Rho - T1 rho relaxation time in s. Only used by `T1RhoPrepBlock`.
   */
  constructor(m0: Tensor, t1: Tensor, t2: Tensor, relativeB1?: Tensor, t1Rho?: Tensor) {
    this.m0 = m0
    this.t1 = t1
    this.t2 = t2
    this.relativeB1 = relativeB1
    this.t1Rho = t1Rho
  }

  /** The parameters that are set. */
  private get broadcasted(): Tensor[] {
    return [this.t1, this.t2, this.m0, this.relativeB1, this.t1Rho].filter((x) => x !== undefined)
  }

  /** Broadcasted shape of the parameters. */
  get shape(): number[] {
    return broadcastShapes(...this.broadcasted.map((x) => x.shape))
  }

  /** Promoted data type of the parameters. */
  get dtype(): DType {
    return promote(...this.broadcasted.map((x) => x.dtype))
  }

  /** Number of dimensions of the parameters. */
  get ndim(): number {
    return Math.max(...this.broadcasted.map((x) => x.rank))
  }
}

/**
 * The constants of `rfMatrix`: the mixing of the states by a pulse about the x axis as a quadratic form in
 * `(cos, sin)` of half the flip angle, and the multiples of the pulse phase by which its elements are rotated.
 */
const rfConstants = perDevice(() => {
  const [i, o] = [complex(0, 1), complex(0, 0)]
  const mixing = tensor([
    [
      [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
      [[o, o, complex(0, -2)], [o, o, complex(0, 2)], [complex(0, -1), i, o]],
    ],
    [
      [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
      [[0, 1, 0], [1, 0, 0], [0, 0, -1]],
    ],
  ])
  const phaseFactors = tensor([
    [0, 2, 1],
    [-2, 0, -1],
    [-1, 1, 0],
  ])
  return keep({ mixing, phaseFactors })
})

/**
 * Rotation matrix describing the mixing of the EPG configuration states `(f_plus, f_minus, z)` due to an RF pulse.
 *
 * @param flipAngle - Flip angle of the RF pulse in rad.
 * @param phase - Phase of the RF pulse in rad. Broadcasts with `flipAngle`.
 * @param relativeB1 - Complex scaling due to B1 inhomogeneities: the flip angle is multiplied by its magnitude and its
 *   angle is added to the phase. Has to broadcast with `flipAngle` and `phase`.
 * @returns The matrix with shape `(..., 3, 3)`, where `(...)` is the broadcast shape of the inputs.
 */
export function rfMatrix(flipAngle: Tensor | number, phase: Tensor | number, relativeB1?: Tensor): Tensor {
  let [angle, rotation] = [asTensor(flipAngle), asTensor(phase)]
  if (relativeB1) {
    // relativeB1 and flipAngle need to be correctly broadcasted at this point
    angle = angle.mul(relativeB1.abs())
    rotation = rotation.add(relativeB1.angle())
  }
  const { mixing, phaseFactors } = rfConstants()
  const half = polar(1, angle.mul(0.5)).viewAsReal()
  const twist = polar(1, unsqueezeRight(rotation, 2).mul(phaseFactors))
  return einsum('... a, ... b, a b out in -> ... out in', half, half, mixing).mul(twist)
}

/**
 * Propagate EPG states through an RF rotation.
 *
 * @param state - EPG configuration states with shape `(..., 3 (f_plus, f_minus, z), n)`.
 * @param matrix - Rotation matrix describing the mixing of the states due to an RF pulse, as returned by `rfMatrix`,
 *   with shape `(..., 3, 3)`.
 * @returns The EPG configuration states after the RF pulse, with shape `(..., 3 (f_plus, f_minus, z), n)`.
 */
export const rf = (state: Tensor, matrix: Tensor): Tensor => matrix.matmul(state)

/** Index in the kernel metadata of the first value specific to the shift kernel. */
const EXTRA = META_INPUTS + MAX_RANK + 1
/** Compute kernel for `shift`: moves `f_plus` up and `f_minus` down by one dephasing order, or applies the adjoint. */
const shiftKernel = defineKernels(
  'epg:shift',
  [[]],
  () => `
${kernelHead(`@group(0) @binding(1) var<storage, read> X: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> O: array<vec2<f32>>;`)}
  ${stridedPositions(1, META_INPUTS)}
  let n = M[${EXTRA}];
  let row = M[${EXTRA + 1}];
  let col = M[${EXTRA + 2}];
  let k = i % n;
  let r = (i / n) % 3;
  var value = X[p0];
  if (M[${EXTRA + 3}] == 0) {
    if (r == 0) {
      if (k == 0) { value = X[p0 + row + col] * vec2<f32>(1.0, -1.0); } else { value = X[p0 - col]; }
    }
    if (r == 1) {
      if (k < n - 1) { value = X[p0 + col]; } else { value = vec2<f32>(); }
    }
  } else {
    if (r == 0) {
      if (k < n - 1) { value = X[p0 + col]; } else { value = vec2<f32>(); }
    }
    if (r == 1) {
      value = vec2<f32>();
      if (k > 0) { value = X[p0 - col]; }
      if (k == 1) { value += X[p0 - row - col] * vec2<f32>(1.0, -1.0); }
    }
  }
  O[i] = value;
}`,
)

/**
 * Shift of the transverse states by one dephasing order (`adjoint = false`) or its adjoint.
 *
 * In the forward direction `f_plus[k]` becomes `f_plus[k - 1]`, `f_minus[k]` becomes `f_minus[k + 1]`, the highest
 * order of `f_minus` becomes 0 and `f_plus[0]` becomes the complex conjugate of the previous `f_minus[1]`. The `z`
 * states are unchanged. The backward pass applies the adjoint.
 */
function shift(state: Tensor, adjoint: boolean): Tensor {
  const x = state.cast('complex64')
  const out = Tensor.empty(x.shape, 'complex64')
  const meta = stridedMeta(x.shape, [x], 4)
  meta.set([x.shape.at(-1)!, x.strides.at(-2)!, x.strides.at(-1)!, Number(adjoint)], EXTRA)
  run(...shiftKernel(), meta, [{ buffer: x.storage.buffer }, { buffer: out.storage.buffer, write: true }], out.size)
  return record(out, [x], (g) => [shift(g, !adjoint)], [])
}

/**
 * Propagate EPG states through a "unit" gradient.
 *
 * Increases the dephasing order of the transverse states by one. States that would exceed the highest order `n - 1` are
 * dropped, the `z` states are unchanged.
 *
 * @param state - EPG configuration states with shape `(..., 3 (f_plus, f_minus, z), n)` with `n > 1` configuration
 *   states.
 * @returns The EPG configuration states after the gradient, with shape `(..., 3 (f_plus, f_minus, z), n)`.
 */
export const gradientDephasing = (state: Tensor): Tensor => shift(state, false)

/**
 * Calculate the relaxation vector `(e2, e2, e1)` with `e1 = exp(-relaxationTime / t1)` and
 * `e2 = exp(-relaxationTime / t2)`.
 *
 * @param relaxationTime - Duration of the relaxation, in the unit of `t1` and `t2`. Has to broadcast with them.
 * @param t1 - Longitudinal relaxation time.
 * @param t2 - Transversal relaxation time.
 * @returns The factors by which the states `(f_plus, f_minus, z)` decay, with shape `(..., 3)`.
 */
export function relaxMatrix(relaxationTime: Tensor | number, t1: Tensor, t2: Tensor): Tensor {
  const [r1, r2] = broadcastTensors(t1, t2)
  return asTensor(relaxationTime).unsqueeze(-1).neg().div(stack([r2, r2, r1], -1)).exp()
}

/**
 * Propagate EPG states through a period of relaxation and recovery.
 *
 * All states are multiplied by their relaxation factor. With `t1Recovery`, `1 - e1` is added to the `z` state of order
 * 0.
 *
 * @param states - EPG configuration states with shape `(..., 3 (f_plus, f_minus, z), n)`.
 * @param relaxationMatrix - Relaxation factors of the states as returned by `relaxMatrix`, with shape `(..., 3)`.
 * @param t1Recovery - Whether the longitudinal state recovers towards equilibrium. `true` by default.
 * @returns The EPG configuration states after relaxation and recovery, with shape `(..., 3 (f_plus, f_minus, z), n)`.
 */
export function relax(states: Tensor, relaxationMatrix: Tensor, t1Recovery = true): Tensor {
  const relaxed = states.mul(relaxationMatrix.unsqueeze(-1))
  if (!t1Recovery) return relaxed
  // the longitudinal state of order zero recovers towards equilibrium
  const recovery = sub(1, relaxationMatrix.index('...', 2, 'new', 'new'))
  return relaxed.add(padNd(recovery, [[2, 0], [0, states.shape.at(-1)! - 1]]))
}

/**
 * Calculate the acquired signal from the EPG state: `m0` times the `f_plus` state of order 0.
 *
 * @param state - EPG configuration states with shape `(..., 3 (f_plus, f_minus, z), n)`.
 * @param m0 - Steady state magnetization (complex), with shape `(...)`.
 * @returns The signal with shape `(...)`.
 */
export const acquisition = (state: Tensor, m0: Tensor): Tensor => m0.mul(state.index('...', 0, 0))

/**
 * Generate initial EPG states in equilibrium: the `z` state of order 0 is 1, all other states are 0.
 *
 * @param shape - Shape of the state tensor without the last two dimensions. Should match the shape of the parameters.
 * @param nStates - Number of EPG configuration states, at least 2. 20 by default.
 * @returns The initial complex EPG states with shape `(*shape, 3 (f_plus, f_minus, z), nStates)`.
 * @throws If `nStates` is less than 2.
 */
export function initialState(shape: readonly number[], nStates = 20): Tensor {
  if (nStates < 2) throw new Error('Number of states should be at least 2.')
  const equilibrium = new Float32Array(6 * nStates)
  equilibrium[4 * nStates] = 1
  return tensor(equilibrium, { shape: [3, nStates], dtype: 'complex64' }).expand([...shape, 3, nStates])
}

/**
 * RF matrices of the time points along the first dimension of `flipAngles` and `phases`.
 *
 * With `relativeB1` they depend on the position and are computed one time point at a time to save memory.
 */
function rfMatrices(flipAngles: Tensor, phases: Tensor, relativeB1?: Tensor): (i: number) => Tensor {
  if (relativeB1) return (i) => rfMatrix(flipAngles.select(0, i), phases.select(0, i), relativeB1)
  const matrices = rfMatrix(flipAngles, phases)
  return (i) => matrices.select(0, i)
}

/** States after a block and the signals acquired during the block. */
export type BlockResult = [states: Tensor, signals: Tensor[]]

/**
 * Apply `step` for each of the `n` time points, collecting the signal each of them acquires.
 *
 * Intermediate tensors of a time point are freed, except for those that a graph recorded for differentiation reads.
 */
function simulate(states: Tensor, n: number, step: (states: Tensor, i: number) => [Tensor, Tensor]): BlockResult {
  const signal: Tensor[] = []
  let current = states
  for (let i = 0; i < n; i++) {
    const previous = current
    ;[current, signal[i]] = tidy(() => step(current, i))
    if (i > 0 && !current.requiresGrad) previous.dispose()
  }
  return [current, signal]
}

/**
 * Base class for EPG blocks.
 *
 * A block maps tissue parameters and EPG configuration states to the states after the block and the list of signals
 * acquired during the block.
 */
export abstract class EPGBlock {
  /**
   * Apply the block.
   *
   * @param parameters - Tissue parameters.
   * @param states - EPG configuration states with shape `(..., 3 (f_plus, f_minus, z), n)`, or their number. For a
   *   number, the equilibrium state `(0, 0, 1)` with that many configuration states is used. The number should be large
   *   enough to capture the signal dynamics: more states increase the accuracy of the simulation and the computational
   *   cost. 20 by default.
   * @returns The EPG configuration states after the block and the acquired signals, each with the shape `(...)` of the
   *   parameters.
   */
  call(parameters: Parameters, states: Tensor | number = 20): BlockResult {
    if (typeof states === 'number') return this.forward(parameters, initialState(parameters.shape, states))
    return this.forward(parameters, states)
  }

  /**
   * Apply the block.
   *
   * @param parameters - Tissue parameters.
   * @param states - EPG configuration states with shape `(..., 3 (f_plus, f_minus, z), n)`.
   * @returns The EPG configuration states after the block and the acquired signals.
   */
  abstract forward(parameters: Parameters, states: Tensor): BlockResult

  /** Duration of the block, in the unit of the times it was created with. */
  abstract get duration(): Tensor
}

/** RF pulse block: a single instantaneous RF pulse. */
export class RFBlock extends EPGBlock {
  /** Flip angle in rad. */
  readonly flipAngle: Tensor
  /** Initial RF phase in rad. */
  readonly phase: Tensor

  /**
   * @param flipAngle - Flip angle in rad.
   * @param phase - Initial RF phase in rad.
   */
  constructor(flipAngle: TensorLike, phase: TensorLike) {
    super()
    this.flipAngle = asTensor(flipAngle)
    this.phase = asTensor(phase)
  }

  /**
   * Apply the RF pulse to the EPG states. The pulse is scaled by `parameters.relativeB1`.
   *
   * @returns The EPG configuration states after the pulse and an empty list.
   */
  forward(parameters: Parameters, states: Tensor): BlockResult {
    return [rf(states, rfMatrix(this.flipAngle, this.phase, parameters.relativeB1)), []]
  }

  /** Duration of the block: 0. */
  get duration(): Tensor {
    return tensor(0)
  }
}

/** Acquisition block. Leaves the states unchanged and returns the acquired signal. */
export class AcquisitionBlock extends EPGBlock {
  /**
   * Acquire the signal of the EPG states.
   *
   * @returns The unchanged EPG configuration states and a list with the acquired signal of shape `(...)`.
   */
  forward(parameters: Parameters, states: Tensor): BlockResult {
    return [states, [acquisition(states, parameters.m0)]]
  }

  /** Duration of the block: 0. */
  get duration(): Tensor {
    return tensor(0)
  }
}

/** Gradient dephasing block: a "unit" gradient that increases the dephasing order of the transverse states by one. */
export class GradientDephasingBlock extends EPGBlock {
  /**
   * Apply the gradient dephasing to the EPG states.
   *
   * @returns The EPG configuration states after the gradient and an empty list.
   */
  forward(_parameters: Parameters, states: Tensor): BlockResult {
    return [gradientDephasing(states), []]
  }

  /** Duration of the block: 0. */
  get duration(): Tensor {
    return tensor(0)
  }
}

/**
 * FISP data acquisition block.
 *
 * The block consists of a series of RF pulses with different flip angles and phases followed by an acquisition:
 *   - rf with flipAngles[i] and rfPhases[i]
 *   - relax for te[i]
 *   - acquisition
 *   - gradient dephasing
 *   - relax for tr[i] - te[i]
 */
export class FispBlock extends EPGBlock {
  /** Flip angles of the RF pulses in rad, with shape `(time, ...)`. */
  readonly flipAngles: Tensor
  /** Phases of the RF pulses in rad, with shape `(time, ...)`. */
  readonly rfPhases: Tensor
  /** Echo time, with shape `(time, ...)`. */
  readonly te: Tensor
  /** Repetition time, with shape `(time, ...)`. */
  readonly tr: Tensor

  /**
   * The four arguments broadcast with each other to the shape `(time, ...)`. The dimensions after `time` are aligned
   * from the left with the dimensions of the parameters.
   *
   * @param flipAngles - Flip angles of the RF pulses in rad.
   * @param rfPhases - Phases of the RF pulses in rad.
   * @param te - Echo time.
   * @param tr - Repetition time.
   * @throws If the shapes cannot be broadcast, if an echo time is negative or if an echo time is longer than the
   *   repetition time. The values are only checked if they are not given as tensors.
   */
  constructor(flipAngles: TensorLike, rfPhases: TensorLike, te: TensorLike, tr: TensorLike) {
    super()
    const tensors = [flipAngles, rfPhases, te, tr].map(asTensor)
    let shape: number[]
    try {
      shape = broadcastShapes(...tensors.map((x) => x.shape))
    } catch {
      const [f, p, e, r] = tensors.map((x) => `[${x.shape}]`)
      throw new Error(`Shapes of flipAngles (${f}), rfPhases (${p}), te (${e}) and tr (${r}) cannot be broadcasted.`)
    }
    ;[this.flipAngles, this.rfPhases, this.te, this.tr] = tensors.map((x) => x.expand(shape))
    const [echo, repetition] = [hostValues(te), hostValues(tr)]
    // values on the host are compared where they pair up without broadcasting one dimension against another
    const [echoShape, repetitionShape] = [tensors[2].shape.join(), tensors[3].shape.join()]
    if (echo && repetition && (echo.length === 1 || repetition.length === 1 || echoShape === repetitionShape)) {
      const n = Math.max(echo.length, repetition.length)
      if (Array.from({ length: n }, (_, i) => echo[i % echo.length] > repetition[i % repetition.length]).some(Boolean)) {
        throw new Error(`echotime (${echo}) should be smaller than repetition time (${repetition}).`)
      }
    }
    assertNotNegative(te, 'Negative echo time')
  }

  /** Duration of the block: the sum of the repetition times over the time dimension. */
  get duration(): Tensor {
    if (this.tr.rank === 0) return this.tr
    return this.tr.sum(0)
  }

  /**
   * Apply the FISP block to the EPG states.
   *
   * @returns The EPG configuration states after the block and the acquired signals, one of shape `(...)` per RF pulse.
   */
  forward(parameters: Parameters, states: Tensor): BlockResult {
    // +1 for time dimension
    const ndim = parameters.ndim + 1
    const [flipAngles, rfPhases] = unsqueezeTensorsRight([this.flipAngles, this.rfPhases], ndim)
    // echo and repetition times that are the same for all time points keep a time dimension of size one
    const [te, tr] = unsqueezeTensorsRight([this.te, this.tr].map((x) => (x.rank ? reduceView(x, 0) : x)), ndim)
    const matrices = rfMatrices(flipAngles, rfPhases, parameters.relativeB1)
    const relaxTe = relaxMatrix(te, parameters.t1, parameters.t2)
    const relaxTr = relaxMatrix(tr.sub(te), parameters.t1, parameters.t2)
    return simulate(states, flipAngles.shape[0], (current, i) => {
      let next = rf(current, matrices(i))
      next = relax(next, relaxTe.select(0, i % relaxTe.shape[0]))
      const signal = acquisition(next, parameters.m0)
      next = gradientDephasing(next)
      next = relax(next, relaxTr.select(0, i % relaxTr.shape[0]))
      return [next, signal]
    })
  }
}

/**
 * TSE data acquisition block.
 *
 * The block consists of a 90° excitation pulse followed by a series of refocusing pulses with different flip
 * angles and phases followed by an acquisition:
 *   - rf excitation with 90° and phase 90°
 *   - relax for te/2
 *   - gradient dephasing
 *   - rf with refocusingFlipAngles[i] and refocusingRfPhases[i]
 *   - gradient dephasing
 *   - relax for te/2
 *   - acquisition
 */
export class TseBlock extends EPGBlock {
  /** Flip angles of the refocusing RF pulses in rad, with shape `(time, ...)`. */
  readonly refocusingFlipAngles: Tensor
  /** Phases of the refocusing RF pulses in rad, with shape `(time, ...)`. */
  readonly refocusingRfPhases: Tensor
  /** Echo time. */
  readonly te: Tensor

  /**
   * The flip angles and phases broadcast with each other to the shape `(time, ...)`. The dimensions after `time` are
   * aligned from the left with the dimensions of the parameters.
   *
   * @param refocusingFlipAngles - Flip angles of the refocusing RF pulses in rad.
   * @param refocusingRfPhases - Phases of the refocusing RF pulses in rad.
   * @param te - Echo time.
   * @throws If the shapes cannot be broadcast or if the echo time is negative. The echo time is only checked if it is
   *   not given as a tensor.
   */
  constructor(refocusingFlipAngles: TensorLike, refocusingRfPhases: TensorLike, te: TensorLike) {
    super()
    const tensors = [refocusingFlipAngles, refocusingRfPhases].map(asTensor)
    let shape: number[]
    try {
      shape = broadcastShapes(...tensors.map((x) => x.shape))
    } catch {
      throw new Error(`Shapes of flipAngles ([${tensors[0].shape}]) and rfPhases ([${tensors[1].shape}]) cannot be broadcasted.`)
    }
    ;[this.refocusingFlipAngles, this.refocusingRfPhases] = tensors.map((x) => x.expand(shape))
    this.te = asTensor(te)
    assertNotNegative(te, 'Negative echo time')
  }

  /** Duration of the block: the echo time times the number of refocusing pulses. */
  get duration(): Tensor {
    return this.te.mul(this.refocusingFlipAngles.shape[0] ?? 1)
  }

  /**
   * Apply the TSE block to the EPG states.
   *
   * The excitation and the refocusing pulses are scaled by `parameters.relativeB1`.
   *
   * @returns The EPG configuration states after the block and the acquired signals, one of shape `(...)` per refocusing
   *   pulse.
   */
  forward(parameters: Parameters, states: Tensor): BlockResult {
    // +1 for time dimension
    const [flipAngles, rfPhases] = unsqueezeTensorsRight([this.refocusingFlipAngles, this.refocusingRfPhases], parameters.ndim + 1)
    const matrices = rfMatrices(flipAngles, rfPhases, parameters.relativeB1)
    const relaxation = relaxMatrix(this.te.mul(0.5), parameters.t1, parameters.t2)
    const excited = rf(states, rfMatrix(Math.PI / 2, Math.PI / 2, parameters.relativeB1))
    return simulate(excited, flipAngles.shape[0], (current, i) => {
      let next = relax(current, relaxation)
      next = gradientDephasing(next)
      next = rf(next, matrices(i))
      next = gradientDephasing(next)
      next = relax(next, relaxation)
      return [next, acquisition(next, parameters.m0)]
    })
  }
}

/**
 * T1 inversion preparation block.
 *
 * A 180° pulse followed by relaxation during the inversion time. The inversion pulse is assumed to be B1 insensitive.
 */
export class InversionBlock extends EPGBlock {
  /** Inversion time. */
  readonly inversionTime: Tensor

  /**
   * @param inversionTime - Inversion time, in the unit of `t1` and `t2`.
   * @throws If the inversion time is negative. It is only checked if it is not given as a tensor.
   */
  constructor(inversionTime: TensorLike) {
    super()
    this.inversionTime = asTensor(inversionTime)
    assertNotNegative(inversionTime, 'Negative inversion time')
  }

  /**
   * Apply the inversion block to the EPG states.
   *
   * @returns The EPG configuration states after the block and an empty list.
   */
  forward(parameters: Parameters, states: Tensor): BlockResult {
    const inverted = rf(states, rfMatrix(Math.PI, 0))
    return [relax(inverted, relaxMatrix(this.inversionTime, parameters.t1, parameters.t2)), []]
  }

  /** Duration of the block: the inversion time. */
  get duration(): Tensor {
    return this.inversionTime
  }
}

/**
 * T2 preparation block.
 *
 * Consists of a 90° pulse, relaxation during TE/2, 180° pulse, relaxation during TE/2 and a -90° pulse, followed by a
 * gradient dephasing as spoiler. The pulses are assumed to be B1 insensitive.
 */
export class T2PrepBlock extends EPGBlock {
  /** Echo time of the T2 preparation. */
  readonly te: Tensor

  /**
   * @param te - Echo time of the T2 preparation, in the unit of `t1` and `t2`.
   * @throws If the echo time is negative. It is only checked if it is not given as a tensor.
   */
  constructor(te: TensorLike) {
    super()
    this.te = asTensor(te)
    assertNotNegative(te, 'Negative echo time')
  }

  /**
   * Apply the T2 preparation block to the EPG states.
   *
   * @returns The EPG configuration states after the block and an empty list.
   */
  forward(parameters: Parameters, states: Tensor): BlockResult {
    // 90° pulse -> relaxation during TE/2 -> 180° pulse -> relaxation during TE/2 -> -90° pulse
    const te2Relax = relaxMatrix(this.te.mul(0.5), parameters.t1, parameters.t2)
    states = rf(states, rfMatrix(Math.PI / 2, 0))
    states = relax(states, te2Relax)
    states = rf(states, rfMatrix(Math.PI, Math.PI / 2))
    states = relax(states, te2Relax)
    states = rf(states, rfMatrix(Math.PI / 2, -Math.PI))
    // Spoiler
    return [gradientDephasing(states), []]
  }

  /** Duration of the block: the echo time of the preparation. */
  get duration(): Tensor {
    return this.te
  }
}

/**
 * T1 rho preparation block.
 *
 * Consists of a 90° pulse, then T1 rho relaxation of the transverse states during a spin-lock pulse followed by a -90°
 * pulse and a gradient dephasing as spoiler. The pulses are assumed to be B1 insensitive. Without `t1Rho` in the
 * parameters the states are unchanged.
 */
export class T1RhoPrepBlock extends EPGBlock {
  /** Duration of the spin-lock pulse. */
  readonly spinLockDuration: Tensor

  /** @param spinLockDuration - Duration of the spin-lock pulse, in the unit of `t1Rho`. */
  constructor(spinLockDuration: TensorLike) {
    super()
    this.spinLockDuration = asTensor(spinLockDuration)
  }

  /**
   * Apply the T1 rho preparation block to the EPG states.
   *
   * @returns The EPG configuration states after the block and an empty list.
   */
  forward(parameters: Parameters, states: Tensor): BlockResult {
    if (!parameters.t1Rho) return [states, []]
    // 90° pulse -> T1 rho relaxation during spin lock pulse -> -90° pulse
    states = rf(states, rfMatrix(Math.PI / 2, 0))
    const eT1Rho = this.spinLockDuration.neg().div(parameters.t1Rho).exp()
    states = relax(states, stack([eT1Rho, eT1Rho, onesLike(eT1Rho)], -1), false)
    states = rf(states, rfMatrix(Math.PI / 2, -Math.PI))
    // Spoiler
    return [gradientDephasing(states), []]
  }

  /** Duration of the block: the duration of the spin-lock pulse. */
  get duration(): Tensor {
    return this.spinLockDuration
  }
}

/** Delay block: relaxation and recovery during the delay time. */
export class DelayBlock extends EPGBlock {
  /** Delay time. */
  readonly delayTime: Tensor

  /**
   * @param delayTime - Delay time, in the unit of `t1` and `t2`. A tensor is aligned from the left with the dimensions
   *   of the parameters.
   * @throws If the delay time is negative. It is only checked if it is not given as a tensor.
   */
  constructor(delayTime: TensorLike) {
    super()
    this.delayTime = asTensor(delayTime)
    assertNotNegative(delayTime, 'Negative delay time')
  }

  /**
   * Apply the delay block to the EPG states.
   *
   * @returns The EPG configuration states after the block and an empty list.
   */
  forward(parameters: Parameters, states: Tensor): BlockResult {
    const delayTime = unsqueezeRight(this.delayTime, Math.max(0, parameters.ndim - this.delayTime.rank))
    return [relax(states, relaxMatrix(delayTime, parameters.t1, parameters.t2)), []]
  }

  /** Duration of the block: the delay time. */
  get duration(): Tensor {
    return this.delayTime
  }
}

/**
 * `block.forward` as a `checkpoint`: differentiating a sequence then holds the graph of one block at a time instead
 * of the graphs of all time points. A block whose own tensors require gradients is applied directly.
 */
function checkpointed(block: EPGBlock, parameters: Parameters, states: Tensor): BlockResult {
  if (Object.values(block).some((value) => value instanceof Tensor && value.requiresGrad)) return block.forward(parameters, states)
  const { m0, t1, t2, relativeB1, t1Rho } = parameters
  const optional = [relativeB1, t1Rho]
  const apply = (states: Tensor, m0: Tensor, t1: Tensor, t2: Tensor, ...given: Tensor[]): Tensor[] => {
    const [relativeB1, t1Rho] = optional.map((x) => (x ? given.shift() : undefined))
    const [next, signal] = block.forward(new Parameters(m0, t1, t2, relativeB1, t1Rho), states)
    return [next, ...signal]
  }
  const [next, ...signal] = checkpoint(apply, [states, m0, t1, t2, ...optional.filter((x) => x !== undefined)])
  return [next, signal]
}

/**
 * Sequence of EPG blocks, such as preparation pulses, acquisition blocks and delays.
 *
 * Classic MRF with a single inversion pulse at the beginning followed by a train of RF pulses with different flip
 * angles as described in [MA2013] is an `InversionBlock` followed by a `FispBlock` with varying flip angles.
 *
 * A sequence is a block itself and can be nested, i.e. used as a block in another `EPGSequence`, to describe
 * acquisitions with multiple repetitions of the same blocks.
 *
 * References:
 * - [MA2013] Ma, D et al. (2013) Magnetic resonance fingerprinting. Nature 495 http://dx.doi.org/10.1038/nature11971
 */
export class EPGSequence extends EPGBlock {
  /** The blocks of the sequence in the order in which they are applied. */
  readonly blocks: EPGBlock[]

  /** @param blocks - Blocks such as RF pulses, delays and acquisitions. Empty by default. */
  constructor(blocks: readonly EPGBlock[] = []) {
    super()
    this.blocks = [...blocks]
  }

  /**
   * Add a block to the end of the sequence.
   *
   * @returns This sequence, to chain calls.
   */
  append(block: EPGBlock): this {
    this.blocks.push(block)
    return this
  }

  /**
   * Apply the blocks one after the other to the EPG states.
   *
   * @returns The EPG configuration states after the last block and the signals acquired by all blocks, in order.
   */
  forward(parameters: Parameters, states: Tensor): BlockResult {
    const signals: Tensor[] = []
    for (const block of this.blocks) {
      const [next, signal] = block instanceof EPGSequence ? block.forward(parameters, states) : checkpointed(block, parameters, states)
      states = next
      signals.push(...signal)
    }
    return [states, signals]
  }

  /** Duration of the sequence: the sum of the durations of its blocks. */
  get duration(): Tensor {
    return this.blocks.reduce((total, block) => total.add(block.duration), tensor(0))
  }
}
