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

const asTensor = (x: TensorLike): Tensor => tensor(x, { dtype: 'float32' })

/** Values of `x` if they are known on the host. Values given as tensors live on the GPU and are not validated. */
function hostValues(x: TensorLike): number[] | undefined {
  if (x instanceof Tensor) return undefined
  return (ArrayBuffer.isView(x) ? Array.from(x) : ([x] as unknown[]).flat(Infinity)) as number[]
}

function assertNotNegative(x: TensorLike, message: string): void {
  const values = hostValues(x)
  if (values?.some((v) => v < 0)) throw new Error(`${message} (${Math.min(...values)}) not allowed.`)
}

/** Tissue parameters for EPG simulation. */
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

  constructor(m0: Tensor, t1: Tensor, t2: Tensor, relativeB1?: Tensor, t1Rho?: Tensor) {
    this.m0 = m0
    this.t1 = t1
    this.t2 = t2
    this.relativeB1 = relativeB1
    this.t1Rho = t1Rho
  }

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
 * Rotation matrix describing the mixing of the EPG configuration states due to an RF pulse.
 *
 * `flipAngle` and `phase` are in rad and broadcast with `relativeB1`, which scales the flip angle and shifts the
 * phase. Returns shape `(..., 3, 3)`.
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
 * `state` has shape `(..., 3 (f_plus, f_minus, z), n)` and `matrix` shape `(..., 3, 3)`.
 */
export const rf = (state: Tensor, matrix: Tensor): Tensor => matrix.matmul(state)

const EXTRA = META_INPUTS + MAX_RANK + 1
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

/** Shift of the transverse states by one dephasing order (`adjoint = false`) or its adjoint. */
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
 * `state` has shape `(..., 3 (f_plus, f_minus, z), n)` with `n > 1` configuration states.
 */
export const gradientDephasing = (state: Tensor): Tensor => shift(state, false)

/** Relaxation factors `(e2, e2, e1)` of the states for the duration `relaxationTime`. Shape `(..., 3)`. */
export function relaxMatrix(relaxationTime: Tensor | number, t1: Tensor, t2: Tensor): Tensor {
  const [r1, r2] = broadcastTensors(t1, t2)
  return asTensor(relaxationTime).unsqueeze(-1).neg().div(stack([r2, r2, r1], -1)).exp()
}

/**
 * Propagate EPG states through a period of relaxation and, with `t1Recovery`, recovery.
 *
 * `states` has shape `(..., 3 (f_plus, f_minus, z), n)` and `relaxationMatrix` shape `(..., 3)`.
 */
export function relax(states: Tensor, relaxationMatrix: Tensor, t1Recovery = true): Tensor {
  const relaxed = states.mul(relaxationMatrix.unsqueeze(-1))
  if (!t1Recovery) return relaxed
  // the longitudinal state of order zero recovers towards equilibrium
  const recovery = sub(1, relaxationMatrix.index('...', 2, 'new', 'new'))
  return relaxed.add(padNd(recovery, [[2, 0], [0, states.shape.at(-1)! - 1]]))
}

/** The acquired signal of the EPG state. */
export const acquisition = (state: Tensor, m0: Tensor): Tensor => m0.mul(state.index('...', 0, 0))

/**
 * Initial EPG states in equilibrium `(0, 0, 1)`.
 *
 * `shape` should match the shape of the parameters. Returns shape `(*shape, 3 (f_plus, f_minus, z), nStates)`.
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

/** Base class for EPG blocks. */
export abstract class EPGBlock {
  /**
   * Apply the block.
   *
   * `states` are the EPG configuration states or their number. For a number, the equilibrium state `(0, 0, 1)` is
   * used. More states increase the accuracy of the simulation and the computational cost.
   */
  call(parameters: Parameters, states: Tensor | number = 20): BlockResult {
    if (typeof states === 'number') return this.forward(parameters, initialState(parameters.shape, states))
    return this.forward(parameters, states)
  }

  /** Apply the block to the states of shape `(..., 3, n)`. */
  abstract forward(parameters: Parameters, states: Tensor): BlockResult

  /** Duration of the block. */
  abstract get duration(): Tensor
}

/** RF pulse block. */
export class RFBlock extends EPGBlock {
  readonly flipAngle: Tensor
  readonly phase: Tensor

  /** `flipAngle` and initial rf `phase` are in rad. */
  constructor(flipAngle: TensorLike, phase: TensorLike) {
    super()
    this.flipAngle = asTensor(flipAngle)
    this.phase = asTensor(phase)
  }

  forward(parameters: Parameters, states: Tensor): BlockResult {
    return [rf(states, rfMatrix(this.flipAngle, this.phase, parameters.relativeB1)), []]
  }

  get duration(): Tensor {
    return tensor(0)
  }
}

/** Acquisition block. Leaves the states unchanged and returns the acquired signal. */
export class AcquisitionBlock extends EPGBlock {
  forward(parameters: Parameters, states: Tensor): BlockResult {
    return [states, [acquisition(states, parameters.m0)]]
  }

  get duration(): Tensor {
    return tensor(0)
  }
}

/** Gradient dephasing block. */
export class GradientDephasingBlock extends EPGBlock {
  forward(_parameters: Parameters, states: Tensor): BlockResult {
    return [gradientDephasing(states), []]
  }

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
  readonly flipAngles: Tensor
  readonly rfPhases: Tensor
  readonly te: Tensor
  readonly tr: Tensor

  /**
   * `flipAngles` and `rfPhases` of the RF pulses are in rad, `te` is the echo time and `tr` the repetition time.
   * All broadcast to shape `(time, ...)`.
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

  get duration(): Tensor {
    if (this.tr.rank === 0) return this.tr
    return this.tr.sum(0)
  }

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
  readonly refocusingFlipAngles: Tensor
  readonly refocusingRfPhases: Tensor
  readonly te: Tensor

  /** `refocusingFlipAngles` and `refocusingRfPhases` are in rad and broadcast to `(time, ...)`, `te` is the echo time. */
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

  get duration(): Tensor {
    return this.te.mul(this.refocusingFlipAngles.shape[0] ?? 1)
  }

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
 * The inversion pulse is assumed to be B1 insensitive.
 */
export class InversionBlock extends EPGBlock {
  readonly inversionTime: Tensor

  constructor(inversionTime: TensorLike) {
    super()
    this.inversionTime = asTensor(inversionTime)
    assertNotNegative(inversionTime, 'Negative inversion time')
  }

  forward(parameters: Parameters, states: Tensor): BlockResult {
    const inverted = rf(states, rfMatrix(Math.PI, 0))
    return [relax(inverted, relaxMatrix(this.inversionTime, parameters.t1, parameters.t2)), []]
  }

  get duration(): Tensor {
    return this.inversionTime
  }
}

/**
 * T2 preparation block.
 *
 * Consists of a 90° pulse, relaxation during TE/2, 180° pulse, relaxation during TE/2 and a -90° pulse.
 * The pulses are assumed to be B1 insensitive.
 */
export class T2PrepBlock extends EPGBlock {
  readonly te: Tensor

  /** `te` is the echo time of the preparation. */
  constructor(te: TensorLike) {
    super()
    this.te = asTensor(te)
    assertNotNegative(te, 'Negative echo time')
  }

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

  get duration(): Tensor {
    return this.te
  }
}

/**
 * T1 rho preparation block.
 *
 * Consists of a 90° pulse, then T1 rho relaxation during a spin-lock pulse followed by a -90° pulse.
 * The pulses are assumed to be B1 insensitive. Without `t1Rho` in the parameters the states are unchanged.
 */
export class T1RhoPrepBlock extends EPGBlock {
  readonly spinLockDuration: Tensor

  constructor(spinLockDuration: TensorLike) {
    super()
    this.spinLockDuration = asTensor(spinLockDuration)
  }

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

  get duration(): Tensor {
    return this.spinLockDuration
  }
}

/** Delay block. */
export class DelayBlock extends EPGBlock {
  readonly delayTime: Tensor

  constructor(delayTime: TensorLike) {
    super()
    this.delayTime = asTensor(delayTime)
    assertNotNegative(delayTime, 'Negative delay time')
  }

  forward(parameters: Parameters, states: Tensor): BlockResult {
    const delayTime = unsqueezeRight(this.delayTime, Math.max(0, parameters.ndim - this.delayTime.rank))
    return [relax(states, relaxMatrix(delayTime, parameters.t1, parameters.t2)), []]
  }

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
 * Classic MRF with a single inversion pulse followed by a train of RF pulses with different flip angles
 * (Ma et al., Nature 495, 2013) is an `InversionBlock` followed by a `FispBlock` with varying flip angles.
 * A sequence is a block itself and can be nested to describe repetitions of the same blocks.
 */
export class EPGSequence extends EPGBlock {
  readonly blocks: EPGBlock[]

  constructor(blocks: readonly EPGBlock[] = []) {
    super()
    this.blocks = [...blocks]
  }

  /** Add a block to the end of the sequence. */
  append(block: EPGBlock): this {
    this.blocks.push(block)
    return this
  }

  forward(parameters: Parameters, states: Tensor): BlockResult {
    const signals: Tensor[] = []
    for (const block of this.blocks) {
      const [next, signal] = block instanceof EPGSequence ? block.forward(parameters, states) : checkpointed(block, parameters, states)
      states = next
      signals.push(...signal)
    }
    return [states, signals]
  }

  get duration(): Tensor {
    return this.blocks.reduce((total, block) => total.add(block.duration), tensor(0))
  }
}
