/** Bloch-McConnell simulation. */
import type { SpatialDimension } from '../../data/SpatialDimension.ts'
import { Tensor, broadcastShapes, complexFrom, diagEmbed, einsum, eye, linspace, matrixExp, noGrad, sizeOf, solve, step, tensor, where } from '../../tensor/index.ts'
import type { Shape, TensorLike } from '../../tensor/index.ts'
import { unsqueezeRight, unsqueezeTensorsRight } from '../../utils/reshape.ts'
import type { SliceProfileBase } from '../../utils/sliceProfiles.ts'
import { GYROMAGNETIC_RATIO_PROTON } from '../../utils/unitConversion.ts'

const asTensor = (x: TensorLike): Tensor => tensor(x, { dtype: 'float32' })
/** Largest number of elements of the system matrices of the time points that a piecewise RF block propagates at once. */
const CHUNK_ELEMENTS = 2 ** 22

/** Base class for MT lineshape models. */
export abstract class MTSaturation {
  /** Index of the MT pool in the pool dimension. */
  readonly poolIndex: number
  /** Transverse relaxation time in seconds. */
  readonly t2: Tensor

  constructor(poolIndex: number, t2: TensorLike) {
    this.poolIndex = poolIndex
    this.t2 = asTensor(t2)
  }

  /** The same lineshape model with a different T2. */
  withT2(t2: Tensor): this {
    return Object.assign(Object.create(Object.getPrototypeOf(this)), this, { t2 })
  }

  /** Evaluate the lineshape `G(deltaOmega)` in s for the detuning `deltaOmega` in rad/s. */
  abstract call(deltaOmega: Tensor): Tensor
}

/** Lorentzian lineshape for MT saturation. */
export class LorentzianMT extends MTSaturation {
  call(deltaOmega: Tensor): Tensor {
    return this.t2.div(deltaOmega.mul(this.t2).square().add(1))
  }
}

/** Super-Lorentzian lineshape for MT saturation, integrated numerically with `samples` quadrature samples. */
export class SuperLorentzianMT extends MTSaturation {
  readonly samples: number

  constructor(poolIndex: number, t2: TensorLike, samples = 101) {
    super(poolIndex, t2)
    this.samples = samples
  }

  call(deltaOmega: Tensor): Tensor {
    const u = linspace(0, 1, this.samples)
    const denom = u.square().mul(3).sub(1).abs().clamp(1e-12)
    const t2 = this.t2.unsqueeze(-1)
    const x = deltaOmega.unsqueeze(-1).mul(t2).div(denom)
    const integrand = t2.mul(Math.sqrt(2 / Math.PI)).div(denom).mul(x.square().mul(-2).exp())
    return integrand.sum(-1).mul(Math.PI / (this.samples - 1))
  }
}

/**
 * Parameters for Bloch-McConnell simulation.
 *
 * Hyperpolarization is handled by a non-equilibrium initial state (`initialState(parameters, mz)` or
 * `ResetBlock(state)`) and an appropriate `equilibriumMagnetization`.
 */
export class Parameters {
  /** Equilibrium magnetization. Shape `(..., pools)`. */
  readonly equilibriumMagnetization: Tensor
  /** T1 relaxation time in seconds. Shape `(..., pools)`. */
  readonly t1: Tensor
  /** T2 relaxation time in seconds. Shape `(..., pools)`. */
  readonly t2: Tensor
  /** Exchange rate in 1/s. Shape `(..., pools, pools)`, element `[..., i, j]` is the rate from pool j to pool i. */
  readonly exchangeRate: Tensor
  /** Chemical shift in Hz. Shape `(..., pools)`. */
  readonly chemicalShift?: Tensor
  /** Delta B0 in rad/s. Shape `(...)` (global per voxel/batch). */
  readonly staticOffResonance?: Tensor
  /** Relative B1 scaling factor. Shape `(...)` (global per voxel/batch). */
  readonly relativeB1?: Tensor
  /** MT lineshape / saturation model of one of the pools. */
  readonly mtSaturation?: MTSaturation

  constructor(
    equilibriumMagnetization: Tensor,
    t1: Tensor,
    t2: Tensor,
    exchangeRate: Tensor,
    options: { chemicalShift?: Tensor; staticOffResonance?: Tensor; relativeB1?: Tensor; mtSaturation?: MTSaturation } = {},
  ) {
    this.equilibriumMagnetization = equilibriumMagnetization
    this.t1 = t1
    this.t2 = t2
    this.exchangeRate = exchangeRate
    this.chemicalShift = options.chemicalShift
    this.staticOffResonance = options.staticOffResonance
    this.relativeB1 = options.relativeB1
    this.mtSaturation = options.mtSaturation
  }

  /** Number of pools. */
  get nPools(): number {
    return this.equilibriumMagnetization.shape.at(-1)!
  }

  private get ndimWithoutB1(): number {
    return Math.max(
      this.equilibriumMagnetization.rank,
      this.t1.rank,
      this.t2.rank,
      this.exchangeRate.rank - 1,
      this.chemicalShift?.rank ?? 0,
      (this.staticOffResonance?.rank ?? -1) + 1,
      (this.mtSaturation?.t2.rank ?? -1) + 1,
    )
  }

  /** Broadcast number of dimensions of the parameters, including the pool dimension. */
  get ndim(): number {
    return Math.max(this.ndimWithoutB1, (this.relativeB1?.rank ?? -1) + 1)
  }

  /**
   * The parameters with a singleton isochromat dimension after the batch dimensions.
   *
   * A `relativeB1` with more dimensions than the other parameters and a last dimension of size `nIsochromats`
   * is taken to describe the individual isochromats already.
   */
  unsqueezeIsochromats(nIsochromats: number): Parameters {
    const { relativeB1: b1, mtSaturation } = this
    const hasIsochromats = b1 !== undefined && b1.rank >= this.ndimWithoutB1 && b1.shape.at(-1) === nIsochromats
    return new Parameters(this.equilibriumMagnetization.unsqueeze(-2), this.t1.unsqueeze(-2), this.t2.unsqueeze(-2), this.exchangeRate.unsqueeze(-3), {
      chemicalShift: this.chemicalShift?.unsqueeze(-2),
      staticOffResonance: this.staticOffResonance?.unsqueeze(-1),
      relativeB1: hasIsochromats ? b1 : b1?.unsqueeze(-1),
      mtSaturation: mtSaturation?.withT2(mtSaturation.t2.unsqueeze(-1)),
    })
  }
}

/** Broadcast shape of the batch dimensions of the parameters, without `relativeB1`, and of `shapes`. */
function batchShape(parameters: Parameters, ...shapes: Shape[]): number[] {
  return broadcastShapes(
    parameters.equilibriumMagnetization.shape.slice(0, -1),
    parameters.t1.shape.slice(0, -1),
    parameters.t2.shape.slice(0, -1),
    parameters.exchangeRate.shape.slice(0, -2),
    parameters.chemicalShift?.shape.slice(0, -1) ?? [],
    parameters.staticOffResonance?.shape ?? [],
    ...shapes,
  )
}

/** The affine recovery vector `c` of `dm/dt = A m + c`. Shape `(..., 3 pools)`. */
export function systemRecoveryVector(parameters: Parameters): Tensor {
  const pools = parameters.nPools
  const batch = batchShape(parameters)
  const recovery = parameters.equilibriumMagnetization.div(parameters.t1)
  return recovery.expand([...batch, pools]).pad([[2 * pools, 0]])
}

/**
 * Initial magnetization state with the longitudinal magnetization `mz` of shape `(..., pools)`, by default the
 * equilibrium magnetization. Returns `(Mx, My, Mz)` with shape `(..., isochromats=1, pools, 3)`.
 */
export function initialState(parameters: Parameters, mz?: Tensor): Tensor {
  return (mz ?? parameters.equilibriumMagnetization).unsqueeze(-1).mul(tensor([0, 0, 1])).unsqueeze(-3)
}

/**
 * Exchange generator `Q` for `dM/dt = Q M`.
 *
 * `exchangeRate` has shape `(..., pools, pools)` with element `[..., i, j]` the rate from pool j to pool i.
 */
export function exchangeGenerator(exchangeRate: Tensor): Tensor {
  return exchangeRate.sub(diagEmbed(exchangeRate.sum(-2)))
}

/** Detuning of the pools from the RF carrier in rad/s. Shape `(..., pools)`. */
function detuning(parameters: Parameters, rfFrequency: Tensor, extraOffResonance: Tensor): Tensor {
  let deltaOmega = extraOffResonance.sub(rfFrequency.mul(2 * Math.PI)).unsqueeze(-1)
  if (parameters.staticOffResonance) deltaOmega = deltaOmega.add(parameters.staticOffResonance.unsqueeze(-1))
  if (parameters.chemicalShift) deltaOmega = deltaOmega.add(parameters.chemicalShift.mul(2 * Math.PI))
  return deltaOmega.expand([...deltaOmega.shape.slice(0, -1), parameters.nPools])
}

/**
 * System matrix `(..., 3 pools, 3 pools)` with the matrix `pools` of shape `(..., pools, pools)` in the blocks of
 * the components (x, y, z) that `pattern` weights.
 */
function blocks(pattern: number[][], pools: Tensor): Tensor {
  return einsum('row column, ... i j -> ... row i column j', tensor(pattern), pools).flatten(-4, -3).flatten(-2, -1)
}

function mtPoolIndex(parameters: Parameters): number | undefined {
  const index = parameters.mtSaturation?.poolIndex
  if (index !== undefined && !(0 <= index && index < parameters.nPools)) throw new Error('mtSaturation.poolIndex out of bounds.')
  return index
}

/** The RF-amplitude independent Bloch-McConnell matrix. Shape `(..., 3 pools, 3 pools)`. */
export function systemBaseMatrix(parameters: Parameters, rfFrequency: TensorLike, extraOffResonance: TensorLike = 0): Tensor {
  const [frequency, extra] = [asTensor(rfFrequency), asTensor(extraOffResonance)]
  const pools = parameters.nPools
  const qz = exchangeGenerator(parameters.exchangeRate)
  let qxy = qz
  const mtPool = mtPoolIndex(parameters)
  if (mtPool !== undefined) {
    const coupled = Array.from({ length: pools }, (_, i) => Array.from({ length: pools }, (_, j) => Number(i !== mtPool && j !== mtPool)))
    qxy = qz.mul(tensor(coupled))
  }
  const aXX = qxy.sub(diagEmbed(parameters.t2.reciprocal()))
  const aZZ = qz.sub(diagEmbed(parameters.t1.reciprocal()))
  const aXY = diagEmbed(detuning(parameters, frequency, extra)).neg()
  const matrix = blocks([[1, 0, 0], [0, 1, 0], [0, 0, 0]], aXX)
    .add(blocks([[0, 1, 0], [-1, 0, 0], [0, 0, 0]], aXY))
    .add(blocks([[0, 0, 0], [0, 0, 0], [0, 0, 1]], aZZ))
  return matrix.expand([...batchShape(parameters, frequency.shape, extra.shape), 3 * pools, 3 * pools])
}

/** Extra off-resonance in rad/s of isochromats at `positions` in m due to gradients in T/m. Shape `(..., isochromats)`. */
export function gradientToExtraOffResonance(
  gradientZ: TensorLike | undefined,
  gradientY: TensorLike | undefined,
  gradientX: TensorLike | undefined,
  positions: SpatialDimension<Tensor | number>,
): Tensor {
  const term = (gradient: TensorLike | undefined, position: TensorLike): Tensor => asTensor(gradient ?? 0).unsqueeze(-1).mul(asTensor(position))
  return term(gradientZ, positions.z)
    .add(term(gradientY, positions.y))
    .add(term(gradientX, positions.x))
    .mul(2 * Math.PI * GYROMAGNETIC_RATIO_PROTON)
}

/** The RF-amplitude dependent contribution to the Bloch-McConnell matrix. Shape `(..., 3 pools, 3 pools)`. */
export function systemRfMatrix(
  parameters: Parameters,
  rfAmplitude: TensorLike,
  rfPhase: TensorLike,
  rfFrequency: TensorLike,
  extraOffResonance: TensorLike = 0,
): Tensor {
  let [amplitude, phase] = [asTensor(rfAmplitude), asTensor(rfPhase)]
  const [frequency, extra] = [asTensor(rfFrequency), asTensor(extraOffResonance)]
  const pools = parameters.nPools
  if (parameters.relativeB1) {
    if (parameters.relativeB1.dtype === 'complex64') phase = phase.add(parameters.relativeB1.angle())
    amplitude = amplitude.mul(parameters.relativeB1.abs())
  }
  const w1 = amplitude.mul(2 * Math.PI)
  const mtPool = mtPoolIndex(parameters)
  const eyeRf = diagEmbed(tensor(Array.from({ length: pools }, (_, i) => Number(i !== mtPool))))
  const aXZ = unsqueezeRight(w1.mul(phase.sin()).neg(), 2).mul(eyeRf)
  const aYZ = unsqueezeRight(w1.mul(phase.cos()), 2).mul(eyeRf)
  let matrix = blocks([[0, 0, 1], [0, 0, 0], [-1, 0, 0]], aXZ)
    .add(blocks([[0, 0, 0], [0, 0, 1], [0, -1, 0]], aYZ))
  if (parameters.mtSaturation && mtPool !== undefined) {
    const g = parameters.mtSaturation.call(detuning(parameters, frequency, extra).select(-1, mtPool))
    const oneHot = tensor(Array.from({ length: pools }, (_, i) => Number(i === mtPool)))
    matrix = matrix.sub(blocks([[0, 0, 0], [0, 0, 0], [0, 0, 1]], diagEmbed(w1.square().mul(g).unsqueeze(-1).mul(oneHot))))
  }
  const batch = batchShape(parameters, amplitude.shape, phase.shape, frequency.shape, extra.shape, parameters.mtSaturation?.t2.shape ?? [])
  return matrix.expand([...batch, 3 * pools, 3 * pools])
}

/**
 * The affine Bloch-McConnell system `dm/dt = A m + c`.
 *
 * `rfAmplitude` in Hz, `rfPhase` in rad, the RF carrier offset `rfFrequency` in Hz and the additional
 * `extraOffResonance` in rad/s broadcast to the batch shape `(...)`. Returns the system matrix `A` with shape
 * `(..., 3 pools, 3 pools)` and the inhomogeneity vector `c` with shape `(..., 3 pools)`.
 */
export function systemMatrix(
  parameters: Parameters,
  rfAmplitude: TensorLike,
  rfPhase: TensorLike,
  rfFrequency: TensorLike,
  extraOffResonance: TensorLike = 0,
): [matrix: Tensor, c: Tensor] {
  const base = systemBaseMatrix(parameters, rfFrequency, extraOffResonance)
  const matrix = base.add(systemRfMatrix(parameters, rfAmplitude, rfPhase, rfFrequency, extraOffResonance))
  return [matrix, systemRecoveryVector(parameters)]
}

/** Propagate the dynamics `dm/dt = A m + c` for `duration` by exact affine evolution. */
export function propagate(state: Tensor, matrix: Tensor, c: Tensor, duration: TensorLike): Tensor {
  return applyPropagationStep(state, propagationStep(matrix.unsqueeze(-3), c.unsqueeze(-2), duration))
}

/**
 * Exact affine propagation steps for the evolution of a constant system `dm/dt = A m + c` over `duration`.
 *
 * Returns `(..., n, n + 1)` for `matrix` of shape `(..., n, n)` and `c` of shape `(..., n)`: the linear step and,
 * in the last column, the offset. Where the system matrix is singular, the step is taken from the exponential of
 * the system augmented by `c`.
 */
export function propagationStep(matrix: Tensor, c: Tensor, duration: TensorLike): Tensor {
  const n = matrix.shape.at(-1)!
  const time = unsqueezeRight(asTensor(duration), matrix.rank - asTensor(duration).rank)
  const linearStep = matrixExp(matrix.mul(time))
  const rhs = linearStep.sub(eye(n)).matmul(c.unsqueeze(-1))
  // singular system matrices are replaced for the solve, so that it stays differentiable
  const regular = noGrad(() => solve(matrix, rhs).isFinite().all([-2, -1], true))
  const offset = solve(where(regular, matrix, eye(n)), rhs)
  const step = linearStep.pad([[0, 0], [0, 1]]).add(offset.pad([[0, 0], [n, 0]]))
  const augmented = matrix.pad([[0, 1], [0, 1]]).add(c.unsqueeze(-1).pad([[0, 1], [n, 0]]))
  const augmentedStep = matrixExp(augmented.mul(time)).index('...', [0, n], null)
  return where(regular, step, augmentedStep)
}

/** Apply a precomputed exact affine propagation step to a state of shape `(..., isochromats, pools, 3)`. */
export function applyPropagationStep(state: Tensor, step: Tensor): Tensor {
  const pools = state.shape.at(-2)!
  const n = 3 * pools
  const m = state.transpose(-2, -1).flatten(-2, -1)
  const next = einsum('... i j, ... j -> ... i', step.index('...', [0, n]), m).add(step.index('...', n))
  return next.unflatten(-1, [3, pools]).transpose(-2, -1)
}

/** Complex transverse readout per pool, averaged over isochromats. */
export function transverseReadout(state: Tensor): Tensor {
  return complexFrom(state.index('...', 0), state.index('...', 1)).mean(-2)
}

/** State after a block and the signals read out during the block. */
export type BlockResult = [state: Tensor, signals: Tensor[]]

/** System matrix and recovery vector without RF, computed once per run of a sequence. */
export type ZeroSystem = [matrix: Tensor, c: Tensor]

/** Base class for Bloch-McConnell blocks. */
export abstract class BMCBlock {
  /** Apply the block to `state` of shape `(..., isochromats, pools, 3)`, by default the equilibrium state. */
  call(parameters: Parameters, state?: Tensor, zeroSystem?: ZeroSystem): BlockResult {
    return this.forward(parameters, state ?? initialState(parameters), zeroSystem)
  }

  /** Apply the block. */
  abstract forward(parameters: Parameters, state: Tensor, zeroSystem?: ZeroSystem): BlockResult

  /** Duration of the block in seconds. */
  get duration(): Tensor {
    return tensor(0)
  }
}

/** Constant RF block for a duration. */
export class ConstantRFBlock extends BMCBlock {
  readonly rfAmplitude: Tensor
  readonly rfPhase: Tensor
  readonly rfFrequency: Tensor
  private readonly time: Tensor

  /** `duration` is in seconds, `rfAmplitude` in Hz, `rfPhase` in rad and `rfFrequency` in Hz. */
  constructor(duration: TensorLike, rfAmplitude: TensorLike, options: { rfPhase?: TensorLike; rfFrequency?: TensorLike } = {}) {
    super()
    this.time = asTensor(duration)
    this.rfAmplitude = asTensor(rfAmplitude)
    this.rfPhase = asTensor(options.rfPhase ?? 0)
    this.rfFrequency = asTensor(options.rfFrequency ?? 0)
  }

  override get duration(): Tensor {
    return this.time
  }

  forward(parameters: Parameters, state: Tensor): BlockResult {
    const [matrix, c] = systemMatrix(parameters, this.rfAmplitude, this.rfPhase, this.rfFrequency)
    return [propagate(state, matrix, c, this.time), []]
  }
}

/** Piecewise-constant RF block. */
export class PiecewiseRFBlock extends BMCBlock {
  readonly rfAmplitude: Tensor
  readonly rfPhase: Tensor
  readonly rfFrequency: Tensor
  readonly dt: Tensor
  readonly extraOffResonance: Tensor

  /**
   * `rfAmplitude` has shape `(time, ...)`. The phase `rfPhase` in rad, the frequency `rfFrequency` in Hz, the
   * sample duration `dt` in seconds and the additional `extraOffResonance` in rad/s have shape `(time, ...)`,
   * `(1, ...)` or are scalars.
   */
  constructor(
    rfAmplitude: TensorLike,
    options: { rfPhase?: TensorLike; rfFrequency?: TensorLike; dt?: TensorLike; extraOffResonance?: TensorLike } = {},
  ) {
    super()
    this.rfAmplitude = asTensor(rfAmplitude)
    this.rfPhase = asTensor(options.rfPhase ?? 0)
    this.rfFrequency = asTensor(options.rfFrequency ?? 0)
    this.dt = asTensor(options.dt ?? 0)
    this.extraOffResonance = asTensor(options.extraOffResonance ?? 0)
    if (this.rfAmplitude.rank < 1) throw new Error('rfAmplitude must have a leading time dimension.')
  }

  override get duration(): Tensor {
    if (this.dt.rank === 0) return this.dt.mul(this.rfAmplitude.shape[0])
    if (this.dt.shape[0] === 1) return this.dt.squeeze(0).mul(this.rfAmplitude.shape[0])
    return this.dt.sum(0)
  }

  forward(parameters: Parameters, state: Tensor): BlockResult {
    const time = this.rfAmplitude.shape[0]
    const others = { rfPhase: this.rfPhase, rfFrequency: this.rfFrequency, dt: this.dt, extraOffResonance: this.extraOffResonance }
    for (const [name, x] of Object.entries(others)) {
      if (x.rank > 0 && x.shape[0] !== 1 && x.shape[0] !== time) throw new Error(`${name} must have leading dimension 1 or match rfAmplitude.`)
    }
    const ndim = Math.max(state.rank - 2, parameters.ndim)
    const withTime = [this.rfAmplitude, ...Object.values(others).map((x) => unsqueezeRight(x, Number(x.rank === 0)))]
    const pulse = unsqueezeTensorsRight(withTime, ndim)
    const recovery = systemRecoveryVector(parameters).unsqueeze(-2)
    // The steps of a long pulse in many voxels are computed for a few time points at once and freed, because their
    // matrices together would not fit into memory.
    const perTime = sizeOf(batchShape(parameters, ...pulse.map((x) => x.shape.slice(1)))) * (3 * parameters.nPools) ** 2
    const chunk = Math.max(1, Math.floor(CHUNK_ELEMENTS / perTime))
    // `step` frees the state before each chunk: start from a handle of our own, which keeps the graph
    let current = state.reshape(state.shape)
    for (let start = 0; start < time; start += chunk) {
      current = step(current, (previous) => {
        const [rfAmplitude, rfPhase, rfFrequency, dt, extraOffResonance] = pulse.map((x) => (x.shape[0] === 1 ? x : x.narrow(0, start, Math.min(chunk, time - start))))
        // a frequency and off-resonance that are the same for all time points give one base matrix for all of them
        const base = systemBaseMatrix(parameters, rfFrequency, extraOffResonance)
        const matrices = base.add(systemRfMatrix(parameters, rfAmplitude, rfPhase, rfFrequency, extraOffResonance))
        const steps = propagationStep(matrices.unsqueeze(-3), recovery, dt)
        return steps.unbind(0).reduce(applyPropagationStep, previous)
      })
    }
    return [current, []]
  }
}

function isochromatCount(positions: SpatialDimension<Tensor>): number {
  const sizes = positions.zyx.map((axis) => axis.size)
  const nIso = Math.max(...sizes)
  if (sizes.some((size) => size !== 1 && size !== nIso)) {
    throw new Error('positions.x, positions.y and positions.z must each have length 1 or match the isochromat count.')
  }
  return nIso
}

function assertIsochromats(state: Tensor, nIso: number): void {
  if (state.shape.at(-3) !== nIso) {
    throw new Error(`Isochromat axis mismatch: state has ${state.shape.at(-3)} isochromats but positions define ${nIso}.`)
  }
}

/** Piecewise RF block with an effective image-space slice profile. */
export class SliceSelectiveRFBlock extends BMCBlock {
  readonly sliceProfile: SliceProfileBase
  readonly positions: SpatialDimension<Tensor>
  readonly nIso: number
  private readonly block: PiecewiseRFBlock

  /**
   * `rfAmplitude` has shape `(time, ...)`. `sliceProfile` is evaluated at `positions.z` to scale the excitation
   * across the isochromats at `positions` in m. The phase `rfPhase` in rad, the frequency `rfFrequency` in Hz and
   * the sample duration `dt` in seconds have shape `(time, ...)`, `(1, ...)` or are scalars.
   */
  constructor(
    rfAmplitude: TensorLike,
    sliceProfile: SliceProfileBase,
    positions: SpatialDimension<Tensor | number>,
    options: { rfPhase?: TensorLike; rfFrequency?: TensorLike; dt?: TensorLike } = {},
  ) {
    super()
    this.block = new PiecewiseRFBlock(rfAmplitude, options)
    this.sliceProfile = sliceProfile
    this.positions = positions.map(asTensor)
    this.nIso = isochromatCount(this.positions)
  }

  override get duration(): Tensor {
    return this.block.duration
  }

  forward(parameters: Parameters, state: Tensor): BlockResult {
    assertIsochromats(state, this.nIso)
    // each isochromat has its own pulse and is treated as an additional batch dimension
    const perIsochromat = parameters.unsqueezeIsochromats(this.nIso)
    const batchNdim = Math.max(perIsochromat.ndim - 1, state.rank - 2)
    // (time, ...) -> (time, ..., isochromats)
    const unsqueezeIsochromats = (x: Tensor): Tensor => (x.rank ? unsqueezeRight(x, batchNdim - x.rank).unsqueeze(-1) : x)
    const { rfAmplitude, rfPhase, rfFrequency, dt } = this.block
    const effectiveBlock = new PiecewiseRFBlock(unsqueezeIsochromats(rfAmplitude).mul(this.sliceProfile.forward(this.positions.z)), {
      rfPhase: unsqueezeIsochromats(rfPhase),
      rfFrequency: unsqueezeIsochromats(rfFrequency),
      dt: unsqueezeIsochromats(dt),
    })
    const [next, outputs] = effectiveBlock.call(perIsochromat, state.unsqueeze(-3))
    return [next.squeeze(-3), outputs]
  }
}

/** Delay without RF. */
export class DelayBlock extends BMCBlock {
  private readonly time: Tensor

  /** `duration` is in seconds. */
  constructor(duration: TensorLike) {
    super()
    this.time = asTensor(duration)
  }

  override get duration(): Tensor {
    return this.time
  }

  /** Apply the block. `zeroSystem` is the system without RF, if the caller has it already. */
  forward(parameters: Parameters, state: Tensor, zeroSystem?: ZeroSystem): BlockResult {
    const [matrix, c] = zeroSystem ?? systemMatrix(parameters, 0, 0, 0)
    return [propagate(state, matrix, c, this.time), []]
  }
}

/** Gradient-only block with position-dependent phase accrual. */
export class GradientBlock extends BMCBlock {
  readonly gradientX: Tensor
  readonly gradientY: Tensor
  readonly gradientZ: Tensor
  readonly positions: SpatialDimension<Tensor>
  readonly nIso: number
  private readonly time: Tensor

  /** `duration` is in seconds, the isochromat `positions` are in m and the gradient amplitudes in T/m. */
  constructor(
    duration: TensorLike,
    positions: SpatialDimension<Tensor | number>,
    options: { gradientX?: TensorLike; gradientY?: TensorLike; gradientZ?: TensorLike } = {},
  ) {
    super()
    this.time = asTensor(duration)
    this.gradientX = asTensor(options.gradientX ?? 0)
    this.gradientY = asTensor(options.gradientY ?? 0)
    this.gradientZ = asTensor(options.gradientZ ?? 0)
    this.positions = positions.map(asTensor)
    this.nIso = isochromatCount(this.positions)
  }

  override get duration(): Tensor {
    return this.time
  }

  forward(parameters: Parameters, state: Tensor): BlockResult {
    assertIsochromats(state, this.nIso)
    const extraOffResonance = gradientToExtraOffResonance(this.gradientZ, this.gradientY, this.gradientX, this.positions)
    const perIsochromat = parameters.unsqueezeIsochromats(this.nIso)
    const matrix = systemBaseMatrix(perIsochromat, 0, extraOffResonance)
    return [applyPropagationStep(state, propagationStep(matrix, systemRecoveryVector(perIsochromat), this.time.unsqueeze(-1))), []]
  }
}

/** Perfect spoiling with non-zero duration. */
export class SpoilBlock extends DelayBlock {
  override forward(parameters: Parameters, state: Tensor, zeroSystem?: ZeroSystem): BlockResult {
    const [relaxed, out] = super.forward(parameters, state, zeroSystem)
    return [relaxed.mul(tensor([0, 0, 1])), out]
  }
}

/** Acquisition block that emits the transverse signal of the pool `poolIndex`, by default of all pools. */
export class AcquisitionBlock extends BMCBlock {
  readonly poolIndex?: number

  constructor(poolIndex?: number) {
    super()
    this.poolIndex = poolIndex
  }

  forward(parameters: Parameters, state: Tensor): BlockResult {
    const signal = transverseReadout(state)
    if (this.poolIndex === undefined) return [state, [signal]]
    if (!(0 <= this.poolIndex && this.poolIndex < parameters.nPools)) throw new Error('poolIndex out of bounds.')
    return [state, [signal.select(-1, this.poolIndex)]]
  }
}

/** Read out the longitudinal magnetization of the pool `poolIndex`. */
export class LongitudinalReadoutBlock extends BMCBlock {
  readonly poolIndex: number

  constructor(poolIndex = 0) {
    super()
    this.poolIndex = poolIndex
  }

  forward(parameters: Parameters, state: Tensor): BlockResult {
    if (!(0 <= this.poolIndex && this.poolIndex < parameters.nPools)) throw new Error('poolIndex out of bounds.')
    return [state, [state.index('...', this.poolIndex, 2).mean(-1)]]
  }
}

/** Reset the state to equilibrium or to a given `state` of shape `(..., pools, 3)` or `(..., isochromats, pools, 3)`. */
export class ResetBlock extends BMCBlock {
  readonly state?: Tensor

  constructor(state?: Tensor) {
    super()
    this.state = state
  }

  forward(parameters: Parameters, state: Tensor): BlockResult {
    let reset = this.state ?? initialState(parameters)
    if (reset.rank === state.rank - 1) reset = reset.unsqueeze(-3)
    const batch = broadcastShapes(reset.shape.slice(0, -3), state.shape.slice(0, -3))
    return [reset.expand([...batch, state.shape.at(-3)!, ...reset.shape.slice(-2)]), []]
  }
}

/** Sequence of Bloch-McConnell blocks. */
export class BMCSequence extends BMCBlock {
  readonly blocks: BMCBlock[]

  constructor(blocks: readonly BMCBlock[] = []) {
    super()
    this.blocks = [...blocks]
  }

  /** Add a block to the end of the sequence. */
  append(block: BMCBlock): this {
    this.blocks.push(block)
    return this
  }

  override get duration(): Tensor {
    return this.blocks.reduce((total, block) => total.add(block.duration), tensor(0))
  }

  forward(parameters: Parameters, state: Tensor): BlockResult {
    let zeroSystem: ZeroSystem | undefined
    const outputs: Tensor[] = []
    for (const block of this.blocks) {
      if (block instanceof DelayBlock) zeroSystem ??= systemMatrix(parameters, 0, 0, 0)
      const [next, out] = block.call(parameters, state, block instanceof DelayBlock ? zeroSystem : undefined)
      state = next
      outputs.push(...out)
    }
    return [state, outputs]
  }
}
