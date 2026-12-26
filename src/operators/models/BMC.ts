/** Bloch-McConnell simulation. */
import type { SpatialDimension } from '../../data/SpatialDimension.ts'
import { Tensor, broadcastShapes, complexFrom, diagEmbed, einsum, eye, linspace, matrixExp, noGrad, sizeOf, solve, step, tensor, where } from '../../tensor/index.ts'
import type { Shape, TensorLike } from '../../tensor/index.ts'
import { unsqueezeRight, unsqueezeTensorsRight } from '../../utils/reshape.ts'
import type { SliceProfileBase } from '../../utils/sliceProfiles.ts'
import { GYROMAGNETIC_RATIO_PROTON } from '../../utils/unitConversion.ts'

/** Convert a number, array or tensor to a float32 tensor. */
const asTensor = (x: TensorLike): Tensor => tensor(x, { dtype: 'float32' })
/** Largest number of elements of the system matrices of the time points that a piecewise RF block propagates at once. */
const CHUNK_ELEMENTS = 2 ** 22

/**
 * Base class for MT lineshape models.
 *
 * A lineshape describes the saturation of a pool without transverse magnetization by RF at a detuning from its
 * resonance: the longitudinal magnetization of the pool decays with the rate `w1^2 G(deltaOmega)`, where `w1` is the RF
 * amplitude in rad/s.
 */
export abstract class MTSaturation {
  /** Index of the MT pool in the pool dimension. */
  readonly poolIndex: number
  /** Transverse relaxation time in seconds. */
  readonly t2: Tensor

  /**
   * @param poolIndex - Index of the MT pool in the pool dimension.
   * @param t2 - Transverse relaxation time of the MT pool in s, with shape `(...)`.
   */
  constructor(poolIndex: number, t2: TensorLike) {
    this.poolIndex = poolIndex
    this.t2 = asTensor(t2)
  }

  /**
   * The same lineshape model with a different T2.
   *
   * @param t2 - Transverse relaxation time in s.
   * @returns A copy of this model with `t2` replaced.
   */
  withT2(t2: Tensor): this {
    return Object.assign(Object.create(Object.getPrototypeOf(this)), this, { t2 })
  }

  /**
   * Evaluate the lineshape `G(deltaOmega)`.
   *
   * @param deltaOmega - Detuning in rad/s.
   * @returns The lineshape value in s.
   */
  abstract call(deltaOmega: Tensor): Tensor
}

/** Lorentzian lineshape for MT saturation: `G(deltaOmega) = t2 / (1 + (deltaOmega t2)^2)`. */
export class LorentzianMT extends MTSaturation {
  /**
   * Evaluate the Lorentzian lineshape.
   *
   * @param deltaOmega - Detuning in rad/s.
   * @returns The lineshape value in s, with the broadcast shape of `deltaOmega` and `t2`.
   */
  call(deltaOmega: Tensor): Tensor {
    return this.t2.div(deltaOmega.mul(this.t2).square().add(1))
  }
}

/**
 * Super-Lorentzian lineshape for MT saturation.
 *
 * The lineshape is a superposition of Gaussian lines with the widths `|3 u^2 - 1| / t2` for the orientations `u` in
 * `[0, 1]`. The integral over `u` is evaluated numerically.
 */
export class SuperLorentzianMT extends MTSaturation {
  /** Number of quadrature samples of the orientation `u`. */
  readonly samples: number

  /**
   * @param poolIndex - Index of the MT pool in the pool dimension.
   * @param t2 - Transverse relaxation time of the MT pool in s, with shape `(...)`.
   * @param samples - Number of quadrature samples, 101 by default.
   */
  constructor(poolIndex: number, t2: TensorLike, samples = 101) {
    super(poolIndex, t2)
    this.samples = samples
  }

  /**
   * Evaluate the super-Lorentzian lineshape.
   *
   * Computes `pi du sum_u sqrt(2 / pi) t2 / d(u) exp(-2 (deltaOmega t2 / d(u))^2)` with
   * `d(u) = max(|3 u^2 - 1|, 1e-12)` for `samples` equally spaced `u` in `[0, 1]` with the spacing `du`.
   *
   * @param deltaOmega - Detuning in rad/s.
   * @returns The lineshape value in s, with the broadcast shape of `deltaOmega` and `t2`.
   */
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
 * Parameters of the pools have the shape `(..., pools)`, parameters of a voxel the shape `(...)`. The batch dimensions
 * `(...)` broadcast with each other.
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

  /**
   * @param equilibriumMagnetization - Equilibrium magnetization, with shape `(..., pools)`.
   * @param t1 - T1 relaxation time in s, with shape `(..., pools)`.
   * @param t2 - T2 relaxation time in s, with shape `(..., pools)`.
   * @param exchangeRate - Exchange rate in 1/s, with shape `(..., pools, pools)`. Element `[..., i, j]` is the rate
   *   from pool j to pool i.
   * @param options.chemicalShift - Chemical shift in Hz, with shape `(..., pools)`. Without it 0.
   * @param options.staticOffResonance - Delta B0 in rad/s, with shape `(...)`. Without it 0.
   * @param options.relativeB1 - Relative B1 scaling factor, with shape `(...)`. Its magnitude scales the RF amplitude;
   *   if it is complex, its angle is added to the RF phase. Without it 1.
   * @param options.mtSaturation - MT lineshape model of one of the pools. This pool has no transverse magnetization: it
   *   is not coupled to RF and does not exchange transverse magnetization, and it is saturated by RF according to the
   *   lineshape.
   */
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

  /** Broadcast number of dimensions of the parameters other than `relativeB1`, including the pool dimension. */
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
   * A `relativeB1` with more dimensions than the other parameters and a last dimension of size `nIsochromats` is taken
   * to describe the individual isochromats already.
   *
   * @param nIsochromats - Number of isochromats.
   * @returns Parameters of the pools with shape `(..., 1, pools)` and parameters of a voxel with shape `(..., 1)`.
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

/**
 * Build the affine recovery vector `c` of `dm/dt = A m + c`.
 *
 * Its entries are 0 for the transverse components and `equilibriumMagnetization / t1` for the longitudinal component of
 * each pool.
 *
 * @returns The vector with shape `(..., 3 pools)`, ordered as the x, y and z components of all pools.
 */
export function systemRecoveryVector(parameters: Parameters): Tensor {
  const pools = parameters.nPools
  const batch = batchShape(parameters)
  const recovery = parameters.equilibriumMagnetization.div(parameters.t1)
  return recovery.expand([...batch, pools]).pad([[2 * pools, 0]])
}

/**
 * Create an initial magnetization state without transverse magnetization.
 *
 * @param parameters - Simulation parameters.
 * @param mz - Initial longitudinal magnetization with shape `(..., pools)`. By default the equilibrium magnetization.
 * @returns The state `(Mx, My, Mz)` with shape `(..., isochromats=1, pools, 3)`.
 */
export function initialState(parameters: Parameters, mz?: Tensor): Tensor {
  return (mz ?? parameters.equilibriumMagnetization).unsqueeze(-1).mul(tensor([0, 0, 1])).unsqueeze(-3)
}

/**
 * Construct the exchange generator `Q` for `dM/dt = Q M`.
 *
 * `Q` is the exchange rate with the sum of each of its columns subtracted from the diagonal, so that exchange conserves
 * the total magnetization.
 *
 * @param exchangeRate - Exchange rate with shape `(..., pools, pools)`. Element `[..., i, j]` is the rate from pool j
 *   to pool i.
 * @returns The generator with shape `(..., pools, pools)`.
 */
export function exchangeGenerator(exchangeRate: Tensor): Tensor {
  return exchangeRate.sub(diagEmbed(exchangeRate.sum(-2)))
}

/**
 * Detuning of the pools from the RF carrier in rad/s:
 * `extraOffResonance - 2 pi rfFrequency + staticOffResonance + 2 pi chemicalShift`. Shape `(..., pools)`.
 */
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

/** Index of the MT pool, if there is one. Throws if it is out of bounds. */
function mtPoolIndex(parameters: Parameters): number | undefined {
  const index = parameters.mtSaturation?.poolIndex
  if (index !== undefined && !(0 <= index && index < parameters.nPools)) throw new Error('mtSaturation.poolIndex out of bounds.')
  return index
}

/**
 * Build the RF-amplitude independent Bloch-McConnell matrix.
 *
 * Contains the relaxation with `1 / t2` and `1 / t1`, the exchange between the pools and the precession with the
 * detuning of the pools from the RF carrier. The transverse magnetization of an MT pool does not take part in the
 * exchange.
 *
 * @param parameters - Simulation parameters.
 * @param rfFrequency - RF carrier offset in Hz, with shape `(...)`.
 * @param extraOffResonance - Additional off-resonance in rad/s, with shape `(...)`. 0 by default.
 * @returns The matrix with shape `(..., 3 pools, 3 pools)`, acting on the x, y and z components of all pools.
 */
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

/**
 * Convert gradients and isochromat positions to the extra off-resonance `2 pi gamma (Gz z + Gy y + Gx x)`, with the
 * gyromagnetic ratio `gamma` of the proton.
 *
 * @param gradientZ - Gradient amplitude along z in T/m, with shape `(...)`. Without it 0.
 * @param gradientY - Gradient amplitude along y in T/m, with shape `(...)`. Without it 0.
 * @param gradientX - Gradient amplitude along x in T/m, with shape `(...)`. Without it 0.
 * @param positions - Isochromat positions in m, each with shape `(isochromats,)` or a single value.
 * @returns The off-resonance in rad/s with shape `(..., isochromats)`.
 */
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

/**
 * Build the RF-amplitude dependent contribution to the Bloch-McConnell matrix.
 *
 * Rotates the magnetization of all pools but the MT pool about the axis `(cos(rfPhase), sin(rfPhase), 0)` with the
 * angular frequency `2 pi rfAmplitude`. The amplitude is scaled by the magnitude of `relativeB1`, and the angle of a
 * complex `relativeB1` is added to the phase. The longitudinal magnetization of the MT pool decays with the rate
 * `(2 pi rfAmplitude)^2 G(deltaOmega)` given by the lineshape at the detuning of the pool.
 *
 * @param parameters - Simulation parameters.
 * @param rfAmplitude - RF amplitude in Hz, with shape `(...)`.
 * @param rfPhase - RF phase in rad, with shape `(...)`.
 * @param rfFrequency - RF carrier offset in Hz, with shape `(...)`.
 * @param extraOffResonance - Additional off-resonance in rad/s, with shape `(...)`. 0 by default.
 * @returns The matrix with shape `(..., 3 pools, 3 pools)`.
 */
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
 * Build the affine Bloch-McConnell system `dm/dt = A m + c`.
 *
 * @param parameters - Simulation parameters.
 * @param rfAmplitude - RF amplitude in Hz, broadcastable to the batch shape `(...)`.
 * @param rfPhase - RF phase in rad, broadcastable to the batch shape `(...)`.
 * @param rfFrequency - RF carrier offset in Hz, broadcastable to the batch shape `(...)`.
 * @param extraOffResonance - Additional off-resonance in rad/s, broadcastable to the batch shape `(...)`. 0 by default.
 * @returns The system matrix `A` with shape `(..., 3 pools, 3 pools)` and the inhomogeneity vector `c` with shape
 *   `(..., 3 pools)`.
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

/**
 * Propagate the dynamics `dm/dt = A m + c` for `duration` by exact affine evolution.
 *
 * @param state - State with shape `(..., isochromats, pools, 3)`.
 * @param matrix - System matrix `A` with shape `(..., 3 pools, 3 pools)`, the same for all isochromats.
 * @param c - Inhomogeneity vector `c` with shape `(..., 3 pools)`.
 * @param duration - Duration in s, with shape `(...)`.
 * @returns The state after `duration`, with shape `(..., isochromats, pools, 3)`.
 */
export function propagate(state: Tensor, matrix: Tensor, c: Tensor, duration: TensorLike): Tensor {
  return applyPropagationStep(state, propagationStep(matrix.unsqueeze(-3), c.unsqueeze(-2), duration))
}

/**
 * Build exact affine propagation steps for the evolution of a constant system `dm/dt = A m + c` over `duration`.
 *
 * The state after the step is `exp(A t) m + A^-1 (exp(A t) - 1) c`. Where the system matrix is singular, the step is
 * taken from the exponential of the system augmented by `c`.
 *
 * @param matrix - System matrix `A` with shape `(..., n, n)`.
 * @param c - Inhomogeneity vector `c` with shape `(..., n)`.
 * @param duration - Duration in s. Its dimensions are aligned from the left with those of `matrix`.
 * @returns The steps with shape `(..., n, n + 1)`: the linear step and, in the last column, the offset.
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

/**
 * Apply a precomputed exact affine propagation step to a state.
 *
 * @param state - State with shape `(..., isochromats, pools, 3)`.
 * @param step - Step as returned by `propagationStep`, with shape `(..., isochromats, 3 pools, 3 pools + 1)` or
 *   broadcastable to it.
 * @returns The state after the step, with shape `(..., isochromats, pools, 3)`.
 */
export function applyPropagationStep(state: Tensor, step: Tensor): Tensor {
  const pools = state.shape.at(-2)!
  const n = 3 * pools
  const m = state.transpose(-2, -1).flatten(-2, -1)
  const next = einsum('... i j, ... j -> ... i', step.index('...', [0, n]), m).add(step.index('...', n))
  return next.unflatten(-1, [3, pools]).transpose(-2, -1)
}

/**
 * Complex transverse readout `Mx + i My` per pool, averaged over isochromats.
 *
 * @param state - State with shape `(..., isochromats, pools, 3)`.
 * @returns The signal with shape `(..., pools)`.
 */
export function transverseReadout(state: Tensor): Tensor {
  return complexFrom(state.index('...', 0), state.index('...', 1)).mean(-2)
}

/** State after a block and the signals read out during the block. */
export type BlockResult = [state: Tensor, signals: Tensor[]]

/** System matrix and recovery vector without RF, computed once per run of a sequence. */
export type ZeroSystem = [matrix: Tensor, c: Tensor]

/**
 * Base class for Bloch-McConnell blocks.
 *
 * A block maps simulation parameters and a magnetization state `(Mx, My, Mz)` of shape `(..., isochromats, pools, 3)`
 * to the state after the block and the list of signals read out during the block.
 */
export abstract class BMCBlock {
  /**
   * Apply the block.
   *
   * @param parameters - Simulation parameters.
   * @param state - State with shape `(..., isochromats, pools, 3)`. By default the equilibrium state with one
   *   isochromat.
   * @param zeroSystem - System matrix and recovery vector without RF, if the caller has them already.
   * @returns The state after the block and the signals read out during the block.
   */
  call(parameters: Parameters, state?: Tensor, zeroSystem?: ZeroSystem): BlockResult {
    return this.forward(parameters, state ?? initialState(parameters), zeroSystem)
  }

  /**
   * Apply the block.
   *
   * @param parameters - Simulation parameters.
   * @param state - State with shape `(..., isochromats, pools, 3)`.
   * @param zeroSystem - System matrix and recovery vector without RF, if the caller has them already.
   * @returns The state after the block and the signals read out during the block.
   */
  abstract forward(parameters: Parameters, state: Tensor, zeroSystem?: ZeroSystem): BlockResult

  /** Duration of the block in seconds. 0 unless a block overrides it. */
  get duration(): Tensor {
    return tensor(0)
  }
}

/** Constant RF block: an RF pulse with constant amplitude, phase and frequency for a duration. */
export class ConstantRFBlock extends BMCBlock {
  /** RF amplitude in Hz. */
  readonly rfAmplitude: Tensor
  /** RF phase in rad. */
  readonly rfPhase: Tensor
  /** RF carrier offset in Hz. */
  readonly rfFrequency: Tensor
  /** Duration in seconds. */
  private readonly time: Tensor

  /**
   * @param duration - Duration in seconds.
   * @param rfAmplitude - RF amplitude in Hz.
   * @param options.rfPhase - RF phase in rad. 0 by default.
   * @param options.rfFrequency - RF frequency in Hz. 0 by default.
   */
  constructor(duration: TensorLike, rfAmplitude: TensorLike, options: { rfPhase?: TensorLike; rfFrequency?: TensorLike } = {}) {
    super()
    this.time = asTensor(duration)
    this.rfAmplitude = asTensor(rfAmplitude)
    this.rfPhase = asTensor(options.rfPhase ?? 0)
    this.rfFrequency = asTensor(options.rfFrequency ?? 0)
  }

  /** Duration of the block in seconds. */
  override get duration(): Tensor {
    return this.time
  }

  /**
   * Propagate the state through the pulse.
   *
   * @returns The state after the pulse, with shape `(..., isochromats, pools, 3)`, and an empty list.
   */
  forward(parameters: Parameters, state: Tensor): BlockResult {
    const [matrix, c] = systemMatrix(parameters, this.rfAmplitude, this.rfPhase, this.rfFrequency)
    return [propagate(state, matrix, c, this.time), []]
  }
}

/** Piecewise-constant RF block: an RF pulse given by its samples, each constant for the sample duration. */
export class PiecewiseRFBlock extends BMCBlock {
  /** RF amplitude in Hz, with shape `(time, ...)`. */
  readonly rfAmplitude: Tensor
  /** RF phase in rad. */
  readonly rfPhase: Tensor
  /** RF carrier offset in Hz. */
  readonly rfFrequency: Tensor
  /** Sample duration in seconds. */
  readonly dt: Tensor
  /** Additional off-resonance in rad/s. */
  readonly extraOffResonance: Tensor

  /**
   * The dimensions after `time` are aligned from the left with the batch dimensions of the parameters.
   *
   * @param rfAmplitude - RF amplitude in Hz, with shape `(time, ...)`.
   * @param options.rfPhase - RF phase in rad, with shape `(time, ...)`, `(1, ...)` or scalar. 0 by default.
   * @param options.rfFrequency - RF frequency in Hz, with shape `(time, ...)`, `(1, ...)` or scalar. 0 by default.
   * @param options.dt - Sample duration in seconds, with shape `(time, ...)`, `(1, ...)` or scalar. 0 by default.
   * @param options.extraOffResonance - Additional off-resonance in rad/s, with shape `(time, ...)`, `(1, ...)` or
   *   scalar. 0 by default.
   * @throws If `rfAmplitude` has no time dimension.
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

  /** Duration of the block in seconds: the sum of the sample durations over the time dimension. */
  override get duration(): Tensor {
    if (this.dt.rank === 0) return this.dt.mul(this.rfAmplitude.shape[0])
    if (this.dt.shape[0] === 1) return this.dt.squeeze(0).mul(this.rfAmplitude.shape[0])
    return this.dt.sum(0)
  }

  /**
   * Propagate the state through the samples of the pulse, one after the other.
   *
   * @returns The state after the pulse, with shape `(..., isochromats, pools, 3)`, and an empty list.
   * @throws If the first dimension of `rfPhase`, `rfFrequency`, `dt` or `extraOffResonance` is neither 1 nor the number
   *   of samples.
   */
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

/** Number of isochromats that `positions` define. Throws unless each axis has one value or one per isochromat. */
function isochromatCount(positions: SpatialDimension<Tensor>): number {
  const sizes = positions.zyx.map((axis) => axis.size)
  const nIso = Math.max(...sizes)
  if (sizes.some((size) => size !== 1 && size !== nIso)) {
    throw new Error('positions.x, positions.y and positions.z must each have length 1 or match the isochromat count.')
  }
  return nIso
}

/** Throw if the isochromat dimension of `state` does not have the size `nIso`. */
function assertIsochromats(state: Tensor, nIso: number): void {
  if (state.shape.at(-3) !== nIso) {
    throw new Error(`Isochromat axis mismatch: state has ${state.shape.at(-3)} isochromats but positions define ${nIso}.`)
  }
}

/**
 * Piecewise RF block with an effective image-space slice profile.
 *
 * Each isochromat sees the RF amplitude scaled by the slice profile at its z position.
 */
export class SliceSelectiveRFBlock extends BMCBlock {
  /** Slice profile that scales the excitation across the isochromats. */
  readonly sliceProfile: SliceProfileBase
  /** Isochromat positions in m. */
  readonly positions: SpatialDimension<Tensor>
  /** Number of isochromats. */
  readonly nIso: number
  /** The pulse without slice profile. */
  private readonly block: PiecewiseRFBlock

  /**
   * @param rfAmplitude - RF amplitude in Hz, with shape `(time, ...)`.
   * @param sliceProfile - Slice profile, evaluated at `positions.z` to scale the excitation across the isochromats.
   * @param positions - Isochromat positions in m for `(z, y, x)`, each with one value or one per isochromat.
   * @param options.rfPhase - RF phase in rad, with shape `(time, ...)`, `(1, ...)` or scalar. 0 by default.
   * @param options.rfFrequency - RF frequency in Hz, with shape `(time, ...)`, `(1, ...)` or scalar. 0 by default.
   * @param options.dt - Sample duration in seconds, with shape `(time, ...)`, `(1, ...)` or scalar. 0 by default.
   * @throws If `rfAmplitude` has no time dimension or the numbers of positions along the axes do not match.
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

  /** Duration of the block in seconds: the sum of the sample durations over the time dimension. */
  override get duration(): Tensor {
    return this.block.duration
  }

  /**
   * Propagate each isochromat through the pulse scaled by the slice profile at its position.
   *
   * @returns The state after the pulse, with shape `(..., isochromats, pools, 3)`, and an empty list.
   * @throws If the number of isochromats of `state` differs from the number of positions.
   */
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

/** Delay without RF: relaxation, exchange and precession for a duration. */
export class DelayBlock extends BMCBlock {
  /** Duration in seconds. */
  private readonly time: Tensor

  /** @param duration - Duration in seconds. */
  constructor(duration: TensorLike) {
    super()
    this.time = asTensor(duration)
  }

  /** Duration of the block in seconds. */
  override get duration(): Tensor {
    return this.time
  }

  /**
   * Propagate the state through the delay.
   *
   * @param parameters - Simulation parameters.
   * @param state - State with shape `(..., isochromats, pools, 3)`.
   * @param zeroSystem - The system without RF, if the caller has it already.
   * @returns The state after the delay, with shape `(..., isochromats, pools, 3)`, and an empty list.
   */
  forward(parameters: Parameters, state: Tensor, zeroSystem?: ZeroSystem): BlockResult {
    const [matrix, c] = zeroSystem ?? systemMatrix(parameters, 0, 0, 0)
    return [propagate(state, matrix, c, this.time), []]
  }
}

/**
 * Gradient-only block with position-dependent phase accrual.
 *
 * During the block each isochromat precesses with the additional off-resonance that the gradients cause at its
 * position, while relaxation and exchange continue.
 */
export class GradientBlock extends BMCBlock {
  /** Gradient amplitude along x in T/m. */
  readonly gradientX: Tensor
  /** Gradient amplitude along y in T/m. */
  readonly gradientY: Tensor
  /** Gradient amplitude along z in T/m. */
  readonly gradientZ: Tensor
  /** Isochromat positions in m. */
  readonly positions: SpatialDimension<Tensor>
  /** Number of isochromats. */
  readonly nIso: number
  /** Duration in seconds. */
  private readonly time: Tensor

  /**
   * @param duration - Duration in seconds.
   * @param positions - Isochromat positions in m for `(z, y, x)`, each with one value or one per isochromat.
   * @param options.gradientX - Gradient amplitude along x in T/m. 0 by default.
   * @param options.gradientY - Gradient amplitude along y in T/m. 0 by default.
   * @param options.gradientZ - Gradient amplitude along z in T/m. 0 by default.
   * @throws If the numbers of positions along the axes do not match.
   */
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

  /** Duration of the block in seconds. */
  override get duration(): Tensor {
    return this.time
  }

  /**
   * Propagate each isochromat through the gradient.
   *
   * @returns The state after the block, with shape `(..., isochromats, pools, 3)`, and an empty list.
   * @throws If the number of isochromats of `state` differs from the number of positions.
   */
  forward(parameters: Parameters, state: Tensor): BlockResult {
    assertIsochromats(state, this.nIso)
    const extraOffResonance = gradientToExtraOffResonance(this.gradientZ, this.gradientY, this.gradientX, this.positions)
    const perIsochromat = parameters.unsqueezeIsochromats(this.nIso)
    const matrix = systemBaseMatrix(perIsochromat, 0, extraOffResonance)
    return [applyPropagationStep(state, propagationStep(matrix, systemRecoveryVector(perIsochromat), this.time.unsqueeze(-1))), []]
  }
}

/** Perfect spoiling with non-zero duration: a delay after which the transverse magnetization is set to 0. */
export class SpoilBlock extends DelayBlock {
  /**
   * Propagate the state through the delay and remove its transverse magnetization.
   *
   * @param parameters - Simulation parameters.
   * @param state - State with shape `(..., isochromats, pools, 3)`.
   * @param zeroSystem - The system without RF, if the caller has it already.
   * @returns The spoiled state, with shape `(..., isochromats, pools, 3)`, and an empty list.
   */
  override forward(parameters: Parameters, state: Tensor, zeroSystem?: ZeroSystem): BlockResult {
    const [relaxed, out] = super.forward(parameters, state, zeroSystem)
    return [relaxed.mul(tensor([0, 0, 1])), out]
  }
}

/** Acquisition block that emits the complex transverse signal, averaged over the isochromats. */
export class AcquisitionBlock extends BMCBlock {
  /** Index of the pool that is read out. Without it all pools are read out. */
  readonly poolIndex?: number

  /** @param poolIndex - Pool index to read out. Without it the transverse signal of all pools is emitted. */
  constructor(poolIndex?: number) {
    super()
    this.poolIndex = poolIndex
  }

  /**
   * Read out the transverse magnetization.
   *
   * @returns The unchanged state and a list with the signal, of shape `(...)` for a single pool and `(..., pools)` for
   *   all pools.
   * @throws If `poolIndex` is out of bounds.
   */
  forward(parameters: Parameters, state: Tensor): BlockResult {
    const signal = transverseReadout(state)
    if (this.poolIndex === undefined) return [state, [signal]]
    if (!(0 <= this.poolIndex && this.poolIndex < parameters.nPools)) throw new Error('poolIndex out of bounds.')
    return [state, [signal.select(-1, this.poolIndex)]]
  }
}

/** Read out the longitudinal magnetization of a selected pool, averaged over the isochromats. */
export class LongitudinalReadoutBlock extends BMCBlock {
  /** Index of the pool that is read out. */
  readonly poolIndex: number

  /** @param poolIndex - Pool index to read out. 0 by default. */
  constructor(poolIndex = 0) {
    super()
    this.poolIndex = poolIndex
  }

  /**
   * Read out the longitudinal magnetization.
   *
   * @returns The unchanged state and a list with the signal of shape `(...)`.
   * @throws If `poolIndex` is out of bounds.
   */
  forward(parameters: Parameters, state: Tensor): BlockResult {
    if (!(0 <= this.poolIndex && this.poolIndex < parameters.nPools)) throw new Error('poolIndex out of bounds.')
    return [state, [state.index('...', this.poolIndex, 2).mean(-1)]]
  }
}

/** Reset the state to equilibrium or to a provided state. */
export class ResetBlock extends BMCBlock {
  /** The state to reset to. Without it the equilibrium state. */
  readonly state?: Tensor

  /**
   * @param state - State to reset to, with shape `(..., pools, 3)` or `(..., isochromats, pools, 3)`. By default the
   *   equilibrium state of the parameters.
   */
  constructor(state?: Tensor) {
    super()
    this.state = state
  }

  /**
   * Replace the state.
   *
   * @returns The reset state, expanded to the batch dimensions and the number of isochromats of `state`, and an empty
   *   list.
   */
  forward(parameters: Parameters, state: Tensor): BlockResult {
    let reset = this.state ?? initialState(parameters)
    if (reset.rank === state.rank - 1) reset = reset.unsqueeze(-3)
    const batch = broadcastShapes(reset.shape.slice(0, -3), state.shape.slice(0, -3))
    return [reset.expand([...batch, state.shape.at(-3)!, ...reset.shape.slice(-2)]), []]
  }
}

/** Sequence of Bloch-McConnell blocks. A sequence is a block itself and can be nested. */
export class BMCSequence extends BMCBlock {
  /** The blocks of the sequence in the order in which they are applied. */
  readonly blocks: BMCBlock[]

  /** @param blocks - Bloch-McConnell blocks. Empty by default. */
  constructor(blocks: readonly BMCBlock[] = []) {
    super()
    this.blocks = [...blocks]
  }

  /**
   * Add a block to the end of the sequence.
   *
   * @returns This sequence, to chain calls.
   */
  append(block: BMCBlock): this {
    this.blocks.push(block)
    return this
  }

  /** Duration of the sequence in seconds: the sum of the durations of its blocks. */
  override get duration(): Tensor {
    return this.blocks.reduce((total, block) => total.add(block.duration), tensor(0))
  }

  /**
   * Apply the blocks one after the other.
   *
   * The system without RF is computed once and shared by the delay and spoil blocks of the sequence.
   *
   * @returns The state after the last block, with shape `(..., isochromats, pools, 3)`, and the signals read out by all
   *   blocks, in order.
   */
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
