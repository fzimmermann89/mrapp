/** Rotations and improper rotations of three-dimensional vectors, following `scipy.spatial.transform.Rotation`. */
import { Generator, Tensor, broadcastShapes, broadcastTensors, cat, cross, det, eigh, einsum, eye, full, item, stack, svd, tensor, tidyAsync, where, zeros, zerosLike } from '../tensor/index.ts'
import type { Index, Shape, TensorLike } from '../tensor/index.ts'
import type { Indexer } from '../utils/indexing.ts'
import { reduceRepeat } from '../utils/reduceRepeat.ts'
import { broadcastedRearrange, normalizeIndex, normalizeIndices } from '../utils/reshape.ts'
import { registerMr2 } from './Dataclass.ts'
import { SpatialDimension } from './SpatialDimension.ts'

/** Order of the vector components. Quaternions are stored as (z, y, x, w). */
const AXIS_ORDER = 'zyx'
/** Order of the quaternion components. */
const QUAT_AXIS_ORDER = `${AXIS_ORDER}w`

/** How improper rotations are represented: not at all, or as a rotation combined with a reflection or an inversion. */
export type Improper = 'ignore' | 'reflection' | 'inversion'
/** A boolean, or boolean values as tensor or host data. */
type BoolLike = boolean | TensorLike

/** The value as boolean tensor. */
const asBool = (value: BoolLike): Tensor => tensor(value as TensorLike, { dtype: typeof value === 'boolean' ? 'bool' : undefined }).cast('bool')
/** The value as float32 tensor; throws if it is complex. */
const asFloat = (value: TensorLike, name: string): Tensor => {
  const x = tensor(value)
  if (x.dtype === 'complex64') throw new Error(`${name} should be real numbers`)
  return x.cast('float32')
}
/** The three vector components (z, y, x) of quaternions `(..., 4)`. */
const vectorPart = (quaternion: Tensor): Tensor => quaternion.index('...', [0, 3])
/** The values of host data in groups of `size`, nothing for a tensor: its values are not available synchronously. */
function hostGroups(value: TensorLike, size: number): number[][] {
  if (value instanceof Tensor) return []
  const flat = (ArrayBuffer.isView(value) ? Array.from(value) : ([value] as unknown[]).flat(Infinity)) as number[]
  return Array.from({ length: flat.length / size }, (_, i) => flat.slice(i * size, (i + 1) * size))
}

/** The quaternion product `p * q` of quaternions of shape `(..., 4)`. */
function composeQuaternions(p: Tensor, q: Tensor): Tensor {
  const [p0, p1, p2, p3] = p.unbind(-1)
  const [q0, q1, q2, q3] = q.unbind(-1)
  return stack(
    [
      p3.mul(q0).add(q3.mul(p0)).add(p1.mul(q2).sub(p2.mul(q1))),
      p3.mul(q1).add(q3.mul(p1)).add(p2.mul(q0).sub(p0.mul(q2))),
      p3.mul(q2).add(q3.mul(p2)).add(p0.mul(q1).sub(p1.mul(q0))),
      p3.mul(q3).sub(p0.mul(q0)).sub(p1.mul(q1)).sub(p2.mul(q2)),
    ],
    -1,
  )
}

/** The quaternion with positive w, or with a positive first non-zero component if w is zero. */
function canonicalQuaternion(quaternion: Tensor): Tensor {
  const [x, y, z, w] = [...'xyzw'].map((axis) => quaternion.select(-1, QUAT_AXIS_ORDER.indexOf(axis)))
  const zNegative = y.eq(0).logicalAnd(z.lt(0))
  const yNegative = x.eq(0).logicalAnd(y.lt(0).logicalOr(zNegative))
  const xNegative = w.eq(0).logicalAnd(x.lt(0).logicalOr(yNegative))
  return where(w.lt(0).logicalOr(xNegative).unsqueeze(-1), quaternion.neg(), quaternion)
}

/** Unit quaternions `(..., 4)` of proper rotation matrices `(..., 3, 3)`. */
function matrixToQuaternion(matrix: Tensor): Tensor {
  if (matrix.shape.at(-2) !== 3 || matrix.shape.at(-1) !== 3) throw new Error(`Invalid rotation matrix shape [${matrix.shape}].`)
  const batchShape = matrix.shape.slice(0, -2)
  const [m00, m01, m02, m10, m11, m12, m20, m21, m22] = matrix.flatten(-2).unbind(-1)
  const qrsw = stack(
    [m00.sub(m11).sub(m22).add(1), m11.sub(m00).sub(m22).add(1), m22.sub(m00).sub(m11).add(1), m00.add(m11).add(m22).add(1)],
    -1,
  ).relu()
  const [q, r, s, w] = qrsw.unbind(-1)
  const candidates = stack(
    [
      ...[q, m10.add(m01), m02.add(m20), m21.sub(m12)],
      ...[m10.add(m01), r, m12.add(m21), m02.sub(m20)],
      ...[m20.add(m02), m21.add(m12), s, m10.sub(m01)],
      ...[m21.sub(m12), m02.sub(m20), m10.sub(m01), w],
    ],
    -1,
  ).reshape([...batchShape, 4, 4])
  const choice = qrsw.argmax(-1)
  const scale = qrsw.takeAlongDim(choice.unsqueeze(-1), -1).sqrt().mul(2)
  return candidates.takeAlongDim(choice.unsqueeze(-1).unsqueeze(-1), -2).squeeze(-2).div(scale)
}

/** Quaternion of the rotation by `angle` around one of the axes x, y or z. */
function makeElementaryQuat(axis: string, angle: Tensor): Tensor {
  const components = new Array<Tensor>(4).fill(zerosLike(angle))
  components[QUAT_AXIS_ORDER.indexOf('w')] = angle.div(2).cos()
  components[QUAT_AXIS_ORDER.indexOf(axis)] = angle.div(2).sin()
  return stack(components, -1)
}

/** Rotation matrices `(..., 3, 3)` of unit quaternions `(..., 4)`. */
function quaternionToMatrix(quaternion: Tensor): Tensor {
  const [q, r, s, w] = quaternion.unbind(-1)
  const [qq, rr, ss, ww] = [q, r, s, w].map((v) => v.square())
  const [qr, sw, qs, rw, rs, qw] = [q.mul(r), s.mul(w), q.mul(s), r.mul(w), r.mul(s), q.mul(w)]
  return stack(
    [
      ...[qq.sub(rr).sub(ss).add(ww), qr.sub(sw).mul(2), qs.add(rw).mul(2)],
      ...[qr.add(sw).mul(2), rr.sub(qq).sub(ss).add(ww), rs.sub(qw).mul(2)],
      ...[qs.sub(rw).mul(2), rs.add(qw).mul(2), ss.sub(qq).sub(rr).add(ww)],
    ],
    -1,
  ).reshape([...quaternion.shape.slice(0, -1), 3, 3])
}

/** Unit axes `(..., 3)` and angles `(...)` in [0, pi] of quaternions `(..., 4)`. The axis of the identity is NaN. */
function quaternionToAxisAngle(quaternion: Tensor): [axis: Tensor, angle: Tensor] {
  const canonical = canonicalQuaternion(quaternion)
  const vector = vectorPart(canonical)
  const angle = vector.norm(-1).atan2(canonical.select(-1, 3)).mul(2)
  return [vector.div(vector.norm(-1, true)), angle]
}

/** The quaternion of the rotation by `angle + pi` around the same axis where `reflection` is set. */
function reflectQuaternion(quaternion: Tensor, reflection: Tensor): Tensor {
  const [axis, angle] = quaternionToAxisAngle(quaternion)
  const half = angle.add(Math.PI).div(2).unsqueeze(-1)
  return where(reflection.unsqueeze(-1), cat([half.sin().mul(axis), half.cos()], -1), quaternion)
}

/** Euler angles `(..., 3)` in radians of quaternions `(..., 4)` for the three axes `sequence`. */
function quaternionToEuler(quaternion: Tensor, sequence: string, extrinsic: boolean): Tensor {
  const seq = extrinsic ? sequence : [...sequence].reverse().join('')
  let [q, r, s] = [...seq].map((axis) => QUAT_AXIS_ORDER.indexOf(axis))
  const w = QUAT_AXIS_ORDER.indexOf('w')
  const symmetric = q === s
  if (symmetric) s = 3 - q - r
  const sign = Math.floor(((q - r) * (r - s) * (s - q)) / 2)
  const component = (k: number): Tensor => quaternion.select(-1, k)
  let [a, b, c, d] = [component(w), component(q), component(r), component(s).mul(sign)]
  if (!symmetric) {
    a = component(w).sub(component(r))
    b = component(q).add(component(s).mul(sign))
    c = component(r).add(component(w))
    d = component(s).mul(sign).sub(component(q))
  }
  const hypot = (u: Tensor, v: Tensor): Tensor => u.square().add(v.square()).sqrt()
  let angles1 = hypot(c, d).atan2(hypot(a, b)).mul(2)
  const halfSum = b.atan2(a)
  const halfDiff = d.atan2(c)
  let angles0 = halfSum.sub(halfDiff)
  let angles2 = halfSum.add(halfDiff)
  if (!extrinsic) [angles2, angles0] = [angles0, angles2]
  const isZero = angles1.abs().le(1e-7)
  const isPi = angles1.sub(Math.PI).abs().le(1e-7)
  angles2 = where(isZero.logicalOr(isPi), 0, angles2)
  angles0 = where(isZero, halfSum.mul(2), where(isPi, halfDiff.mul(extrinsic ? -2 : 2), angles0))
  if (!symmetric) {
    if (extrinsic) angles2 = angles2.mul(sign)
    else angles0 = angles0.mul(sign)
    angles1 = angles1.sub(Math.PI / 2)
  }
  let angles = stack([angles0, angles1, angles2], -1)
  angles = where(angles.lt(-Math.PI), angles.add(2 * Math.PI), angles)
  return where(angles.gt(Math.PI), angles.sub(2 * Math.PI), angles)
}

/** Rotation matrices `(..., 3, 3)` for rotations by `angle` around `axis` `(..., 3)`, by Rodrigues' formula. */
function axisAngleToMatrix(axis: Tensor, angle: Tensor): Tensor {
  const [q, r, s] = axis.div(axis.norm(-1, true).clamp(1.2e-7)).unbind(-1)
  const [cos, sin] = [angle.cos(), angle.sin()]
  const t = cos.neg().add(1)
  return stack(
    [
      ...[t.mul(q).mul(q).add(cos), t.mul(q).mul(r).sub(s.mul(sin)), t.mul(q).mul(s).add(r.mul(sin))],
      ...[t.mul(q).mul(r).add(s.mul(sin)), t.mul(r).mul(r).add(cos), t.mul(r).mul(s).sub(q.mul(sin))],
      ...[t.mul(q).mul(s).sub(r.mul(sin)), t.mul(r).mul(s).add(q.mul(sin)), t.mul(s).mul(s).add(cos)],
    ],
    -1,
  ).reshape([...angle.shape, 3, 3])
}

/**
 * Matrix that best aligns the vectors `b` `(n, 3)` with `a` `(n, 3)`, the root sum of squared distances, and the
 * sensitivity matrix.
 */
function alignVectors(a: Tensor, b: Tensor, weights: Tensor, w: number[], returnSensitivity: boolean, allowImproper: boolean): [Tensor, Tensor, Tensor?] {
  const n = a.shape[0]
  const same = (x: Shape, y: Shape): boolean => x.length === y.length && x.every((size, d) => size === y[d])
  if (!same(a.shape, b.shape)) throw new Error(`Expected inputs to have same shapes, got [${a.shape}] and [${b.shape}]`)
  if (a.shape.at(-1) !== 3) throw new Error(`Expected inputs to have shape (..., 3), got [${a.shape}] and [${b.shape}]`)
  if (!same(weights.shape, [n]) || w.some((v) => v < 0)) throw new Error(`Invalid weights: expected shape (${n},) with non-negative values`)
  const infinite = w.flatMap((v, i) => (v === Infinity ? [i] : []))
  if (infinite.length > 1) throw new Error('Only one infinite weight is allowed')
  if (infinite.length || n === 1) {
    if (returnSensitivity) throw new Error('Cannot return sensitivity matrix with an infinite weight or one vector pair')
    const primary = infinite[0] ?? 0
    const normalize = (v: Tensor): Tensor => v.div(v.norm(-1, true).clamp(1e-12))
    const [aPrimary, bPrimary] = [normalize(a.select(0, primary)), normalize(b.select(0, primary))]
    const [normal, cos] = [cross(bPrimary, aPrimary, 0), aPrimary.mul(bPrimary).sum()]
    // antiparallel vectors have no normal: rotate around any axis perpendicular to them
    const perpendicular = cross(aPrimary, eye(3).indexSelect(0, aPrimary.abs().argmin(0)), 0)
    const rotPrimary = axisAngleToMatrix(where(normal.norm().lt(1e-6).logicalAnd(cos.lt(0)), perpendicular, normal), normal.norm().atan2(cos))
    if (n === 1) return [rotPrimary, a.norm().sub(b.norm()).abs().mul(Number.isFinite(w[0]) ? Math.sqrt(w[0]) : 0)]
    const others = w.flatMap((_, i) => (i === primary ? [] : [i]))
    const [aSecondary, bSecondary, secondaryWeights] = [a, b, weights].map((x) => x.indexSelect(0, others))
    const rotated = bSecondary.matmul(rotPrimary.transpose())
    const sinTerm = einsum('ij,j->i', cross(rotated, aSecondary, 1), aPrimary)
    const cosTerm = einsum('ij,ij->i', rotated, aSecondary).sub(einsum('ij,j->i', rotated, aPrimary).mul(einsum('ij,j->i', aSecondary, aPrimary)))
    const phi = secondaryWeights.mul(sinTerm).sum().atan2(secondaryWeights.mul(cosTerm).sum())
    const rotOptimal = axisAngleToMatrix(aPrimary, phi).matmul(rotPrimary)
    const finiteWeights = tensor(Float32Array.from(w, (v, i) => (i === primary ? 0 : v)))
    const estimated = b.matmul(rotOptimal.transpose())
    return [rotOptimal, finiteWeights.mul(a.sub(estimated).square().sum(1)).sum().sqrt()]
  }
  const correlation = einsum('i j, i k, i -> j k', a, b, weights)
  const [u, singular, vt] = svd(correlation)
  // a proper rotation flips the direction of the smallest singular value, which then counts negative in the residual
  const signs = where(det(u.matmul(vt)).lt(0).logicalAnd(!allowImproper), tensor([1, 1, -1]), 1)
  const [rotOptimal, s] = [u.mul(signs).matmul(vt), singular.mul(signs)]
  const rssd = weights.mul(b.square().add(a.square()).sum(1)).sum().sub(s.sum().mul(2)).clamp(0).sqrt()
  if (!returnSensitivity) return [rotOptimal, rssd]
  const [s0, s1, s2] = s.unbind(0)
  const zeta = s0.add(s1).mul(s1.add(s2)).mul(s2.add(s0))
  const kappa = s0.mul(s1).add(s1.mul(s2)).add(s2.mul(s0))
  const sensitivity = eye(3).mul(kappa).add(correlation.matmul(correlation.transpose())).mul(weights.mean().div(zeta))
  return [rotOptimal, rssd, sensitivity]
}

/** Check a sequence of Euler axes and return it in lower case and whether it is intrinsic (upper case). */
function parseSequence(seq: string, minAxes: number): { axes: string; intrinsic: boolean } {
  if (seq.length < minAxes || seq.length > 3) throw new Error(`Expected axis specification of ${minAxes} to 3 characters, got ${seq}`)
  const intrinsic = /^[XYZ]{1,3}$/.test(seq)
  if (!intrinsic && !/^[xyz]{1,3}$/.test(seq)) throw new Error(`Expected axes from \`seq\` to be from ['x', 'y', 'z'] or ['X', 'Y', 'Z'], got ${seq}`)
  if ([...seq].some((axis, i) => axis === seq[i + 1])) throw new Error(`Expected consecutive axes to be different, got ${seq}`)
  return { axes: seq.toLowerCase(), intrinsic }
}

/** Options of the constructor of `Rotation`. */
export interface RotationOptions {
  /** Normalize the quaternions to unit norm. Default true. */
  normalize?: boolean
  /** The rotation is followed by an inversion of the coordinate system. Shape `(...)`. */
  inversion?: BoolLike
  /** The rotation is followed by a reflection through the plane perpendicular to its axis. Shape `(...)`. */
  reflection?: BoolLike
}

/**
 * A container of rotations and improper rotations.
 *
 * Rotations are stored as unit quaternions of shape `(..., 4)` in the order (z, y, x, w), together with a boolean
 * of shape `(...)` that marks improper rotations, i.e. rotations followed by an inversion. A rotation created
 * from a single quaternion of shape `(4)` is `single` and returns results without batch dimension.
 *
 * Checks that depend on values (zero norm quaternions, determinants) are done for host data (arrays) only. The
 * values of tensors are not available synchronously: zero norm quaternions then give NaN.
 */
export class Rotation {
  /** Unit quaternions, shape `(..., 4)` with at least one batch dimension. */
  private readonly quaternions: Tensor
  /** True where the rotation is improper, shape `(...)`. */
  readonly isImproper: Tensor
  /** Whether this is a single rotation without batch dimensions. */
  readonly single: boolean

  /**
   * @param quaternions - Quaternions of shape `(..., 4)` in the order (z, y, x, w).
   * @param options - See {@link RotationOptions}. `inversion` and `reflection` broadcast with the batch shape of
   *   the quaternions. A rotation with both an inversion and a reflection is a proper rotation.
   * @throws If the last dimension is not 4, the quaternions are complex, or with `normalize` a quaternion given
   *   as host data has zero norm.
   */
  constructor(quaternions: TensorLike, options: RotationOptions = {}) {
    const { normalize = true, inversion = false, reflection = false } = options
    let q = asFloat(quaternions, 'quaternions')
    if (q.shape.at(-1) !== 4) throw new Error(`Expected \`quaternions\` to have shape (..., 4), got [${q.shape}].`)
    let isImproper: Tensor
    if (reflection !== false) {
      const reflected = asBool(reflection)
      q = reflectQuaternion(q, reflected)
      isImproper = asBool(inversion).ne(reflected)
    } else if (inversion !== false) isImproper = asBool(inversion)
    else isImproper = zeros(q.shape.slice(0, -1), 'bool')
    const batchShape = broadcastShapes(q.shape.slice(0, -1), isImproper.shape)
    isImproper = isImproper.expand(batchShape)
    if (batchShape.length >= q.rank) q = q.expand([...batchShape, 4])
    this.single = q.rank === 1
    if (this.single) {
      q = q.unsqueeze(0)
      isImproper = isImproper.unsqueeze(0)
    }
    if (normalize) {
      if (hostGroups(quaternions, 4).some((quaternion) => Math.hypot(...quaternion) < 1e-8)) throw new Error('Found zero norm quaternion in `quaternions`.')
      q = q.div(q.norm(-1, true))
    }
    this.quaternions = q
    this.isImproper = isImproper
  }

  /** A rotation from already normalized quaternions `(..., 4)` and improper flags `(...)`, keeping `single`. */
  private static raw(quaternions: Tensor, isImproper: Tensor, single: boolean): Rotation {
    return Object.assign(Object.create(Rotation.prototype), { quaternions, isImproper, single })
  }

  /** The quaternions and improper flags without the batch dimension that single rotations carry internally. */
  private unbatched(): [quaternions: Tensor, isImproper: Tensor] {
    if (this.single) return [this.quaternions.select(0, 0), this.isImproper.select(0, 0)]
    return [this.quaternions, this.isImproper]
  }

  /** The determinant of the rotation matrix, -1 for improper rotations. */
  get det(): Tensor {
    return this.isImproper.cast('float32').mul(-2).add(1)
  }

  /** The batch shape, empty for a single rotation. */
  get shape(): number[] {
    if (this.single) return []
    return this.quaternions.shape.slice(0, -1)
  }

  /** Size of the first batch dimension. Throws for a single rotation. */
  get length(): number {
    if (this.single) throw new Error('Single rotation has no length.')
    return this.shape[0]
  }

  /**
   * Create from quaternions, which are normalized to unit norm.
   *
   * @param quaternions - Quaternions of shape `(..., 4)` in the order (z, y, x, w).
   * @param options.inversion - If the rotation is followed by an inversion of the coordinate system.
   * @param options.reflection - If the rotation is followed by a reflection through the plane perpendicular to
   *   its axis.
   * @returns The rotations.
   */
  static fromQuat(quaternions: TensorLike, options: Omit<RotationOptions, 'normalize'> = {}): Rotation {
    return new Rotation(quaternions, { ...options, normalize: true })
  }

  /**
   * Create from rotation matrices `(..., 3, 3)`.
   *
   * Matrices with negative determinant give improper rotations. With `allowImproper = false` they are rejected if
   * given as host data; the determinant of a tensor is not checked and the matrix taken as proper. Matrices
   * that are not orthogonal are not corrected.
   *
   * @param matrix - Rotation matrices of shape `(..., 3, 3)`, acting on vectors in the order (z, y, x).
   * @param allowImproper - Accept matrices with negative determinant. Default `true`.
   * @returns The rotations.
   * @throws If the shape is not `(..., 3, 3)`, or an improper matrix is given as host data and not allowed.
   */
  static fromMatrix(matrix: TensorLike, allowImproper = true): Rotation {
    const m = asFloat(matrix, 'matrix')
    if (m.shape.at(-2) !== 3 || m.shape.at(-1) !== 3) throw new Error(`Expected \`matrix\` to have shape (..., 3, 3), got [${m.shape}]`)
    if (!allowImproper) {
      const negative = hostGroups(matrix, 9).some(([a, b, c, d, e, f, g, h, i]) => a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g) < 0)
      if (negative) throw new Error('Found negative determinant in `matrix`. This would result in an improper rotation, but allowImproper is false.')
      return new Rotation(matrixToQuaternion(m))
    }
    const improper = det(m).lt(0)
    const proper = where(improper.unsqueeze(-1).unsqueeze(-1), m.neg(), m)
    return new Rotation(matrixToQuaternion(proper), { inversion: improper })
  }

  /**
   * Create from three basis vectors, which are the columns of the rotation matrix.
   *
   * @param b1 - First basis vector, e.g. the slice direction.
   * @param b2 - Second basis vector, e.g. the phase encoding direction.
   * @param b3 - Third basis vector, e.g. the readout direction.
   * @param allowImproper - Accept a left handed basis as improper rotation. Default `true`.
   * @returns The rotations, with the broadcasted shape of the components as batch shape.
   */
  static fromDirections(
    b1: SpatialDimension<Tensor | number>,
    b2: SpatialDimension<Tensor | number>,
    b3: SpatialDimension<Tensor | number>,
    allowImproper = true,
  ): Rotation {
    const vectors = [b1, b2, b3].map((basis) => stack(broadcastTensors(...[...AXIS_ORDER].map((axis) => tensor(basis[axis as 'x' | 'y' | 'z']))), -1))
    return Rotation.fromMatrix(stack(broadcastTensors(...vectors), -1), allowImproper)
  }

  /**
   * The basis vectors of the rotated coordinate system, i.e. the columns of the rotation matrix.
   *
   * @returns The three basis vectors, with components of the batch shape.
   */
  asDirections(): [SpatialDimension<Tensor>, SpatialDimension<Tensor>, SpatialDimension<Tensor>] {
    const matrix = this.asMatrix()
    const direction = (k: number): SpatialDimension<Tensor> => {
      const column = matrix.select(-1, k)
      const component = (axis: string): Tensor => column.select(-1, AXIS_ORDER.indexOf(axis))
      return new SpatialDimension(component('z'), component('y'), component('x'))
    }
    return [direction(0), direction(1), direction(2)]
  }

  /**
   * Create from rotation vectors `(..., 3)`: the direction is the axis, the norm the angle of the rotation.
   *
   * With `reflection` the rotation is followed by a reflection through the plane perpendicular to the axis.
   *
   * @param rotvec - Rotation vectors of shape `(..., 3)` in the order (z, y, x).
   * @param options.degrees - The norm is in degree instead of radian. Default `false`.
   * @param options.reflection - If the rotation is followed by a reflection.
   * @param options.inversion - If the rotation is followed by an inversion of the coordinate system.
   * @returns The rotations.
   */
  static fromRotvec(rotvec: TensorLike, options: { degrees?: boolean; reflection?: BoolLike; inversion?: BoolLike } = {}): Rotation {
    const { degrees = false, reflection = false } = options
    let inversion = options.inversion ?? false
    let vector = asFloat(rotvec, 'rotvec')
    if (degrees) vector = vector.mul(Math.PI / 180)
    if (vector.shape.at(-1) !== 3) throw new Error(`Expected \`rotvec\` to have shape (..., 3), got [${vector.shape}]`)
    const angles = vector.norm(-1, true)
    let quaternions = cat([vector.mul(angles.div(2 * Math.PI).sinc().div(2)), angles.div(2).cos()], -1)
    if (reflection !== false) {
      const reflected = asBool(reflection)
      inversion = reflected.ne(asBool(inversion))
      const reflectedQuaternions = cat([vector.mul(angles.div(2).cos().div(angles)), angles.div(2).sin().neg()], -1)
      quaternions = where(reflected.unsqueeze(-1), reflectedQuaternions, quaternions)
    }
    return new Rotation(quaternions, { normalize: false, inversion })
  }

  /**
   * Create from Euler angles `(..., n)` for a sequence `seq` of `n` up to three axes.
   *
   * Lower case axes (`'xyz'`) are extrinsic rotations, upper case axes (`'XYZ'`) intrinsic ones.
   *
   * @param seq - One to three axes, all lower or all upper case. Consecutive axes have to differ.
   * @param angles - Euler angles of shape `(..., n)`, or `(...)` for a single axis, in radian.
   * @param options.degrees - The angles are in degree. Default `false`.
   * @param options.inversion - If the rotation is followed by an inversion of the coordinate system.
   * @param options.reflection - If the rotation is followed by a reflection through the plane perpendicular to
   *   its axis.
   * @returns The rotations.
   * @throws If the sequence is invalid or does not match the number of angles.
   */
  static fromEuler(seq: string, angles: TensorLike, options: { degrees?: boolean; inversion?: BoolLike; reflection?: BoolLike } = {}): Rotation {
    const { degrees = false, inversion = false, reflection = false } = options
    const { axes, intrinsic } = parseSequence(seq, 1)
    let values = asFloat(angles, 'angles')
    if (degrees) values = values.mul(Math.PI / 180)
    const isSingle = values.rank === 1 || (axes.length === 1 && values.rank === 0)
    if (isSingle) values = values.reshape([1, -1])
    if (values.shape.at(-1) !== axes.length) throw new Error(`Expected angles to have shape (..., nAxes), got [${values.shape}].`)
    const elementary = values.unbind(-1).map((angle, k) => makeElementaryQuat(axes[k], angle))
    let quaternions = elementary.reduce((composed, next) => (intrinsic ? composeQuaternions(composed, next) : composeQuaternions(next, composed)))
    if (isSingle) quaternions = quaternions.select(0, 0)
    return new Rotation(quaternions, { normalize: false, inversion, reflection })
  }

  /**
   * The quaternions `(..., 4)` in the order (z, y, x, w).
   *
   * `improper` selects how improper rotations are represented. For `'reflection'` and `'inversion'` the result
   * is `[quaternions, isImproper]`.
   *
   * @param options.canonical - Return the quaternion with positive w of the two that describe a rotation.
   *   Default `false`.
   * @param options.improper - `'ignore'` (default) returns the quaternions of the rotation without the inversion.
   *   `'inversion'` returns them together with the improper flags. `'reflection'` returns the quaternions of the
   *   rotation that gives the improper rotation when followed by a reflection, with the improper flags.
   * @returns The quaternions, or the quaternions and the boolean flags of shape `(...)`.
   */
  asQuat(options?: { canonical?: boolean; improper?: 'ignore' }): Tensor
  asQuat(options: { canonical?: boolean; improper: 'reflection' | 'inversion' }): [Tensor, Tensor]
  asQuat(options: { canonical?: boolean; improper?: Improper } = {}): Tensor | [Tensor, Tensor] {
    const { canonical = false, improper = 'ignore' } = options
    let quaternions = this.quaternions
    if (improper === 'reflection') quaternions = reflectQuaternion(quaternions, this.isImproper)
    let isImproper = this.isImproper
    if (this.single) [quaternions, isImproper] = [quaternions.select(0, 0), isImproper.select(0, 0)]
    if (canonical) quaternions = canonicalQuaternion(quaternions)
    if (improper === 'ignore') return quaternions
    return [quaternions, isImproper]
  }

  /** The rotation matrices `(..., 3, 3)`. Improper rotations have determinant -1. */
  asMatrix(): Tensor {
    const matrix = quaternionToMatrix(this.quaternions).mul(this.det.unsqueeze(-1).unsqueeze(-1))
    return this.single ? matrix.select(0, 0) : matrix
  }

  /**
   * The rotation vectors `(..., 3)` in the order (z, y, x): the direction is the axis, the norm the angle.
   *
   * @param options.degrees - Return the norm in degree. Default `false`.
   * @param options.improper - How improper rotations are represented, see `asQuat`. Default `'ignore'`.
   * @returns The rotation vectors, and the improper flags if `improper` is not `'ignore'`.
   */
  asRotvec(options?: { degrees?: boolean; improper?: 'ignore' }): Tensor
  asRotvec(options: { degrees?: boolean; improper: 'reflection' | 'inversion' }): [Tensor, Tensor]
  asRotvec(options: { degrees?: boolean; improper?: Improper } = {}): Tensor | [Tensor, Tensor] {
    const { degrees = false, improper = 'ignore' } = options
    const [quaternions, isImproper] = this.asQuat({ canonical: true, improper: improper === 'ignore' ? 'inversion' : improper })
    const angles = vectorPart(quaternions).norm(-1).atan2(quaternions.select(-1, 3)).mul(2)
    let rotvec = vectorPart(quaternions).mul(angles.div(2 * Math.PI).sinc().reciprocal().mul(2).unsqueeze(-1))
    if (degrees) rotvec = rotvec.mul(180 / Math.PI)
    return improper === 'ignore' ? rotvec : [rotvec, isImproper]
  }

  /**
   * The Euler angles `(..., 3)` for a sequence of three axes.
   *
   * @param seq - Three axes: lower case for extrinsic, upper case for intrinsic rotations.
   * @param options.degrees - Return the angles in degree. Default `false`.
   * @param options.improper - How improper rotations are represented, see `asQuat`. Default `'ignore'`.
   * @returns The angles, and the improper flags if `improper` is not `'ignore'`.
   */
  asEuler(seq: string, options?: { degrees?: boolean; improper?: 'ignore' }): Tensor
  asEuler(seq: string, options: { degrees?: boolean; improper: 'reflection' | 'inversion' }): [Tensor, Tensor]
  asEuler(seq: string, options: { degrees?: boolean; improper?: Improper } = {}): Tensor | [Tensor, Tensor] {
    const { degrees = false, improper = 'ignore' } = options
    const { axes, intrinsic } = parseSequence(seq, 3)
    let quaternions = this.asQuat()
    let isImproper: Tensor | undefined
    if (improper !== 'ignore') [quaternions, isImproper] = this.asQuat({ canonical: true, improper })
    let angles = quaternionToEuler(quaternions, axes, !intrinsic)
    if (degrees) angles = angles.mul(180 / Math.PI)
    return isImproper ? [angles, isImproper] : angles
  }

  /**
   * Join with other rotations along a batch dimension.
   *
   * @param others - Rotations with the same batch shape except along `dim`.
   * @param dim - Batch dimension along which the rotations are joined. Default 0.
   * @returns The joined rotations.
   */
  concatenate(others: Rotation[], dim = 0): this {
    const rotations = [this as Rotation, ...others]
    const d = normalizeIndex(this.quaternions.rank - 1, dim)
    const quaternions = cat(
      rotations.map((r) => r.quaternions),
      d,
    )
    const inversion = cat(
      rotations.map((r) => r.isImproper),
      d,
    )
    return new Rotation(quaternions, { normalize: false, inversion }) as this
  }

  /**
   * Apply the rotation to vectors `(..., 3)` in the order (z, y, x), or to a `SpatialDimension`.
   *
   * The batch shape of the rotation broadcasts with that of the vectors. With `inverse` the inverse rotation is
   * applied. Improper rotations invert the rotated vectors.
   *
   * @param vectors - Vectors of shape `(..., 3)`, or a `SpatialDimension` of tensors or numbers.
   * @param inverse - Apply the inverse rotation. Default `false`.
   * @returns The rotated vectors, of the same kind as the input.
   * @throws If the last dimension of a tensor of vectors is not 3.
   */
  forward(vectors: TensorLike, inverse?: boolean): Tensor
  forward(vectors: SpatialDimension<Tensor | number>, inverse?: boolean): SpatialDimension<Tensor>
  forward(vectors: TensorLike | SpatialDimension<Tensor | number>, inverse = false): Tensor | SpatialDimension<Tensor> {
    let matrix = quaternionToMatrix(this.quaternions).mul(this.det.unsqueeze(-1).unsqueeze(-1))
    if (inverse) matrix = matrix.transpose()
    const isSpatialDimension = vectors instanceof SpatialDimension
    const v = isSpatialDimension ? stack(broadcastTensors(...[...AXIS_ORDER].map((axis) => tensor(vectors[axis as 'x' | 'y' | 'z']))), -1) : asFloat(vectors, 'vectors')
    if (v.shape.at(-1) !== 3) throw new Error(`Expected input of shape (..., 3), got [${v.shape}].`)
    let result = matrix.matmul(v.unsqueeze(-1)).squeeze(-1)
    if (this.single && v.rank === 1) result = result.select(0, 0)
    if (!isSpatialDimension) return result
    const component = (axis: string): Tensor => result.select(-1, AXIS_ORDER.indexOf(axis))
    return new SpatialDimension(component('z'), component('y'), component('x'))
  }

  /**
   * Uniformly distributed random rotations.
   *
   * `num` is the batch shape or the number of rotations; a single rotation if not given. `improper` makes all
   * rotations improper, or with `'random'` each with probability one half.
   *
   * @param num - Number of rotations or batch shape.
   * @param options.generator - Random number generator.
   * @param options.seed - Seed, used if no generator is given.
   * @param options.improper - Which rotations are improper. Default `false`.
   * @returns The rotations.
   */
  static random(num?: number | Shape, options: { generator?: Generator; seed?: number; improper?: boolean | 'random' } = {}): Rotation {
    const rng = options.generator ?? new Generator(options.seed ?? Math.floor(Math.random() * 2 ** 32))
    const shape = num === undefined ? [] : [num].flat()
    const sample = rng.randn([...shape, 4])
    const improper = options.improper ?? false
    const inversion = improper === 'random' ? rng.rand(shape).lt(0.5) : improper
    return new Rotation(sample, { inversion })
  }

  /**
   * Compose with `other`: the result first applies `other`, then this rotation.
   *
   * @param other - Rotations whose batch shape broadcasts with the batch shape of this.
   * @returns The composition, improper if exactly one of the two is.
   */
  matmul(other: Rotation): Rotation {
    let quaternions = composeQuaternions(this.quaternions, other.quaternions)
    let improper = this.isImproper.ne(other.isImproper)
    if (this.single && other.single) [quaternions, improper] = [quaternions.select(0, 0), improper.select(0, 0)]
    return new Rotation(quaternions, { inversion: improper })
  }

  /**
   * Compose the rotation with itself `n` times. Non-integer `n` scales the rotation angle.
   *
   * The result of an improper rotation contains the inversion if `n` is an odd integer.
   *
   * @param n - Exponent. 0 gives the identity, -1 the inverse.
   * @returns The rotations to the power of `n`.
   */
  pow(n: number): Rotation {
    if (n === 0) return Rotation.identity(this.single ? undefined : this.shape)
    if (n === -1) return this.inv()
    if (n === 1) return Rotation.raw(this.quaternions, this.isImproper, this.single)
    const odd = Number.isInteger(n) && Math.abs(n) % 2 === 1
    return Rotation.fromRotvec(this.asRotvec().mul(n), { inversion: odd ? this.unbatched()[1] : false })
  }

  /** The inverse rotation. */
  inv(): Rotation {
    return Rotation.raw(this.quaternions.mul(tensor([-1, -1, -1, 1])), this.isImproper, this.single)
  }

  /** The rotation followed by a reflection through the plane perpendicular to its axis. */
  reflect(): Rotation {
    const [quaternions, inversion] = this.unbatched()
    return new Rotation(quaternions, { inversion, reflection: true })
  }

  /** The rotation followed by an inversion of the coordinate system: proper rotations become improper and vice versa. */
  invertAxes(): Rotation {
    return Rotation.raw(this.quaternions, this.isImproper.logicalNot(), this.single)
  }

  /** The rotation angles in radians, in [0, pi]. Shape `(...)`. */
  magnitude(): Tensor {
    const angles = vectorPart(this.quaternions).norm(-1).atan2(this.quaternions.select(-1, 3).abs()).mul(2)
    return this.single ? angles.select(0, 0) : angles
  }

  /**
   * Whether the rotations differ by an angle of less than `atol` and agree in being improper.
   *
   * @param other - Rotations to compare with.
   * @param atol - Largest angle up to which rotations count as equal, in radian or with `degrees` in degree.
   * @param degrees - `atol` is in degree. Default `false`.
   * @returns Boolean tensor of the broadcasted batch shape.
   */
  approxEqual(other: Rotation, atol = 1e-6, degrees = false): Tensor {
    const angles = this.matmul(other.inv()).magnitude()
    const equal = angles.lt(degrees ? (atol * Math.PI) / 180 : atol).logicalAnd(this.isImproper.eq(other.isImproper))
    return this.single && other.single ? equal.select(0, 0) : equal
  }

  /** Whether `other` is a rotation with exactly the same quaternions and improper flags. Reads values back. */
  async equals(other: unknown): Promise<boolean> {
    if (!(other instanceof Rotation)) return false
    if (this === other) return true
    try {
      return Boolean(await item(() => this.quaternions.eq(other.quaternions).all().logicalAnd(this.isImproper.eq(other.isImproper).all())))
    } catch {
      return false
    }
  }

  /** Select rotations by indexing the batch dimensions like a tensor. */
  index(...specs: Index[]): Rotation {
    if (this.single) throw new Error('Single rotation is not subscriptable.')
    const batchShape = broadcastShapes(this.shape, this.isImproper.shape)
    const quaternions = this.quaternions.expand([...batchShape, 4]).index(...specs, ...(specs.includes('...') ? [null] : []))
    return new Rotation(quaternions, { normalize: false, inversion: this.isImproper.expand(batchShape).index(...specs) })
  }

  /** Iterate over the first batch dimension. */
  *[Symbol.iterator](): Iterator<Rotation> {
    for (let i = 0; i < this.length; i++) yield this.index(i)
  }

  /**
   * A rotation with `fn` applied to each quaternion component and to the improper flags.
   *
   * These tensors have the batch shape, possibly with singleton dimensions where the rotations repeat. `fn` may
   * change the batch shape consistently.
   */
  applyBatch(fn: (x: Tensor) => Tensor): this {
    const quaternions = stack(broadcastTensors(...this.quaternions.unbind(-1).map(fn)), -1)
    return new Rotation(quaternions, { normalize: false, inversion: fn(this.isImproper) }) as this
  }

  /** Index with an indexer of a data container. Dimensions are kept. */
  indexWith(indexer: Indexer): this {
    return this.applyBatch((x) => indexer.apply(x))
  }

  /**
   * Collapse batch dimensions along which the rotations repeat to singletons. Reads values back.
   *
   * @param tol - Quaternion components that differ by at most this count as equal.
   * @param dims - Batch dimensions that are considered, by default all.
   * @returns The reduced rotations.
   */
  async reduceRepeats(tol = 1e-6, dims?: readonly number[]): Promise<this> {
    const rank = this.quaternions.rank
    let quaternionDims = this.quaternions.shape.slice(0, -1).map((_, d) => d)
    if (dims) quaternionDims = dims.filter((d) => d > -rank + 1 && d < rank - 1).map((d) => (d < 0 ? d - 1 : d))
    const [quaternions, isImproper] = await Promise.all([reduceRepeat(this.quaternions, tol, quaternionDims), reduceRepeat(this.isImproper, tol, dims)])
    return Rotation.raw(quaternions, isImproper, this.single) as this
  }

  /** Rearrange the batch dimensions, broadcast to `broadcastedShape`, with an einops pattern. */
  broadcastedRearrange(pattern: string, broadcastedShape: Shape, sizes: Record<string, number> = {}): this {
    return this.applyBatch((x) => broadcastedRearrange(x, pattern, { broadcastedShape, reduceViews: true, sizes }))
  }

  /** The component `axis` of the quaternions, with the batch shape. */
  private component(axis: string): Tensor {
    const values = this.quaternions.select(-1, QUAT_AXIS_ORDER.indexOf(axis))
    return this.single ? values.select(0, 0) : values
  }

  /** The x component of the quaternions. */
  get quaternionX(): Tensor {
    return this.component('x')
  }

  /** The y component of the quaternions. */
  get quaternionY(): Tensor {
    return this.component('y')
  }

  /** The z component of the quaternions. */
  get quaternionZ(): Tensor {
    return this.component('z')
  }

  /** The w (real) component of the quaternions. */
  get quaternionW(): Tensor {
    return this.component('w')
  }

  /** Identity rotations of batch shape `shape`, a single one if no shape is given. */
  static identity(shape?: number | Shape): Rotation {
    const batch = shape === undefined ? [] : [shape].flat()
    return new Rotation(cat([zeros([...batch, 3]), full([...batch, 1], 1, 'float32')], -1), { normalize: false })
  }

  /**
   * Estimate the rotation that best aligns the vectors `b` `(n, 3)` with the vectors `a` `(n, 3)`.
   *
   * Minimizes the weighted sum of squared distances between `a` and the rotated `b` (Kabsch algorithm). One
   * weight may be infinite: its vector pair is aligned exactly and the others as well as possible. Returns the
   * rotation, the root of the weighted sum of squared distances, and with `returnSensitivity` the sensitivity
   * matrix. Reads values back.
   *
   * @param a - Vectors in the target frame, shape `(n, 3)` or `(3)`.
   * @param b - Vectors in the initial frame, of the same shape.
   * @param options.weights - Relative importance of the vector pairs, shape `(n)`. Default: equal weights.
   * @param options.returnSensitivity - Also return the sensitivity matrix `(3, 3)` of the estimated rotation.
   *   Default `false`.
   * @param options.allowImproper - Allow an improper rotation as result. Default `false`.
   * @returns The rotation, the distance, and optionally the sensitivity matrix.
   * @throws If the inputs are batched or a vector has zero length.
   */
  static async alignVectors(
    a: TensorLike,
    b: TensorLike,
    options: { weights?: TensorLike; returnSensitivity?: boolean; allowImproper?: boolean } = {},
  ): Promise<[rotation: Rotation, rssd: Tensor, sensitivity?: Tensor]> {
    return tidyAsync(async (own) => {
      const atLeast2d = (x: Tensor): Tensor => (x.rank < 2 ? x.reshape([1, -1]) : x)
      const [aTensor, bTensor] = own(() => [atLeast2d(asFloat(a, 'a')), atLeast2d(asFloat(b, 'b'))])
      const weights = own(() => (options.weights === undefined ? full([aTensor.shape[0]], 1, 'float32') : asFloat(options.weights, 'weights').reshape([-1])))
      if (aTensor.rank > 2 || bTensor.rank > 2) throw new Error('Batched inputs are not supported.')
      const w = Array.from(await weights.data())
      if (await item(() => aTensor.norm(-1).lt(1e-6).logicalOr(bTensor.norm(-1).lt(1e-6)).any())) throw new Error('Cannot align zero length primary vectors')
      return own((): [Rotation, Tensor, Tensor?] => {
        const [matrix, rssd, sensitivity] = alignVectors(aTensor, bTensor, weights, w, options.returnSensitivity ?? false, options.allowImproper ?? false)
        return sensitivity ? [Rotation.fromMatrix(matrix), rssd, sensitivity] : [Rotation.fromMatrix(matrix), rssd]
      })
    })
  }

  /** `Rotation()`, with the batch shape in front if there is one. */
  toString(): string {
    return this.single ? 'Rotation()' : `(${this.shape.join(', ')})-batched Rotation()`
  }

  /**
   * The mean rotation over the batch dimensions `dims`, by default over all.
   *
   * It minimizes the weighted sum of squared distances to the rotations; `weights` broadcast to the batch shape.
   * The mean is improper if the weighted majority of the rotations is.
   *
   * @param options.weights - Relative importance of the rotations. Default: equal weights.
   * @param options.dims - Batch dimensions over which the mean is taken. Default: all.
   * @param options.keepdim - Keep the dimensions of the mean as singletons. Default `false`.
   * @returns The mean rotations.
   */
  mean(options: { weights?: TensorLike; dims?: number | readonly number[]; keepdim?: boolean } = {}): Rotation {
    if (this.single) return Rotation.raw(this.quaternions, this.isImproper, true)
    const { keepdim = false } = options
    const batch = this.shape
    let weights = (options.weights === undefined ? full([], 1, 'float32') : asFloat(options.weights, 'weights')).expand(batch)
    const dims = options.dims === undefined ? batch.map((_, d) => d) : normalizeIndices(batch.length, options.dims)
    const modalImproper = weights.mul(this.isImproper.cast('float32')).sum(dims, keepdim).gt(weights.sum(dims, keepdim).mul(0.5))
    const batchDims = batch.map((_, d) => d).filter((d) => !dims.includes(d))
    const kept = batchDims.map((d) => batch[d])
    const quaternions = this.quaternions.permute([...batchDims, ...dims, batch.length]).reshape([...kept, -1, 4])
    weights = weights.permute([...batchDims, ...dims]).reshape([...kept, -1])
    const k = quaternions.transpose().mul(weights.unsqueeze(-2)).matmul(quaternions)
    const [, vectors] = eigh(k)
    let meanQuaternions = vectors.select(-1, 3)
    if (keepdim) meanQuaternions = [...dims].sort((a, b) => a - b).reduce((q, d) => q.unsqueeze(d), meanQuaternions)
    return new Rotation(meanQuaternions, { inversion: modalImproper, normalize: false })
  }

  /** Reshape the batch dimensions. */
  reshape(shape: Shape): Rotation {
    const batchShape = broadcastShapes(this.shape, this.isImproper.shape)
    return new Rotation(this.quaternions.expand([...batchShape, 4]).reshape([...shape, 4]), {
      inversion: this.isImproper.expand(batchShape).reshape(shape),
      normalize: false,
    })
  }

  /** Permute the batch dimensions. */
  permute(dims: readonly number[]): Rotation {
    const batchShape = broadcastShapes(this.shape, this.isImproper.shape)
    const order = dims.map((d) => normalizeIndex(batchShape.length, d))
    return new Rotation(this.quaternions.expand([...batchShape, 4]).permute([...order, batchShape.length]), {
      inversion: this.isImproper.expand(batchShape).permute(order),
      normalize: false,
    })
  }

  /** Broadcast the batch dimensions to `shape`. */
  expand(shape: Shape): this {
    return new Rotation(this.quaternions.expand([...shape, 4]), { inversion: this.isImproper.expand(shape), normalize: false }) as this
  }

  /** Insert a batch dimension of size one at `dim`. */
  unsqueeze(dim: number): Rotation {
    return new Rotation(this.quaternions.unsqueeze(dim >= 0 ? dim : dim - 1), { inversion: this.isImproper.unsqueeze(dim), normalize: false })
  }
}

registerMr2('Rotation', (fields) => new Rotation(fields.quaternions, { inversion: fields.inversion }))
