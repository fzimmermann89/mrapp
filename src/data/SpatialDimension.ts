import * as t from '../tensor/index.ts'
import { Tensor } from '../tensor/index.ts'
import type { DType } from '../tensor/index.ts'
import type { IndexerSpec } from '../utils/indexing.ts'
import { Dataclass, registerMr2 } from './Dataclass.ts'

/** What a `SpatialDimension` holds for each direction. */
type Value = number | Tensor
/** Type of the result of an operation between values of type `A` and `B`: a number only if both are numbers. */
type Result<A, B> = [A, B] extends [number, number] ? number : Tensor
/** Type of a comparison: a boolean for numbers, otherwise a boolean tensor. */
type Mask<A, B> = [A, B] extends [number, number] ? boolean : Tensor

/** Something with attributes `x`, `y` and `z`, e.g. the matrix size of an ISMRMRD header. */
export interface XYZ<T> {
  x: T
  y: T
  z: T
}

/** Whether `value` is a number and not a tensor. */
const isNumber = (value: unknown): value is number => typeof value === 'number'

/** A binary operation that works on numbers if both arguments are numbers and on tensors otherwise. */
function binary(onNumbers: (a: number, b: number) => number | boolean, onTensors: (a: t.Operand, b: t.Operand) => Tensor) {
  return (a: Value, b: Value): Value | boolean => (isNumber(a) && isNumber(b) ? onNumbers(a, b) : onTensors(a, b))
}

/** The element-wise operations between values. */
const ops = {
  add: binary((a, b) => a + b, t.add),
  sub: binary((a, b) => a - b, t.sub),
  mul: binary((a, b) => a * b, t.mul),
  div: binary((a, b) => a / b, t.div),
  floordiv: binary((a, b) => Math.floor(a / b), t.floorDivide),
  eq: binary((a, b) => a === b, t.eq),
  lt: binary((a, b) => a < b, t.lt),
  le: binary((a, b) => a <= b, t.le),
  gt: binary((a, b) => a > b, t.gt),
  ge: binary((a, b) => a >= b, t.ge),
}

/** Logical and of booleans or boolean tensors. */
const and = (a: Value | boolean, b: Value | boolean): Value | boolean => (a instanceof Tensor || b instanceof Tensor ? t.logicalAnd(a, b) : a && b)

/**
 * A value for each of the three spatial dimensions (z, y, x), e.g. a matrix size, a field of view or a position.
 *
 * The values are numbers or tensors that broadcast. Arithmetic is element-wise per dimension and accepts another
 * `SpatialDimension`, a number or a tensor; mixing numbers and tensors gives tensors. The operators of the Python
 * class are methods: `a.add(b)` is `a + b`, `a.rsub(b)` is `b - a`, and `a.lt(b)` is `a < b`.
 */
export class SpatialDimension<T extends Value = number> extends Dataclass {
  /** Value along z. */
  readonly z: T
  /** Value along y. */
  readonly y: T
  /** Value along x. */
  readonly x: T

  /**
   * @param z - Value along z.
   * @param y - Value along y.
   * @param x - Value along x.
   * @throws If the shapes of tensor values are not broadcastable.
   */
  constructor(z: T, y: T, x: T) {
    super()
    this.z = z
    this.y = y
    this.x = x
    if ([z, y, x].some((v) => v instanceof Tensor)) {
      try {
        t.broadcastShapes(...[z, y, x].map((v) => (v instanceof Tensor ? v.shape : [])))
      } catch {
        throw new Error('The shapes of the tensors are not broadcastable')
      }
    }
  }

  /** The values in the order (z, y, x), which is the order of the last three tensor dimensions. */
  get zyx(): [T, T, T] {
    return [this.z, this.y, this.x]
  }

  /** The values in the order (x, y, z). */
  get xyz(): [T, T, T] {
    return [this.x, this.y, this.z]
  }

  /**
   * Create from values in the order (z, y, x).
   *
   * @param values - `[z, y, x]`, or something with the attributes `z`, `y` and `x`.
   * @returns The spatial dimension.
   */
  static fromZYX<T extends Value>(values: readonly [T, T, T] | XYZ<T>): SpatialDimension<T> {
    if (Array.isArray(values)) return new SpatialDimension<T>(values[0], values[1], values[2])
    const data = values as XYZ<T>
    return new SpatialDimension(data.z, data.y, data.x)
  }

  /**
   * Create from values in the order (x, y, z).
   *
   * @param values - `[x, y, z]`, or something with the attributes `x`, `y` and `z`, e.g. the matrix size of an
   *   ISMRMRD header.
   * @returns The spatial dimension.
   */
  static fromXYZ<T extends Value>(values: readonly [T, T, T] | XYZ<T>): SpatialDimension<T> {
    if (Array.isArray(values)) return new SpatialDimension<T>(values[2], values[1], values[0])
    const data = values as XYZ<T>
    return new SpatialDimension(data.z, data.y, data.x)
  }

  /**
   * Create from an array whose last dimension holds (x, y, z).
   *
   * @param data - Tensor or nested array of shape `(..., 3)` in the order (x, y, z).
   * @returns Spatial dimension of tensors of shape `(...)`.
   * @throws If the last dimension is not 3.
   */
  static fromArrayXYZ(data: t.TensorLike): SpatialDimension<Tensor> {
    const values = t.tensor(data)
    if (values.shape.at(-1) !== 3) throw new Error(`Expected last dimension to be 3, got ${values.shape.at(-1)}`)
    return new SpatialDimension(values.select(-1, 2), values.select(-1, 1), values.select(-1, 0))
  }

  /**
   * Create from an array whose last dimension holds (z, y, x).
   *
   * @param data - Tensor or nested array of shape `(..., 3)` in the order (z, y, x).
   * @returns Spatial dimension of tensors of shape `(...)`.
   * @throws If the last dimension is not 3.
   */
  static fromArrayZYX(data: t.TensorLike): SpatialDimension<Tensor> {
    const values = t.tensor(data)
    if (values.shape.at(-1) !== 3) throw new Error(`Expected last dimension to be 3, got ${values.shape.at(-1)}`)
    return new SpatialDimension(values.select(-1, 0), values.select(-1, 1), values.select(-1, 2))
  }

  /**
   * Apply a function to each of z, y and x. Returns a new object.
   *
   * @param fn - Function to apply.
   * @returns The spatial dimension of the results.
   */
  map<U extends Value>(fn: (value: T) => U): SpatialDimension<U> {
    return new SpatialDimension(fn(this.z), fn(this.y), fn(this.x))
  }

  /** Combine the values with those of `other`, or with `other` itself, by `fn`. */
  private zip<O extends Value, R extends Value>(other: O | SpatialDimension<O>, fn: (a: Value, b: Value) => unknown): SpatialDimension<R> {
    const rhs = other instanceof SpatialDimension ? other.zyx : [other, other, other]
    const [z, y, x] = this.zyx.map((v, k) => fn(v, rhs[k]) as R)
    return new SpatialDimension(z, y, x)
  }

  /**
   * `this + other`, per direction.
   *
   * @param other - Another spatial dimension, or a number or tensor that is used for all three directions.
   * @returns The sum: numbers if both operands hold numbers, otherwise tensors.
   */
  add<O extends Value>(other: O | SpatialDimension<O>): SpatialDimension<Result<T, O>> {
    return this.zip(other, ops.add)
  }

  /** `this - other`, per direction; see `add`. */
  sub<O extends Value>(other: O | SpatialDimension<O>): SpatialDimension<Result<T, O>> {
    return this.zip(other, ops.sub)
  }

  /** `other - this`, per direction; see `add`. */
  rsub<O extends Value>(other: O | SpatialDimension<O>): SpatialDimension<Result<T, O>> {
    return this.zip(other, (a, b) => ops.sub(b, a))
  }

  /** `this * other`, per direction; see `add`. */
  mul<O extends Value>(other: O | SpatialDimension<O>): SpatialDimension<Result<T, O>> {
    return this.zip(other, ops.mul)
  }

  /** True division `this / other`, per direction; see `add`. */
  div<O extends Value>(other: O | SpatialDimension<O>): SpatialDimension<Result<T, O>> {
    return this.zip(other, ops.div)
  }

  /** True division `other / this`, per direction; see `add`. */
  rdiv<O extends Value>(other: O | SpatialDimension<O>): SpatialDimension<Result<T, O>> {
    return this.zip(other, (a, b) => ops.div(b, a))
  }

  /** Floor division `floor(this / other)`, per direction; see `add`. */
  floordiv<O extends Value>(other: O | SpatialDimension<O>): SpatialDimension<Result<T, O>> {
    return this.zip(other, ops.floordiv)
  }

  /** Floor division `floor(other / this)`, per direction; see `add`. */
  rfloordiv<O extends Value>(other: O | SpatialDimension<O>): SpatialDimension<Result<T, O>> {
    return this.zip(other, (a, b) => ops.floordiv(b, a))
  }

  /** The negated values. */
  neg(): SpatialDimension<T> {
    return this.map((v) => (isNumber(v) ? -v : v.neg()) as T)
  }

  /** Whether `fn` holds for all three directions. */
  private compare<O extends Value>(other: SpatialDimension<O>, fn: (a: Value, b: Value) => Value | boolean): Mask<T, O> {
    const [z, y, x] = this.zyx.map((v, k) => fn(v, other.zyx[k]))
    return and(and(z, y), x) as Mask<T, O>
  }

  /**
   * Whether all three values are equal.
   *
   * @param other - Spatial dimension to compare with.
   * @returns A boolean for numbers; for tensors a boolean tensor of the broadcasted shape.
   */
  eq<O extends Value>(other: SpatialDimension<O>): Mask<T, O> {
    return this.compare(other, ops.eq)
  }

  /** The complement of `eq`. */
  ne<O extends Value>(other: SpatialDimension<O>): Mask<T, O> {
    const equal = this.eq(other)
    return (equal instanceof Tensor ? equal.logicalNot() : !equal) as Mask<T, O>
  }

  /** Whether all three values are less than those of `other`; see `eq`. This is not a total order. */
  lt<O extends Value>(other: SpatialDimension<O>): Mask<T, O> {
    return this.compare(other, ops.lt)
  }

  /** Whether all three values are less than or equal to those of `other`; see `eq`. */
  le<O extends Value>(other: SpatialDimension<O>): Mask<T, O> {
    return this.compare(other, ops.le)
  }

  /** Whether all three values are greater than those of `other`; see `eq`. */
  gt<O extends Value>(other: SpatialDimension<O>): Mask<T, O> {
    return this.compare(other, ops.gt)
  }

  /** Whether all three values are greater than or equal to those of `other`; see `eq`. */
  ge<O extends Value>(other: SpatialDimension<O>): Mask<T, O> {
    return this.compare(other, ops.ge)
  }

  /** Index the tensors; a `SpatialDimension` of numbers is returned as it is. */
  override index(...index: IndexerSpec[]): this {
    if (!this.zyx.every((v) => v instanceof Tensor)) return this
    return super.index(...index)
  }

  /**
   * The broadcasted shape: empty if z, y and x are numbers, otherwise the smallest shape that they can be
   * broadcast to. None of the values needs to have this shape.
   */
  override get shape(): number[] {
    if (this.zyx.every(isNumber)) return []
    return super.shape
  }

  /**
   * The promoted dtype of tensor values, `'number'` for numbers.
   *
   * @throws If numbers and tensors are mixed.
   */
  get dtype(): DType | 'number' {
    if (this.zyx.every((v) => v instanceof Tensor)) return t.promote(...(this.zyx as Tensor[]).map((v) => v.dtype))
    if (this.zyx.every(isNumber)) return 'number'
    throw new Error('Inconsistent types of the fields.')
  }

  /** `z=..., y=..., x=...` for numbers; class name and shape for tensors. */
  override shortString(): string {
    if (this.zyx.some((v) => v instanceof Tensor)) return super.shortString()
    return `z=${this.z}, y=${this.y}, x=${this.x}`
  }
}

registerMr2('SpatialDimension', (fields) => new SpatialDimension(fields.z, fields.y, fields.x))
