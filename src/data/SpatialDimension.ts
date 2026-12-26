import * as t from '../tensor/index.ts'
import { Tensor } from '../tensor/index.ts'
import type { DType } from '../tensor/index.ts'
import type { IndexerSpec } from '../utils/indexing.ts'
import { Dataclass, registerMr2 } from './Dataclass.ts'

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

const isNumber = (value: unknown): value is number => typeof value === 'number'

function binary(onNumbers: (a: number, b: number) => number | boolean, onTensors: (a: t.Operand, b: t.Operand) => Tensor) {
  return (a: Value, b: Value): Value | boolean => (isNumber(a) && isNumber(b) ? onNumbers(a, b) : onTensors(a, b))
}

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

const and = (a: Value | boolean, b: Value | boolean): Value | boolean => (a instanceof Tensor || b instanceof Tensor ? t.logicalAnd(a, b) : a && b)

/**
 * A value for each of the three spatial dimensions (z, y, x), e.g. a matrix size or a position.
 *
 * The values are numbers or tensors that broadcast. Arithmetic is element-wise per dimension and accepts another
 * `SpatialDimension`, a number or a tensor; mixing numbers and tensors gives tensors.
 */
export class SpatialDimension<T extends Value = number> extends Dataclass {
  readonly z: T
  readonly y: T
  readonly x: T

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

  /** Create from `[z, y, x]` or from something with attributes `z`, `y` and `x`. */
  static fromZYX<T extends Value>(values: readonly [T, T, T] | XYZ<T>): SpatialDimension<T> {
    if (Array.isArray(values)) return new SpatialDimension<T>(values[0], values[1], values[2])
    const data = values as XYZ<T>
    return new SpatialDimension(data.z, data.y, data.x)
  }

  /** Create from `[x, y, z]` or from something with attributes `x`, `y` and `z`. */
  static fromXYZ<T extends Value>(values: readonly [T, T, T] | XYZ<T>): SpatialDimension<T> {
    if (Array.isArray(values)) return new SpatialDimension<T>(values[2], values[1], values[0])
    const data = values as XYZ<T>
    return new SpatialDimension(data.z, data.y, data.x)
  }

  /** Create from a tensor of shape `(..., 3)` in the order (x, y, z). */
  static fromArrayXYZ(data: t.TensorLike): SpatialDimension<Tensor> {
    const values = t.tensor(data)
    if (values.shape.at(-1) !== 3) throw new Error(`Expected last dimension to be 3, got ${values.shape.at(-1)}`)
    return new SpatialDimension(values.select(-1, 2), values.select(-1, 1), values.select(-1, 0))
  }

  /** Create from a tensor of shape `(..., 3)` in the order (z, y, x). */
  static fromArrayZYX(data: t.TensorLike): SpatialDimension<Tensor> {
    const values = t.tensor(data)
    if (values.shape.at(-1) !== 3) throw new Error(`Expected last dimension to be 3, got ${values.shape.at(-1)}`)
    return new SpatialDimension(values.select(-1, 0), values.select(-1, 1), values.select(-1, 2))
  }

  /** Apply `fn` to each of the three values. */
  map<U extends Value>(fn: (value: T) => U): SpatialDimension<U> {
    return new SpatialDimension(fn(this.z), fn(this.y), fn(this.x))
  }

  /** Combine the values with those of `other`, or with `other` itself, by `fn`. */
  private zip<O extends Value, R extends Value>(other: O | SpatialDimension<O>, fn: (a: Value, b: Value) => unknown): SpatialDimension<R> {
    const rhs = other instanceof SpatialDimension ? other.zyx : [other, other, other]
    const [z, y, x] = this.zyx.map((v, k) => fn(v, rhs[k]) as R)
    return new SpatialDimension(z, y, x)
  }

  add<O extends Value>(other: O | SpatialDimension<O>): SpatialDimension<Result<T, O>> {
    return this.zip(other, ops.add)
  }

  sub<O extends Value>(other: O | SpatialDimension<O>): SpatialDimension<Result<T, O>> {
    return this.zip(other, ops.sub)
  }

  /** `other - this`. */
  rsub<O extends Value>(other: O | SpatialDimension<O>): SpatialDimension<Result<T, O>> {
    return this.zip(other, (a, b) => ops.sub(b, a))
  }

  mul<O extends Value>(other: O | SpatialDimension<O>): SpatialDimension<Result<T, O>> {
    return this.zip(other, ops.mul)
  }

  div<O extends Value>(other: O | SpatialDimension<O>): SpatialDimension<Result<T, O>> {
    return this.zip(other, ops.div)
  }

  /** `other / this`. */
  rdiv<O extends Value>(other: O | SpatialDimension<O>): SpatialDimension<Result<T, O>> {
    return this.zip(other, (a, b) => ops.div(b, a))
  }

  /** Floor division `this // other`. */
  floordiv<O extends Value>(other: O | SpatialDimension<O>): SpatialDimension<Result<T, O>> {
    return this.zip(other, ops.floordiv)
  }

  /** Floor division `other // this`. */
  rfloordiv<O extends Value>(other: O | SpatialDimension<O>): SpatialDimension<Result<T, O>> {
    return this.zip(other, (a, b) => ops.floordiv(b, a))
  }

  neg(): SpatialDimension<T> {
    return this.map((v) => (isNumber(v) ? -v : v.neg()) as T)
  }

  private compare<O extends Value>(other: SpatialDimension<O>, fn: (a: Value, b: Value) => Value | boolean): Mask<T, O> {
    const [z, y, x] = this.zyx.map((v, k) => fn(v, other.zyx[k]))
    return and(and(z, y), x) as Mask<T, O>
  }

  /** Whether all three values are equal, element-wise for tensors. */
  eq<O extends Value>(other: SpatialDimension<O>): Mask<T, O> {
    return this.compare(other, ops.eq)
  }

  /** The complement of `eq`. */
  ne<O extends Value>(other: SpatialDimension<O>): Mask<T, O> {
    const equal = this.eq(other)
    return (equal instanceof Tensor ? equal.logicalNot() : !equal) as Mask<T, O>
  }

  /** Whether all three values are less than those of `other`. */
  lt<O extends Value>(other: SpatialDimension<O>): Mask<T, O> {
    return this.compare(other, ops.lt)
  }

  le<O extends Value>(other: SpatialDimension<O>): Mask<T, O> {
    return this.compare(other, ops.le)
  }

  gt<O extends Value>(other: SpatialDimension<O>): Mask<T, O> {
    return this.compare(other, ops.gt)
  }

  ge<O extends Value>(other: SpatialDimension<O>): Mask<T, O> {
    return this.compare(other, ops.ge)
  }

  /** Index the tensors; a `SpatialDimension` of numbers is returned as it is. */
  override index(...index: IndexerSpec[]): this {
    if (!this.zyx.every((v) => v instanceof Tensor)) return this
    return super.index(...index)
  }

  /** The broadcast shape of the values, empty for numbers. */
  override get shape(): number[] {
    if (this.zyx.every(isNumber)) return []
    return super.shape
  }

  /** The promoted dtype of tensor values, `'number'` for numbers. */
  get dtype(): DType | 'number' {
    if (this.zyx.every((v) => v instanceof Tensor)) return t.promote(...(this.zyx as Tensor[]).map((v) => v.dtype))
    if (this.zyx.every(isNumber)) return 'number'
    throw new Error('Inconsistent types of the fields.')
  }

  override shortString(): string {
    if (this.zyx.some((v) => v instanceof Tensor)) return super.shortString()
    return `z=${this.z}, y=${this.y}, x=${this.x}`
  }
}

registerMr2('SpatialDimension', (fields) => new SpatialDimension(fields.z, fields.y, fields.x))
