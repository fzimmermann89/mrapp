import { Tensor, broadcastTensors, conj, item, noGrad, record, step, tensor, tidy, toComplex, where, zeros } from '../tensor/index.ts'
import type { Operand } from '../tensor/index.ts'
import { LinearOperatorMatrix } from './LinearOperatorMatrix.ts'
import { Operator, OperatorComposition, OperatorSum } from './Operator.ts'
import type { Output } from './Operator.ts'

/** A map of one tensor to one tensor. */
type Apply = (x: Tensor) => Tensor

/** `forward(x)` whose derivative is `adjoint`, so that autograd does not look into the implementation. */
function withAdjointAsBackward(forward: Apply, adjoint: Apply): Apply {
  return (x) =>
    record(
      // the graph of the result is not that of `x`, also if `forward` returns its input
      tidy(() => noGrad(() => forward(x.requiresGrad ? x.detach() : x))),
      [x],
      (grad) => [withAdjointAsBackward(adjoint, forward)(grad)],
      [],
    )
}

/** Options of the power iteration in `operatorNorm`. */
export interface OperatorNormOptions {
  /** Maximum number of power iterations, 20 by default. */
  maxIterations?: number
  /**
   * Tolerance for the change of the estimate relative to the previous estimate, `1e-4` by default. The iteration stops
   * as soon as the change is at most `relativeTolerance * |previous| + absoluteTolerance` in all batches. If both
   * tolerances are zero, only `maxIterations` stops the iteration.
   */
  relativeTolerance?: number
  /** Absolute tolerance for the change of the estimate, `1e-5` by default. See `relativeTolerance`. */
  absoluteTolerance?: number
  /** Called with the current estimate of the norm after each iteration that did not meet the tolerances. */
  callback?: (norm: Tensor) => void
}

/**
 * General linear operator with an adjoint.
 *
 * A linear operator has exactly one input tensor and one output tensor and fulfills `f(a x + b y) = a f(x) + b f(y)`
 * for scalars `a`, `b` and tensors `x`, `y`. Linear operators can be composed, added, multiplied with tensors and
 * scalars and applied to tensors; these combinations of linear operators are linear operators again. `H` is the adjoint
 * operator and `gram` the Gram operator.
 *
 * Subclasses implement `forward` and `adjoint`. A subclass that sets `static adjointAsBackward = true` uses its adjoint
 * as the derivative of its forward and the other way round, instead of differentiating the implementation. The
 * implementations then do not have to be differentiable.
 */
export abstract class LinearOperator extends Operator<[Tensor]> {
  /**
   * Whether automatic differentiation uses `adjoint` as the backward of `forward` and `forward` as the backward of
   * `adjoint`. Set it to `true` in a subclass whose implementation should not be differentiated.
   */
  static adjointAsBackward = false

  /**
   * Wraps `forward` and `adjoint` of this instance for automatic differentiation if the class sets `adjointAsBackward`.
   */
  constructor() {
    super()
    if ((this.constructor as typeof LinearOperator).adjointAsBackward) {
      const forward: Apply = (x) => Object.getPrototypeOf(this).forward.call(this, x)
      const adjoint: Apply = (y) => Object.getPrototypeOf(this).adjoint.call(this, y)
      this.forward = withAdjointAsBackward(forward, adjoint)
      this.adjoint = withAdjointAsBackward(adjoint, forward)
    }
  }

  /**
   * Apply the adjoint operator.
   *
   * @param y - A tensor of the range of the operator.
   * @returns The adjoint applied to `y`, a tensor of the domain of the operator.
   */
  abstract adjoint(y: Tensor): Tensor

  /**
   * The adjoint operator.
   *
   * It is a linear operator whose `forward` is the `adjoint` of this operator and the other way round, so `op.H.H` is
   * `op`.
   */
  get H(): LinearOperator {
    return new AdjointLinearOperator(this)
  }

  /**
   * The self-adjoint Gram operator `x -> this.adjoint(this.forward(x))`, the Python `self.H @ self`.
   *
   * This is the default implementation. Subclasses override it where the Gram operator can be applied faster than the
   * adjoint after the forward.
   */
  get gram(): LinearOperator {
    return this.H.compose(this)
  }

  /**
   * Estimate the operator norm by power iteration.
   *
   * The iteration applies the Gram operator to a vector and normalizes the result. The square root of the real part of
   * the inner product of the vector and the Gram operator applied to it converges to the largest singular value of the
   * operator.
   *
   * The choice of `dims` determines the domain of the operator. For a matrix-vector multiplication with a batched
   * matrix of shape `(batch1, batch2, row, column)` and an input of shape `(batch1, batch2, row)`:
   * - with `undefined` the operator is one block diagonal matrix with `batch1 * batch2` blocks and the result holds a
   *   single norm, with shape `(1, 1, 1)`;
   * - with `[-1]` there are `batch1 * batch2` matrices with one norm each;
   * - with `[-2, -1]` there are `batch1` matrices with `batch2` blocks each and one norm for each of the `batch1`
   *   matrices.
   *
   * @param initialValue - Start of the iteration, an element of the domain. It must not be the zero vector in any of
   *   the batches.
   * @param dims - The dimensions the operator acts on. The other dimensions are batch dimensions with one norm each.
   *   `undefined` means all dimensions.
   * @param options - Number of iterations, tolerances and callback.
   * @returns The estimate of the operator norm, in the shape of `initialValue` with the dimensions in `dims` reduced to
   *   size one, so that it multiplies with `initialValue`.
   * @throws If `maxIterations` is less than one or if `initialValue` is the zero vector in one of the batches.
   */
  async operatorNorm(initialValue: Tensor, dims?: number[], options: OperatorNormOptions = {}): Promise<Tensor> {
    const { maxIterations = 20, relativeTolerance = 1e-4, absoluteTolerance = 1e-5, callback } = options
    if (maxIterations < 1) throw new Error('The number of iterations should be larger than zero.')
    if (!(await item(() => initialValue.norm(dims, true).gt(0).all()))) {
      throw new Error('The initial value for the iteration should be different from the zero-vector.')
    }
    const gram = this.gram
    const useTolerance = absoluteTolerance > 0 || relativeTolerance > 0
    // start at zero so a positive estimate differs on the first iteration
    let state = tidy(() => {
      const initialNorm = initialValue.norm(dims, true)
      return { vector: initialValue.div(initialNorm), norm: zeros(initialNorm.shape), converged: tensor(false) }
    })
    for (let iteration = 0; iteration < maxIterations; iteration++) {
      state = step(state, ({ vector, norm: previous }) => {
        // a ZeroOp returns a scalar, and the norm of its result is zero
        const [, applied] = broadcastTensors(vector, gram.forward(vector))
        // real part of the inner product <vector, gram(vector)>
        const product = vector.real().mul(applied.real()).add(vector.imag().mul(applied.imag()))
        const norm = product.sum(dims, true).sqrt()
        const tolerance = previous.abs().mul(relativeTolerance).add(absoluteTolerance)
        const appliedNorm = applied.norm(dims, true)
        return { vector: applied.div(where(appliedNorm.eq(0), 1, appliedNorm)), norm, converged: norm.sub(previous).abs().le(tolerance).all() }
      })
      if (useTolerance && (await state.converged.item())) break
      callback?.(state.norm)
    }
    return step(state, ({ norm }) => norm)
  }

  /**
   * Composition `x -> this(other(x))`, the Python `self @ other`.
   *
   * The result is a linear operator if `other` is one, and a `LinearOperatorMatrix` if `other` is one: this operator is
   * then applied to each output of the matrix. Compositions with an `IdentityOp` return the other operator and
   * compositions with a `ZeroOp` that does not keep the shape return a `ZeroOp`.
   *
   * @param other - The operator that is applied first.
   * @returns The composed operator.
   */
  override compose(other: LinearOperator): LinearOperator
  override compose(other: LinearOperatorMatrix): LinearOperatorMatrix
  override compose<In2 extends Tensor[]>(other: Operator<In2, Output>): Operator<In2>
  override compose(other: Operator<Tensor[], Output>): unknown {
    if (other instanceof LinearOperatorMatrix) return other.rcompose(this)
    if (other instanceof IdentityOp) return this
    if (this instanceof IdentityOp && other instanceof LinearOperator) return other
    if ((this instanceof ZeroOp && !this.keepShape) || (other instanceof ZeroOp && !other.keepShape)) return new ZeroOp()
    if (other instanceof LinearOperator) return new LinearOperatorComposition(this, other)
    return new OperatorComposition(this, other)
  }

  /**
   * Sum with an operator, or with a tensor or scalar acting by multiplication.
   *
   * The sum with a linear operator is linear. A `ZeroOp` as either summand is dropped. The sum with a
   * `LinearOperatorMatrix` adds this operator to the diagonal of the square matrix.
   *
   * @param other - An operator, giving `x -> this(x) + other(x)`, or a tensor or scalar, giving
   *   `x -> this(x) + other * x`.
   * @returns The sum as an operator.
   */
  override add(other: LinearOperator | Operand): LinearOperator
  override add(other: LinearOperatorMatrix): LinearOperatorMatrix
  override add(other: Operator<[Tensor]>): Operator<[Tensor]>
  override add(other: Operator<[Tensor]> | LinearOperatorMatrix | Operand): unknown {
    if (other instanceof LinearOperatorMatrix) return other.add(this)
    if (!(other instanceof Operator)) return new LinearOperatorSum(this, new IdentityOp().rmul(other))
    if (this instanceof ZeroOp) return other
    if (other instanceof ZeroOp) return this
    if (other instanceof LinearOperator) return new LinearOperatorSum(this, other)
    return new OperatorSum<[Tensor], Tensor>(this, other)
  }

  /**
   * Difference to an operator, or to a tensor or scalar acting by multiplication.
   *
   * @param other - An operator, giving `x -> this(x) - other(x)`, or a tensor or scalar, giving
   *   `x -> this(x) - other * x`. For a `LinearOperatorMatrix` this operator is added to the diagonal of the negated
   *   matrix.
   * @returns The difference as an operator.
   */
  override sub(other: LinearOperator | Operand): LinearOperator
  override sub(other: LinearOperatorMatrix): LinearOperatorMatrix
  override sub(other: Operator<[Tensor]>): Operator<[Tensor]>
  override sub(other: Operator<[Tensor]> | LinearOperatorMatrix | Operand): unknown {
    if (other instanceof ZeroOp) return this
    if (other instanceof LinearOperatorMatrix) return other.neg().add(this)
    if (other instanceof Operator) return this.add(other.neg())
    return this.add(new IdentityOp().rmul(other).neg())
  }

  /**
   * Multiplication of the input with a tensor or scalar: `x -> this(other * x)`, the Python `self * other`.
   *
   * @param other - The factor. The number `0` gives a `ZeroOp` and the number `1` this operator itself.
   * @returns The linear operator applied to the scaled input.
   */
  override mul(other: Operand): LinearOperator {
    if (other === 0) return new ZeroOp()
    if (other === 1) return this
    return new LinearOperatorElementwiseProductLeft(this, other)
  }

  /**
   * Multiplication of the output with a tensor or scalar: `x -> other * this(x)`, the Python `other * self`.
   *
   * @param other - The factor. The number `0` gives a `ZeroOp` and the number `1` this operator itself.
   * @returns The scaled linear operator.
   */
  override rmul(other: Operand): LinearOperator {
    if (other === 0) return new ZeroOp()
    if (other === 1) return this
    return new LinearOperatorElementwiseProductRight(this, other)
  }

  /** The negated operator `x -> -this(x)`. */
  override neg(): LinearOperator {
    return this.rmul(-1)
  }

  /**
   * Stack horizontally to an operator matrix with one row and two columns, the Python `self | other`.
   *
   * @param other - The operator of the second column.
   * @returns The matrix `(x1, x2) -> [this(x1) + other(x2)]`. Its `forward` returns a list with one tensor.
   */
  hstack(other: LinearOperator): LinearOperatorMatrix {
    return new LinearOperatorMatrix([[this, other]])
  }

  /**
   * Stack vertically to an operator matrix with two rows and one column, the Python `self % other`.
   *
   * @param other - The operator of the second row.
   * @returns The matrix `x -> [this(x), other(x)]`.
   */
  vstack(other: LinearOperator): LinearOperatorMatrix {
    return new LinearOperatorMatrix([[this], [other]])
  }
}

/** Base class of operators that are their own adjoint, e.g. Gram operators. Subclasses implement `forward`. */
export abstract class SelfAdjointOperator extends LinearOperator {
  /** Apply the operator, which is self-adjoint. */
  adjoint(y: Tensor): Tensor {
    return this.forward(y)
  }

  /** The adjoint, which is the operator itself. */
  override get H(): this {
    return this
  }
}

/**
 * Composition `x -> operator1(operator2(x))` of two linear operators.
 *
 * Usually created by `operator1.compose(operator2)`.
 */
export class LinearOperatorComposition extends LinearOperator {
  /** The outer operator, applied second in the forward. */
  readonly operator1: LinearOperator
  /** The inner operator, applied first in the forward. */
  readonly operator2: LinearOperator

  /**
   * @param operator1 - The outer operator.
   * @param operator2 - The inner operator.
   */
  constructor(operator1: LinearOperator, operator2: LinearOperator) {
    super()
    this.operator1 = operator1
    this.operator2 = operator2
  }

  /**
   * Apply `operator2` and then `operator1`.
   *
   * @param x - A tensor of the domain of `operator2`.
   * @returns `operator1(operator2(x))`.
   */
  forward(x: Tensor): Tensor {
    return tidy(() => this.operator1.forward(this.operator2.forward(x)))
  }

  /**
   * Apply the adjoint of the composition, which is the composition `operator2.H(operator1.H(y))` of the adjoints in
   * reverse order.
   *
   * @param y - A tensor of the range of `operator1`.
   * @returns A tensor of the domain of `operator2`.
   */
  adjoint(y: Tensor): Tensor {
    return tidy(() => this.operator2.adjoint(this.operator1.adjoint(y)))
  }

  /**
   * The Gram operator `operator2.H @ operator1.gram @ operator2`, which uses the Gram operator of the outer operator.
   */
  override get gram(): LinearOperator {
    return this.operator2.H.compose(this.operator1.gram).compose(this.operator2)
  }
}

/**
 * Sum `x -> operator1(x) + operator2(x) + ...` of linear operators.
 *
 * Usually created by `operator1.add(operator2)`.
 */
export class LinearOperatorSum extends LinearOperator {
  /** The summands. A sum that is passed in as a summand is replaced by its summands. */
  readonly operators: LinearOperator[]

  /** @param operators - The linear operators to add. They are all applied to the same input. */
  constructor(...operators: LinearOperator[]) {
    super()
    this.operators = operators.flatMap((op) => (op instanceof LinearOperatorSum ? op.operators : [op]))
  }

  /**
   * Apply each summand to `x` and add the results.
   *
   * @param x - The input of all summands.
   * @returns The sum of the outputs, which have to broadcast.
   */
  forward(x: Tensor): Tensor {
    return this.operators.map((op) => op.forward(x)).reduce((a, b) => a.add(b))
  }

  /**
   * Apply the adjoint of the sum, which is the sum of the adjoints of the summands.
   *
   * @param y - The input of all adjoints.
   * @returns The sum of the adjoints of the summands applied to `y`.
   */
  adjoint(y: Tensor): Tensor {
    return this.operators.map((op) => op.adjoint(y)).reduce((a, b) => a.add(b))
  }
}

/**
 * Multiplication of the output of a linear operator with a tensor or scalar: `x -> scalar * operator(x)`.
 *
 * Usually created by `operator.rmul(scalar)`.
 */
export class LinearOperatorElementwiseProductRight extends LinearOperator {
  /** The operator that is applied first. */
  readonly operator: LinearOperator
  /** The tensor or scalar the output is multiplied with. */
  readonly scalar: Operand

  /**
   * @param operator - The linear operator to scale.
   * @param scalar - The tensor or scalar the output is multiplied with.
   */
  constructor(operator: LinearOperator, scalar: Operand) {
    super()
    this.operator = operator
    this.scalar = scalar
  }

  /**
   * Apply the operator and multiply its output with `scalar`.
   *
   * @param x - The input of the operator.
   * @returns `scalar * operator(x)`.
   */
  forward(x: Tensor): Tensor {
    return this.operator.forward(x).mul(this.scalar)
  }

  /**
   * Apply the adjoint `y -> operator.H(conj(scalar) * y)`.
   *
   * @param y - A tensor of the range of the operator.
   * @returns The adjoint of the operator applied to `y` times the complex conjugate of `scalar`.
   */
  adjoint(y: Tensor): Tensor {
    return this.operator.adjoint(y.mul(conj(this.scalar)))
  }

  /**
   * The Gram operator.
   *
   * For a scalar, or a tensor with one element, it is `|scalar|^2 * operator.gram`. A tensor with more elements cannot
   * be moved outside the operator, and the Gram operator is `operator.H @ (|scalar|^2 * operator)`.
   */
  override get gram(): LinearOperator {
    const scalar = this.scalar
    if (scalar instanceof Tensor) {
      const factor = scalar.conj().mul(scalar)
      // only scalars can be moved outside the linear operator
      if (scalar.size > 1) return this.operator.H.compose(this.operator.rmul(factor))
      return this.operator.gram.rmul(factor)
    }
    return this.operator.gram.rmul(toComplex(scalar).abs() ** 2)
  }
}

/**
 * Multiplication of the input of a linear operator with a tensor or scalar: `x -> operator(scalar * x)`.
 *
 * Usually created by `operator.mul(scalar)`.
 */
export class LinearOperatorElementwiseProductLeft extends LinearOperator {
  /** The operator that is applied to the scaled input. */
  readonly operator: LinearOperator
  /** The tensor or scalar the input is multiplied with. */
  readonly scalar: Operand

  /**
   * @param operator - The linear operator to apply to the scaled input.
   * @param scalar - The tensor or scalar the input is multiplied with.
   */
  constructor(operator: LinearOperator, scalar: Operand) {
    super()
    this.operator = operator
    this.scalar = scalar
  }

  /**
   * Multiply `x` with `scalar` and apply the operator.
   *
   * @param x - The input to scale.
   * @returns `operator(scalar * x)`.
   */
  forward(x: Tensor): Tensor {
    return this.operator.forward(x.mul(this.scalar))
  }

  /**
   * Apply the adjoint `y -> conj(scalar) * operator.H(y)`.
   *
   * @param y - A tensor of the range of the operator.
   * @returns The adjoint of the operator applied to `y`, times the complex conjugate of `scalar`.
   */
  adjoint(y: Tensor): Tensor {
    return this.operator.adjoint(y).mul(conj(this.scalar))
  }

  /** The Gram operator `x -> conj(scalar) * operator.gram(scalar * x)`. */
  override get gram(): LinearOperator {
    return this.operator.gram.mul(this.scalar).rmul(conj(this.scalar))
  }
}

/**
 * Adjoint of a linear operator: its `forward` is the `adjoint` of the operator and its `adjoint` the `forward`.
 *
 * Usually created by `operator.H`.
 */
export class AdjointLinearOperator extends LinearOperator {
  /** The operator this is the adjoint of. */
  readonly operator: LinearOperator

  /** @param operator - The operator to take the adjoint of. */
  constructor(operator: LinearOperator) {
    super()
    this.operator = operator
  }

  /**
   * Apply the adjoint of the original operator.
   *
   * @param x - A tensor of the range of the original operator.
   * @returns `operator.adjoint(x)`.
   */
  forward(x: Tensor): Tensor {
    return this.operator.adjoint(x)
  }

  /**
   * Apply the forward of the original operator.
   *
   * @param y - A tensor of the domain of the original operator.
   * @returns `operator.forward(y)`.
   */
  adjoint(y: Tensor): Tensor {
    return this.operator.forward(y)
  }

  /** The original operator. */
  override get H(): LinearOperator {
    return this.operator
  }
}

/**
 * The identity `x -> x`, a linear operator that returns its input unchanged. It is the neutral element of composition.
 */
export class IdentityOp extends LinearOperator {
  /** Return `x` unchanged. The result is the same tensor, not a copy. */
  forward(x: Tensor): Tensor {
    return x
  }

  /** Return `y` unchanged, as the identity is self-adjoint. */
  adjoint(y: Tensor): Tensor {
    return y
  }

  /** The adjoint, which is the identity itself. */
  override get H(): LinearOperator {
    return this
  }

  /** The Gram operator, which is the identity itself. */
  override get gram(): LinearOperator {
    return this
  }
}

/**
 * The zero operator `x -> 0`, neutral element of addition.
 *
 * Returns zeros in the shape of the input if `keepShape` is set, and else a scalar zero, which broadcasts and saves
 * memory and computation. Sums with other operators drop the zero operator, and products with a zero operator that does
 * not keep the shape are a zero operator.
 */
export class ZeroOp extends LinearOperator {
  /** Whether the output has the shape of the input instead of being a scalar. */
  readonly keepShape: boolean

  /**
   * @param keepShape - Return zeros in the shape of the input instead of a scalar zero. If the returned shape does not
   *   matter, as it broadcasts, leave it `false`.
   */
  constructor(keepShape = false) {
    super()
    this.keepShape = keepShape
  }

  /**
   * Return zeros.
   *
   * @param x - The input. Only its shape and dtype are used.
   * @returns Zeros of the dtype of `x`: in the shape of `x` with `keepShape`, else a scalar.
   */
  forward(x: Tensor): Tensor {
    return zeros(this.keepShape ? x.shape : [], x.dtype)
  }

  /**
   * Return zeros, as the zero operator is self-adjoint.
   *
   * @param y - The input. Only its shape and dtype are used.
   * @returns Zeros of the dtype of `y`: in the shape of `y` with `keepShape`, else a scalar.
   */
  adjoint(y: Tensor): Tensor {
    return this.forward(y)
  }

  /** The adjoint, which is the zero operator itself. */
  override get H(): LinearOperator {
    return this
  }
}
