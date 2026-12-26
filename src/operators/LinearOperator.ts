import { Tensor, broadcastTensors, conj, item, noGrad, record, step, tensor, tidy, toComplex, where, zeros } from '../tensor/index.ts'
import type { Operand } from '../tensor/index.ts'
import { LinearOperatorMatrix } from './LinearOperatorMatrix.ts'
import { Operator, OperatorComposition, OperatorSum } from './Operator.ts'
import type { Output } from './Operator.ts'

type Apply = (x: Tensor) => Tensor

/** `forward(x)` whose derivative is `adjoint`, so that autograd does not look into the implementation. */
function withAdjointAsBackward(forward: Apply, adjoint: Apply): Apply {
  return (x) =>
    record(
      noGrad(() => forward(x)),
      [x],
      (grad) => [withAdjointAsBackward(adjoint, forward)(grad)],
      [],
    )
}

export interface OperatorNormOptions {
  /** Maximum number of power iterations. */
  maxIterations?: number
  /** Relative change of the estimate below which the iteration stops. */
  relativeTolerance?: number
  /** Absolute change of the estimate below which the iteration stops. */
  absoluteTolerance?: number
  /** Called with the estimate after each iteration. */
  callback?: (norm: Tensor) => void
}

/**
 * Linear operator with an adjoint.
 *
 * Subclasses implement `forward` and `adjoint`. A subclass that sets `static adjointAsBackward = true` uses its
 * adjoint as the derivative of its forward and the other way round, instead of differentiating the implementation.
 */
export abstract class LinearOperator extends Operator<[Tensor]> {
  static adjointAsBackward = false

  constructor() {
    super()
    if ((this.constructor as typeof LinearOperator).adjointAsBackward) {
      const forward: Apply = (x) => Object.getPrototypeOf(this).forward.call(this, x)
      const adjoint: Apply = (y) => Object.getPrototypeOf(this).adjoint.call(this, y)
      this.forward = withAdjointAsBackward(forward, adjoint)
      this.adjoint = withAdjointAsBackward(adjoint, forward)
    }
  }

  /** Apply the adjoint operator. */
  abstract adjoint(y: Tensor): Tensor

  /** The adjoint operator. */
  get H(): LinearOperator {
    return new AdjointLinearOperator(this)
  }

  /** The self-adjoint Gram operator `H @ this`. */
  get gram(): LinearOperator {
    return this.H.compose(this)
  }

  /**
   * Operator norm by power iteration.
   *
   * `dims` are the dimensions the operator acts on. With `undefined` all dimensions form one vector and a single
   * norm is returned; otherwise the remaining dimensions are batches with one norm each. The result keeps the
   * reduced dimensions with size one, so it multiplies with `initialValue`.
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

  /** Composition `x -> this(other(x))`. Linear if `other` is linear. */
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

  /** Sum with an operator, or with a tensor or scalar acting by multiplication: `x -> this(x) + other * x`. */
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

  override sub(other: LinearOperator | Operand): LinearOperator
  override sub(other: LinearOperatorMatrix): LinearOperatorMatrix
  override sub(other: Operator<[Tensor]>): Operator<[Tensor]>
  override sub(other: Operator<[Tensor]> | LinearOperatorMatrix | Operand): unknown {
    if (other instanceof ZeroOp) return this
    if (other instanceof LinearOperatorMatrix) return other.neg().add(this)
    if (other instanceof Operator) return this.add(other.neg())
    return this.add(new IdentityOp().rmul(other).neg())
  }

  /** `x -> this(other * x)`. */
  override mul(other: Operand): LinearOperator {
    if (other === 0) return new ZeroOp()
    if (other === 1) return this
    return new LinearOperatorElementwiseProductLeft(this, other)
  }

  /** `x -> other * this(x)`. */
  override rmul(other: Operand): LinearOperator {
    if (other === 0) return new ZeroOp()
    if (other === 1) return this
    return new LinearOperatorElementwiseProductRight(this, other)
  }

  override neg(): LinearOperator {
    return this.rmul(-1)
  }

  /** Stack horizontally to an operator matrix with one row: `(x1, x2) -> this(x1) + other(x2)`, the Python `|`. */
  hstack(other: LinearOperator): LinearOperatorMatrix {
    return new LinearOperatorMatrix([[this, other]])
  }

  /** Stack vertically to an operator matrix with one column: `x -> (this(x), other(x))`, the Python `%`. */
  vstack(other: LinearOperator): LinearOperatorMatrix {
    return new LinearOperatorMatrix([[this], [other]])
  }
}

/** `x -> operator1(operator2(x))` for linear operators. */
export class LinearOperatorComposition extends LinearOperator {
  readonly operator1: LinearOperator
  readonly operator2: LinearOperator

  constructor(operator1: LinearOperator, operator2: LinearOperator) {
    super()
    this.operator1 = operator1
    this.operator2 = operator2
  }

  forward(x: Tensor): Tensor {
    return this.operator1.forward(this.operator2.forward(x))
  }

  adjoint(y: Tensor): Tensor {
    return this.operator2.adjoint(this.operator1.adjoint(y))
  }

  override get gram(): LinearOperator {
    return this.operator2.H.compose(this.operator1.gram).compose(this.operator2)
  }
}

/** Sum of linear operators. */
export class LinearOperatorSum extends LinearOperator {
  readonly operators: LinearOperator[]

  constructor(...operators: LinearOperator[]) {
    super()
    this.operators = operators.flatMap((op) => (op instanceof LinearOperatorSum ? op.operators : [op]))
  }

  forward(x: Tensor): Tensor {
    return this.operators.map((op) => op.forward(x)).reduce((a, b) => a.add(b))
  }

  adjoint(y: Tensor): Tensor {
    return this.operators.map((op) => op.adjoint(y)).reduce((a, b) => a.add(b))
  }
}

/** `x -> scalar * operator(x)`. */
export class LinearOperatorElementwiseProductRight extends LinearOperator {
  readonly operator: LinearOperator
  readonly scalar: Operand

  constructor(operator: LinearOperator, scalar: Operand) {
    super()
    this.operator = operator
    this.scalar = scalar
  }

  forward(x: Tensor): Tensor {
    return this.operator.forward(x).mul(this.scalar)
  }

  adjoint(y: Tensor): Tensor {
    return this.operator.adjoint(y.mul(conj(this.scalar)))
  }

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

/** `x -> operator(scalar * x)`. */
export class LinearOperatorElementwiseProductLeft extends LinearOperator {
  readonly operator: LinearOperator
  readonly scalar: Operand

  constructor(operator: LinearOperator, scalar: Operand) {
    super()
    this.operator = operator
    this.scalar = scalar
  }

  forward(x: Tensor): Tensor {
    return this.operator.forward(x.mul(this.scalar))
  }

  adjoint(y: Tensor): Tensor {
    return this.operator.adjoint(y).mul(conj(this.scalar))
  }

  override get gram(): LinearOperator {
    return this.operator.gram.mul(this.scalar).rmul(conj(this.scalar))
  }
}

/** Adjoint of a linear operator. */
export class AdjointLinearOperator extends LinearOperator {
  readonly operator: LinearOperator

  constructor(operator: LinearOperator) {
    super()
    this.operator = operator
  }

  forward(x: Tensor): Tensor {
    return this.operator.adjoint(x)
  }

  adjoint(y: Tensor): Tensor {
    return this.operator.forward(y)
  }

  override get H(): LinearOperator {
    return this.operator
  }
}

/** The identity `x -> x`, neutral element of composition. */
export class IdentityOp extends LinearOperator {
  forward(x: Tensor): Tensor {
    return x
  }

  adjoint(y: Tensor): Tensor {
    return y
  }

  override get H(): LinearOperator {
    return this
  }

  override get gram(): LinearOperator {
    return this
  }
}

/**
 * The zero operator `x -> 0`, neutral element of addition.
 *
 * Returns zeros in the shape of the input if `keepShape` is set, and else a scalar zero, which broadcasts and
 * saves memory and computation.
 */
export class ZeroOp extends LinearOperator {
  readonly keepShape: boolean

  constructor(keepShape = false) {
    super()
    this.keepShape = keepShape
  }

  forward(x: Tensor): Tensor {
    return zeros(this.keepShape ? x.shape : [], x.dtype)
  }

  adjoint(y: Tensor): Tensor {
    return this.forward(y)
  }

  override get H(): LinearOperator {
    return this
  }
}
