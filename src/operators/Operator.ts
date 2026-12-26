import { Tensor } from '../tensor/index.ts'
import type { Operand } from '../tensor/index.ts'

/** What an operator returns: one tensor, or a list of tensors if it has several outputs. */
export type Output = Tensor | Tensor[]

/** What can be passed on to an operator with the inputs `In`: a list of tensors, or one tensor if it takes one. */
type Feeds<In extends Tensor[]> = Tensor[] | ([Tensor] extends In ? Tensor : never)

/**
 * The outputs of an operator as a list.
 *
 * @param y - What `forward` returned: one tensor or a list of tensors.
 * @returns `y` itself if it is a list, else a list with `y` as its only element.
 */
export const outputs = (y: Output): Tensor[] => [y].flat()

/**
 * The list `ys` as the output of an operator that returns `like`: its only tensor if `like` is one tensor.
 *
 * @param like - An output of the operator, used only to tell one tensor from a list.
 * @param ys - The tensors to return.
 * @returns `ys` if `like` is a list, else `ys[0]`.
 */
export const outputLike = <Out extends Output>(like: Out, ys: Tensor[]): Out => (Array.isArray(like) ? ys : ys[0]) as Out

/** `f` applied to the output of an operator, or to each of its outputs. */
const mapOutput = <Out extends Output>(y: Out, f: (y: Tensor, k: number) => Tensor): Out => outputLike(y, outputs(y).map(f))

/**
 * General operator mapping one or more tensors to one tensor, or to a list of tensors if it has several outputs.
 *
 * The type parameter `In` lists the inputs of `forward` and `Out` is what it returns: `Tensor` for an operator with one
 * output and `Tensor[]` for an operator with several. Subclasses implement `forward`.
 *
 * Operators are applied with `forward` and combined with `compose` (composition), `add`, `sub`, `mul`, `rmul` and
 * `neg`, which stand in for the Python operators `@`, `+`, `-`, `*` and unary `-`. The combinations are lazy: they
 * return a new operator and compute nothing until that operator is applied.
 */
export abstract class Operator<In extends Tensor[] = Tensor[], Out extends Output = Tensor> {
  /**
   * Apply the operator.
   *
   * @param args - The input tensors.
   * @returns The output tensor, or the list of output tensors of an operator with several outputs.
   */
  abstract forward(...args: In): Out

  /**
   * Composition `x -> this(other(x))`, the Python `self @ other`.
   *
   * @param other - The operator that is applied first. If it returns a list of tensors, the list is spread to the
   *   inputs of this operator.
   * @returns The composed operator, with the inputs of `other` and the outputs of this operator.
   */
  compose<In2 extends Tensor[]>(other: Operator<In2, Feeds<In>>): Operator<In2, Out> {
    return new OperatorComposition(this, other)
  }

  /**
   * Sum with an operator, or with a tensor or scalar acting by multiplication.
   *
   * @param other - An operator with the same inputs and outputs, giving `x -> this(x) + other(x)`, or a tensor or
   *   scalar, giving `x -> this(x) + other * x`. The latter needs an operator with as many outputs as inputs, and
   *   `other * x_k` is added to output `k`.
   * @returns The sum as an operator.
   */
  add(other: Operator<In, Out> | Operand): Operator<In, Out> {
    if (other instanceof Operator) return new OperatorSum(this, other)
    return new OperatorSum(this, scaledIdentity<In, Out>(other))
  }

  /**
   * Difference to an operator, or to a tensor or scalar acting by multiplication.
   *
   * @param other - An operator with the same inputs and outputs, giving `x -> this(x) - other(x)`, or a tensor or
   *   scalar, giving `x -> this(x) - other * x`. The latter needs an operator with as many outputs as inputs.
   * @returns The difference as an operator.
   */
  sub(other: Operator<In, Out> | Operand): Operator<In, Out> {
    if (other instanceof Operator) return this.add(other.neg())
    return this.add(scaledIdentity<In, Out>(other).neg())
  }

  /**
   * Multiplication of the inputs with a tensor or scalar: `x -> this(x * other)`, the Python `self * other`.
   *
   * @param other - The factor. Each input is multiplied with it, so it has to broadcast with all of them.
   * @returns The operator applied to the scaled inputs.
   */
  mul(other: Operand): Operator<In, Out> {
    return new OperatorElementwiseProductLeft(this, other)
  }

  /**
   * Multiplication of the outputs with a tensor or scalar: `x -> other * this(x)`, the Python `other * self`.
   *
   * @param other - The factor. Each output is multiplied with it, so it has to broadcast with all of them.
   * @returns The scaled operator.
   */
  rmul(other: Operand): Operator<In, Out> {
    return new OperatorElementwiseProductRight(this, other)
  }

  /** The negated operator `x -> -this(x)`. */
  neg(): Operator<In, Out> {
    return this.rmul(-1)
  }
}

/**
 * Composition `x -> operator1(operator2(x))` of two operators.
 *
 * Usually created by `operator1.compose(operator2)`.
 */
export class OperatorComposition<In extends Tensor[], Mid extends Tensor[], Out extends Output> extends Operator<In, Out> {
  /** The outer operator, applied second. */
  readonly operator1: Operator<Mid, Out>
  /** The inner operator, applied first. */
  readonly operator2: Operator<In, Feeds<Mid>>

  /**
   * @param operator1 - The outer operator.
   * @param operator2 - The inner operator. Its output, one tensor or a list, is passed on as the inputs of `operator1`.
   */
  constructor(operator1: Operator<Mid, Out>, operator2: Operator<In, Feeds<Mid>>) {
    super()
    this.operator1 = operator1
    this.operator2 = operator2
  }

  /**
   * Apply the inner operator to `args` and the outer operator to its outputs.
   *
   * @param args - The inputs of the inner operator.
   * @returns The output of the outer operator.
   */
  forward(...args: In): Out {
    return this.operator1.forward(...(outputs(this.operator2.forward(...args)) as Mid))
  }
}

/**
 * Sum `x -> operator1(x) + operator2(x) + ...` of operators with the same inputs and outputs.
 *
 * Usually created by `operator1.add(operator2)`.
 */
export class OperatorSum<In extends Tensor[], Out extends Output> extends Operator<In, Out> {
  /** The summands. A sum that is passed in as a summand is replaced by its summands. */
  readonly operators: Operator<In, Out>[]

  /**
   * @param operators - The operators to add. They are all applied to the same inputs and need the same number of
   *   outputs.
   */
  constructor(...operators: Operator<In, Out>[]) {
    super()
    this.operators = operators.flatMap((op) => (op instanceof OperatorSum ? op.operators : [op]))
  }

  /**
   * Apply each summand to `args` and add the results output by output.
   *
   * @param args - The inputs, passed to each summand.
   * @returns The sum of the outputs of the summands, which have to broadcast.
   * @throws If the summands return different numbers of outputs.
   */
  forward(...args: In): Out {
    return this.operators
      .map((op) => op.forward(...args))
      .reduce((a, b) => {
        if (outputs(a).length !== outputs(b).length) throw new Error('The operators of a sum need the same number of outputs.')
        return mapOutput(a, (x, k) => x.add(outputs(b)[k]))
      })
  }
}

/**
 * Multiplication of the outputs of an operator with a tensor or scalar: `x -> scalar * operator(x)`.
 *
 * Usually created by `operator.rmul(scalar)`.
 */
export class OperatorElementwiseProductRight<In extends Tensor[], Out extends Output> extends Operator<In, Out> {
  /** The operator that is applied first. */
  readonly operator: Operator<In, Out>
  /** The tensor or scalar each output is multiplied with. */
  readonly scalar: Operand

  /**
   * @param operator - The operator to scale.
   * @param scalar - The tensor or scalar each output is multiplied with.
   */
  constructor(operator: Operator<In, Out>, scalar: Operand) {
    super()
    this.operator = operator
    this.scalar = scalar
  }

  /**
   * Apply the operator and multiply each of its outputs with `scalar`.
   *
   * @param args - The inputs of the operator.
   * @returns The scaled outputs.
   */
  forward(...args: In): Out {
    return mapOutput(this.operator.forward(...args), (y) => y.mul(this.scalar))
  }
}

/**
 * Multiplication of the inputs of an operator with a tensor or scalar: `x -> operator(scalar * x)`.
 *
 * Usually created by `operator.mul(scalar)`.
 */
export class OperatorElementwiseProductLeft<In extends Tensor[], Out extends Output> extends Operator<In, Out> {
  /** The operator that is applied to the scaled inputs. */
  readonly operator: Operator<In, Out>
  /** The tensor or scalar each input is multiplied with. */
  readonly scalar: Operand

  /**
   * @param operator - The operator to apply to the scaled inputs.
   * @param scalar - The tensor or scalar each input is multiplied with.
   */
  constructor(operator: Operator<In, Out>, scalar: Operand) {
    super()
    this.operator = operator
    this.scalar = scalar
  }

  /**
   * Multiply each input with `scalar` and apply the operator.
   *
   * @param args - The inputs to scale.
   * @returns The output of the operator for the scaled inputs.
   */
  forward(...args: In): Out {
    return this.operator.forward(...(args.map((x) => x.mul(this.scalar)) as In))
  }
}

/** `(x1, x2, ...) -> (scalar * x1, scalar * x2, ...)`, the operator a tensor or scalar stands for in a sum. */
class ScaledIdentity extends Operator<Tensor[], Tensor[]> {
  /** The tensor or scalar each input is multiplied with. */
  readonly scalar: Operand

  /** @param scalar - The tensor or scalar each input is multiplied with. */
  constructor(scalar: Operand) {
    super()
    this.scalar = scalar
  }

  /** Multiply each input with `scalar`. */
  forward(...args: Tensor[]): Tensor[] {
    return args.map((x) => x.mul(this.scalar))
  }
}

/** `ScaledIdentity` as a summand of an operator with the inputs `In` and as many outputs `Out`. */
const scaledIdentity = <In extends Tensor[], Out extends Output>(scalar: Operand): Operator<In, Out> => new ScaledIdentity(scalar) as Operator<Tensor[], Output> as Operator<In, Out>
