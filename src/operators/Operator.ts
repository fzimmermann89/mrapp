import { Tensor } from '../tensor/index.ts'
import type { Operand } from '../tensor/index.ts'

/** What an operator returns: one tensor, or a list of tensors if it has several outputs. */
export type Output = Tensor | Tensor[]

/** What can be passed on to an operator with the inputs `In`: a list of tensors, or one tensor if it takes one. */
type Feeds<In extends Tensor[]> = Tensor[] | ([Tensor] extends In ? Tensor : never)

/** The outputs of an operator as a list. */
export const outputs = (y: Output): Tensor[] => [y].flat()

/** The list `ys` as the output of an operator that returns `like`: its only tensor if `like` is one tensor. */
export const outputLike = <Out extends Output>(like: Out, ys: Tensor[]): Out => (Array.isArray(like) ? ys : ys[0]) as Out

/** `f` applied to the output of an operator, or to each of its outputs. */
const mapOutput = <Out extends Output>(y: Out, f: (y: Tensor, k: number) => Tensor): Out => outputLike(y, outputs(y).map(f))

/**
 * General operator mapping one or more tensors to one tensor, or to a list of tensors if it has several outputs.
 *
 * Operators are applied with `forward` and combined with `compose` (composition), `add`, `sub`, `mul`, `rmul`
 * and `neg`, which stand in for the Python operators `@`, `+`, `-`, `*` and unary `-`.
 */
export abstract class Operator<In extends Tensor[] = Tensor[], Out extends Output = Tensor> {
  /** Apply the operator. */
  abstract forward(...args: In): Out

  /** Composition `x -> this(other(x))`, the Python `self @ other`. A list of outputs of `other` is spread to the inputs. */
  compose<In2 extends Tensor[]>(other: Operator<In2, Feeds<In>>): Operator<In2, Out> {
    return new OperatorComposition(this, other)
  }

  /**
   * `x -> this(x) + other(x)` for an operator with the same outputs and `x -> this(x) + other * x` for a tensor or
   * scalar, which needs an operator with as many outputs as inputs.
   */
  add(other: Operator<In, Out> | Operand): Operator<In, Out> {
    if (other instanceof Operator) return new OperatorSum(this, other)
    return new OperatorSum(this, scaledIdentity<In, Out>(other))
  }

  /** `x -> this(x) - other(x)` for an operator and `x -> this(x) - other * x` for a tensor or scalar. */
  sub(other: Operator<In, Out> | Operand): Operator<In, Out> {
    if (other instanceof Operator) return this.add(other.neg())
    return this.add(scaledIdentity<In, Out>(other).neg())
  }

  /** `x -> this(x * other)`, the Python `self * other`. */
  mul(other: Operand): Operator<In, Out> {
    return new OperatorElementwiseProductLeft(this, other)
  }

  /** `x -> other * this(x)`, the Python `other * self`. */
  rmul(other: Operand): Operator<In, Out> {
    return new OperatorElementwiseProductRight(this, other)
  }

  /** `x -> -this(x)`. */
  neg(): Operator<In, Out> {
    return this.rmul(-1)
  }
}

/** `x -> operator1(operator2(x))`. */
export class OperatorComposition<In extends Tensor[], Mid extends Tensor[], Out extends Output> extends Operator<In, Out> {
  readonly operator1: Operator<Mid, Out>
  readonly operator2: Operator<In, Feeds<Mid>>

  constructor(operator1: Operator<Mid, Out>, operator2: Operator<In, Feeds<Mid>>) {
    super()
    this.operator1 = operator1
    this.operator2 = operator2
  }

  forward(...args: In): Out {
    return this.operator1.forward(...(outputs(this.operator2.forward(...args)) as Mid))
  }
}

/** `x -> operator1(x) + operator2(x) + ...`. */
export class OperatorSum<In extends Tensor[], Out extends Output> extends Operator<In, Out> {
  readonly operators: Operator<In, Out>[]

  constructor(...operators: Operator<In, Out>[]) {
    super()
    this.operators = operators.flatMap((op) => (op instanceof OperatorSum ? op.operators : [op]))
  }

  forward(...args: In): Out {
    return this.operators
      .map((op) => op.forward(...args))
      .reduce((a, b) => {
        if (outputs(a).length !== outputs(b).length) throw new Error('The operators of a sum need the same number of outputs.')
        return mapOutput(a, (x, k) => x.add(outputs(b)[k]))
      })
  }
}

/** `x -> scalar * operator(x)`. */
export class OperatorElementwiseProductRight<In extends Tensor[], Out extends Output> extends Operator<In, Out> {
  readonly operator: Operator<In, Out>
  readonly scalar: Operand

  constructor(operator: Operator<In, Out>, scalar: Operand) {
    super()
    this.operator = operator
    this.scalar = scalar
  }

  forward(...args: In): Out {
    return mapOutput(this.operator.forward(...args), (y) => y.mul(this.scalar))
  }
}

/** `x -> operator(scalar * x)`. */
export class OperatorElementwiseProductLeft<In extends Tensor[], Out extends Output> extends Operator<In, Out> {
  readonly operator: Operator<In, Out>
  readonly scalar: Operand

  constructor(operator: Operator<In, Out>, scalar: Operand) {
    super()
    this.operator = operator
    this.scalar = scalar
  }

  forward(...args: In): Out {
    return this.operator.forward(...(args.map((x) => x.mul(this.scalar)) as In))
  }
}

/** `(x1, x2, ...) -> (scalar * x1, scalar * x2, ...)`. */
class ScaledIdentity extends Operator<Tensor[], Tensor[]> {
  readonly scalar: Operand

  constructor(scalar: Operand) {
    super()
    this.scalar = scalar
  }

  forward(...args: Tensor[]): Tensor[] {
    return args.map((x) => x.mul(this.scalar))
  }
}

/** `ScaledIdentity` as a summand of an operator with the inputs `In` and as many outputs `Out`. */
const scaledIdentity = <In extends Tensor[], Out extends Output>(scalar: Operand): Operator<In, Out> => new ScaledIdentity(scalar) as Operator<Tensor[], Output> as Operator<In, Out>
