import { broadcastTensors, keepCreated, matrixNorm, stack, tidyAsync } from '../tensor/index.ts'
import type { Operand, Tensor } from '../tensor/index.ts'
import { LinearOperator, ZeroOp } from './LinearOperator.ts'
import type { OperatorNormOptions } from './LinearOperator.ts'
import { Operator } from './Operator.ts'
import type { Output } from './Operator.ts'

const isOperand = (x: unknown): x is Operand => !(x instanceof Operator) && !Array.isArray(x)

/**
 * Matrix of linear operators.
 *
 * A matrix with `n` rows and `m` columns maps `m` tensors to `n` tensors: output `i` is the sum over `j` of
 * `operators[i][j]` applied to input `j`. Matrices are built from nested lists, or by stacking operators with
 * `hstack` and `vstack`.
 */
export class LinearOperatorMatrix extends Operator<Tensor[], Tensor[]> {
  readonly operators: LinearOperator[][]
  private cachedGram?: LinearOperatorMatrix

  constructor(operators: LinearOperator[][]) {
    super()
    if (!operators.every((row) => row.length === operators[0].length)) throw new Error('All rows should have the same length.')
    this.operators = operators
  }

  /** Matrix with `operators` on the diagonal and zero operators elsewhere. */
  static fromDiagonal(...operators: LinearOperator[]): LinearOperatorMatrix {
    return new LinearOperatorMatrix(operators.map((op, i) => operators.map((_, j) => (i === j ? op : new ZeroOp()))))
  }

  /** Number of rows and columns. */
  get shape(): [rows: number, columns: number] {
    return [this.operators.length, this.operators[0]?.length ?? 0]
  }

  forward(...x: Tensor[]): Tensor[] {
    if (x.length !== this.shape[1]) {
      throw new Error('Input should be the same number of tensors as the LinearOperatorMatrix has columns.')
    }
    return this.operators.map((row) => row.map((op, j) => op.forward(x[j])).reduce((a, b) => a.add(b)))
  }

  adjoint(...x: Tensor[]): Tensor[] {
    return this.H.forward(...x)
  }

  /** The operator in row `row` and column `column`. */
  at(row: number, column: number): LinearOperator {
    const op = this.operators.at(row)?.at(column)
    if (!op) throw new Error('Index out of range')
    return op
  }

  /** The matrix of the given rows and columns, by default all of them. */
  select(rows?: number[], columns?: number[]): LinearOperatorMatrix {
    const [n, m] = this.shape
    const range = (length: number): number[] => Array.from({ length }, (_, i) => i)
    return new LinearOperatorMatrix((rows ?? range(n)).map((i) => (columns ?? range(m)).map((j) => this.at(i, j))))
  }

  private map(f: (op: LinearOperator, row: number, column: number) => LinearOperator): LinearOperatorMatrix {
    return new LinearOperatorMatrix(this.operators.map((row, i) => row.map((op, j) => f(op, i, j))))
  }

  /** Element-wise sum with a matrix. An operator, tensor or scalar is added to the diagonal of a square matrix. */
  override add(other: LinearOperatorMatrix | Operand): LinearOperatorMatrix
  override add(other: LinearOperator): LinearOperatorMatrix
  override add(other: LinearOperatorMatrix | LinearOperator | Operand): LinearOperatorMatrix {
    if (other instanceof LinearOperatorMatrix) {
      if (this.shape.join() !== other.shape.join()) throw new Error('OperatorMatrix shapes do not match.')
      return this.map((op, i, j) => op.add(other.operators[i][j]))
    }
    if (this.shape[0] !== this.shape[1]) {
      throw new Error('Cannot add a LinearOperator, tensor or scalar to a non-square OperatorMatrix.')
    }
    return this.map((op, i, j) => (i === j ? op.add(other) : op))
  }

  override sub(other: LinearOperatorMatrix | Operand): LinearOperatorMatrix
  override sub(other: LinearOperator): LinearOperatorMatrix
  override sub(other: LinearOperatorMatrix | LinearOperator | Operand): LinearOperatorMatrix {
    if (other instanceof LinearOperatorMatrix) return this.add(other.neg())
    if (other instanceof Operator) return this.add(other.neg())
    return this.add(new ZeroOp().sub(other))
  }

  override neg(): LinearOperatorMatrix {
    return this.rmul(-1)
  }

  /** `(x1, x2, ...) -> this(other1 * x1, other2 * x2, ...)`, with one factor per column or one for all. */
  override mul(other: Operand | Operand[]): LinearOperatorMatrix {
    const factors = isOperand(other) ? this.operators[0].map(() => other) : other
    if (factors.length !== this.shape[1]) throw new Error('Other should have the same length as the operator has columns.')
    return this.map((op, _, j) => op.mul(factors[j]))
  }

  /** Multiplies output `i` by `other[i]`, with one factor per row or one for all. */
  override rmul(other: Operand | Operand[]): LinearOperatorMatrix {
    const factors = isOperand(other) ? this.operators.map(() => other) : other
    if (factors.length !== this.shape[0]) throw new Error('Other should have the same length as the operator has rows.')
    return this.map((op, i) => op.rmul(factors[i]))
  }

  /** `other @ this`: applies the linear operator `other` to each output. */
  rcompose(other: LinearOperator): LinearOperatorMatrix {
    return this.map((op) => other.compose(op))
  }

  /** Composition with a linear operator applied to each input, or the matrix product with another matrix. */
  override compose(other: LinearOperator | LinearOperatorMatrix): LinearOperatorMatrix
  override compose<In2 extends Tensor[]>(other: Operator<In2, Output>): Operator<In2, Tensor[]>
  override compose(other: Operator<Tensor[], Output>): Operator<Tensor[], Tensor[]> {
    if (other instanceof LinearOperator) return this.map((op) => op.compose(other))
    if (!(other instanceof LinearOperatorMatrix)) return super.compose(other)
    if (this.shape[1] !== other.shape[0]) throw new Error('OperatorMatrix shapes do not match.')
    return new LinearOperatorMatrix(this.operators.map((row) => other.operators[0].map((_, j) => row.map((op, k) => op.compose(other.operators[k][j])).reduce((a, b) => a.add(b)))))
  }

  /** The adjoint: the transposed matrix of the adjoint operators. */
  get H(): LinearOperatorMatrix {
    return new LinearOperatorMatrix(this.operators[0].map((_, j) => this.operators.map((row) => row[j].H)))
  }

  /** The Gram matrix `H @ this`, built from the Gram operators of the entries. */
  get gram(): LinearOperatorMatrix {
    if (this.cachedGram) return this.cachedGram
    const [, m] = this.shape
    const sum = (ops: LinearOperator[]): LinearOperator => ops.reduce((a, b) => a.add(b), new ZeroOp())
    const result = Array.from({ length: m }, () => new Array<LinearOperator>(m))
    this.cachedGram = keepCreated(() => {
      for (let j = 0; j < m; j++) {
        result[j][j] = sum(this.operators.map((row) => row[j].gram))
        for (let k = j + 1; k < m; k++) {
          result[j][k] = sum(this.operators.map((row) => row[j].H.compose(row[k])))
          result[k][j] = result[j][k].H
        }
      }
      return new LinearOperatorMatrix(result)
    })
    return this.cachedGram
  }

  /**
   * Upper bound of the operator norm: the spectral norm of the matrix of the operator norms of the entries.
   *
   * `initialValue` holds one tensor per column for the power iterations; `dims` and `options` are those of
   * `LinearOperator.operatorNorm`. The norms of all entries have to broadcast.
   */
  operatorNorm(initialValue: Tensor[], dims?: number[], options: OperatorNormOptions = {}): Promise<Tensor> {
    return tidyAsync(async (own) => {
      if (initialValue.length !== this.shape[1]) throw new Error('Initial value should have the same length as the operator has columns.')
      const norms: Tensor[] = []
      for (const row of this.operators) for (const [j, op] of row.entries()) norms.push(own(await op.operatorNorm(initialValue[j], dims, options)))
      // broadcast, as the domains can have different numbers of dimensions
      return own(() => matrixNorm(stack(broadcastTensors(...norms)).unflatten(0, this.shape).moveaxis([0, 1], [-2, -1]), 2))
    })
  }

  /** Append the columns of `other`, the Python `self | other`. */
  hstack(other: LinearOperator | LinearOperatorMatrix): LinearOperatorMatrix {
    const right = other instanceof LinearOperatorMatrix ? other.operators : [[other]]
    if (right.length !== this.shape[0]) {
      throw new Error(`Shape mismatch in horizontal stacking: cannot stack matrices with ${this.shape[0]} and ${right.length} rows.`)
    }
    return new LinearOperatorMatrix(this.operators.map((row, i) => [...row, ...right[i]]))
  }

  /** Append the rows of `other`, the Python `self % other`. */
  vstack(other: LinearOperator | LinearOperatorMatrix): LinearOperatorMatrix {
    const below = other instanceof LinearOperatorMatrix ? other.operators : [[other]]
    if (below[0].length !== this.shape[1]) {
      throw new Error(`Shape mismatch in vertical stacking: cannot stack matrices with ${this.shape[1]} and ${below[0].length} columns.`)
    }
    return new LinearOperatorMatrix([...this.operators, ...below])
  }
}
