import { broadcastTensors, keepCreated, matrixNorm, stack, tidyAsync } from '../tensor/index.ts'
import type { Operand, Tensor } from '../tensor/index.ts'
import { LinearOperator, ZeroOp } from './LinearOperator.ts'
import type { OperatorNormOptions } from './LinearOperator.ts'
import { Operator } from './Operator.ts'
import type { Output } from './Operator.ts'

/** Whether `x` is one tensor or scalar and not an operator or a list of factors. */
const isOperand = (x: unknown): x is Operand => !(x instanceof Operator) && !Array.isArray(x)

/**
 * Matrix of linear operators.
 *
 * A matrix with `n` rows and `m` columns maps `m` tensors to `n` tensors: output `i` is the sum over `j` of
 * `operators[i][j]` applied to input `j`. `forward` always returns a list, also for a matrix with one row.
 *
 * Matrices are built from nested lists, or by stacking operators with `hstack` (side by side, the Python `A | B`) and
 * `vstack` (below each other, the Python `A % B`). `at` returns one entry and `select` a submatrix, in place of the
 * Python indexing. Arithmetic with linear operators, tensors and scalars is supported.
 */
export class LinearOperatorMatrix extends Operator<Tensor[], Tensor[]> {
  /** The entries as a list of rows, each a list with one operator per column. */
  readonly operators: LinearOperator[][]
  /** The Gram matrix, kept after its first use. */
  private cachedGram?: LinearOperatorMatrix

  /**
   * @param operators - The rows of the matrix, each a list with one linear operator per column.
   * @throws If the rows differ in length.
   */
  constructor(operators: LinearOperator[][]) {
    super()
    if (!operators.every((row) => row.length === operators[0].length)) throw new Error('All rows should have the same length.')
    this.operators = operators
  }

  /**
   * Create a square matrix with the given operators on the diagonal and zero operators elsewhere, i.e. a block-diagonal
   * operator `(x1, x2, ...) -> [op1(x1), op2(x2), ...]`.
   *
   * @param operators - The operators of the diagonal.
   * @returns The diagonal matrix.
   */
  static fromDiagonal(...operators: LinearOperator[]): LinearOperatorMatrix {
    return new LinearOperatorMatrix(operators.map((op, i) => operators.map((_, j) => (i === j ? op : new ZeroOp()))))
  }

  /** Number of rows and columns. */
  get shape(): [rows: number, columns: number] {
    return [this.operators.length, this.operators[0]?.length ?? 0]
  }

  /**
   * Apply the matrix to one tensor per column.
   *
   * @param x - The input tensors. Their number must match the number of columns.
   * @returns One tensor per row: output `i` is the sum over `j` of `operators[i][j].forward(x[j])`.
   * @throws If the number of inputs differs from the number of columns.
   */
  forward(...x: Tensor[]): Tensor[] {
    if (x.length !== this.shape[1]) {
      throw new Error('Input should be the same number of tensors as the LinearOperatorMatrix has columns.')
    }
    return this.operators.map((row) => row.map((op, j) => op.forward(x[j])).reduce((a, b) => a.add(b)))
  }

  /**
   * Apply the adjoint of the matrix, i.e. `H`, to one tensor per row.
   *
   * @param x - The input tensors. Their number must match the number of rows.
   * @returns One tensor per column: output `k` is the sum over `i` of `operators[i][k].adjoint(x[i])`.
   */
  adjoint(...x: Tensor[]): Tensor[] {
    return this.H.forward(...x)
  }

  /**
   * The operator in one row and column.
   *
   * @param row - Index of the row. Negative values count from the end.
   * @param column - Index of the column. Negative values count from the end.
   * @returns The entry of the matrix.
   * @throws If the index is out of range.
   */
  at(row: number, column: number): LinearOperator {
    const op = this.operators.at(row)?.at(column)
    if (!op) throw new Error('Index out of range')
    return op
  }

  /**
   * The submatrix of the given rows and columns.
   *
   * @param rows - Indices of the rows to keep, in the order of the result. All rows by default.
   * @param columns - Indices of the columns to keep, in the order of the result. All columns by default.
   * @returns The submatrix, which shares its operators with this matrix.
   */
  select(rows?: number[], columns?: number[]): LinearOperatorMatrix {
    const [n, m] = this.shape
    const range = (length: number): number[] => Array.from({ length }, (_, i) => i)
    return new LinearOperatorMatrix((rows ?? range(n)).map((i) => (columns ?? range(m)).map((j) => this.at(i, j))))
  }

  /** The matrix of `f` applied to each entry. */
  private map(f: (op: LinearOperator, row: number, column: number) => LinearOperator): LinearOperatorMatrix {
    return new LinearOperatorMatrix(this.operators.map((row, i) => row.map((op, j) => f(op, i, j))))
  }

  /**
   * Sum with a matrix, a linear operator, a tensor or a scalar.
   *
   * @param other - A matrix of the same shape, which is added entry by entry, or a linear operator, tensor or scalar,
   *   which is added to each entry on the diagonal of a square matrix. A tensor or scalar acts by multiplication, as in
   *   `LinearOperator.add`.
   * @returns The sum as a matrix.
   * @throws If the shapes of the matrices differ or if `other` is not a matrix and this matrix is not square.
   */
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

  /**
   * Difference to a matrix, a linear operator, a tensor or a scalar.
   *
   * @param other - A matrix of the same shape, which is subtracted entry by entry, or a linear operator, tensor or
   *   scalar, which is subtracted from each entry on the diagonal of a square matrix.
   * @returns The difference as a matrix.
   * @throws If the shapes of the matrices differ or if `other` is not a matrix and this matrix is not square.
   */
  override sub(other: LinearOperatorMatrix | Operand): LinearOperatorMatrix
  override sub(other: LinearOperator): LinearOperatorMatrix
  override sub(other: LinearOperatorMatrix | LinearOperator | Operand): LinearOperatorMatrix {
    if (other instanceof LinearOperatorMatrix) return this.add(other.neg())
    if (other instanceof Operator) return this.add(other.neg())
    return this.add(new ZeroOp().sub(other))
  }

  /** The matrix of the negated operators. */
  override neg(): LinearOperatorMatrix {
    return this.rmul(-1)
  }

  /**
   * Multiplication of the inputs with tensors or scalars: `(x1, x2, ...) -> this(other1 * x1, other2 * x2, ...)`.
   *
   * For example `[A, B].mul(c)` is `[A.mul(c), B.mul(c)]`, which maps `(x1, x2)` to `A(c x1) + B(c x2)`.
   *
   * @param other - One factor per column as a list, or one factor for all columns.
   * @returns The matrix with each entry of column `j` multiplied from the right by factor `j`.
   * @throws If the number of factors differs from the number of columns.
   */
  override mul(other: Operand | Operand[]): LinearOperatorMatrix {
    const factors = isOperand(other) ? this.operators[0].map(() => other) : other
    if (factors.length !== this.shape[1]) throw new Error('Other should have the same length as the operator has columns.')
    return this.map((op, _, j) => op.mul(factors[j]))
  }

  /**
   * Multiplication of the outputs with tensors or scalars: output `i` is multiplied by `other[i]`.
   *
   * For example `[A, B].rmul(c)` is `[A.rmul(c), B.rmul(c)]`, which maps `(x1, x2)` to `c A(x1) + c B(x2)`.
   *
   * @param other - One factor per row as a list, or one factor for all rows.
   * @returns The matrix with each entry of row `i` multiplied from the left by factor `i`.
   * @throws If the number of factors differs from the number of rows.
   */
  override rmul(other: Operand | Operand[]): LinearOperatorMatrix {
    const factors = isOperand(other) ? this.operators.map(() => other) : other
    if (factors.length !== this.shape[0]) throw new Error('Other should have the same length as the operator has rows.')
    return this.map((op, i) => op.rmul(factors[i]))
  }

  /**
   * Composition with a linear operator from the left, the Python `other @ self`.
   *
   * @param other - The linear operator that is applied to each output of the matrix.
   * @returns The matrix of `other.compose(entry)` for each entry.
   */
  rcompose(other: LinearOperator): LinearOperatorMatrix {
    return this.map((op) => other.compose(op))
  }

  /**
   * Composition `x -> this(other(x))`, the Python `self @ other`.
   *
   * @param other - A linear operator, which is applied to each input before the matrix; another matrix, which gives the
   *   matrix product with entries `sum_k this[i][k] @ other[k][j]`; or any other operator, whose outputs are the inputs
   *   of the matrix.
   * @returns A matrix for a linear operator or a matrix, else a general operator.
   * @throws If the number of columns of this matrix differs from the number of rows of the matrix `other`.
   */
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

  /**
   * The Gram matrix `H @ this`, a square matrix with one row and column per column of this matrix.
   *
   * The diagonal entries are sums of the Gram operators of the entries of one column, so that fast Gram operators are
   * used. The entries below the diagonal are the adjoints of the entries above it. The result is cached, and tensors it
   * creates on the first call are kept alive.
   */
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
   * Upper bound of the operator norm of the matrix.
   *
   * `LinearOperator.operatorNorm` is called on each entry. The resulting matrix of scalar bounds is combined with the
   * spectral matrix norm, which bounds the norm of the block operator for the product l2-norm on lists of tensors.
   *
   * @param initialValue - One initial value of the power iteration per column.
   * @param dims - The dimensions the operators act on. The other dimensions are batch dimensions. `undefined` means all
   *   dimensions.
   * @param options - Number of iterations, tolerances and callback of the power iterations.
   * @returns The bound of the operator norm. The norms of all entries have to broadcast.
   * @throws If the number of initial values differs from the number of columns.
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

  /**
   * Horizontal stacking: append the columns of `other`, the Python `self | other`.
   *
   * @param other - A linear operator, for a matrix with one row, or a matrix with as many rows as this one.
   * @returns The matrix with the columns of this matrix followed by those of `other`.
   * @throws If the numbers of rows differ.
   */
  hstack(other: LinearOperator | LinearOperatorMatrix): LinearOperatorMatrix {
    const right = other instanceof LinearOperatorMatrix ? other.operators : [[other]]
    if (right.length !== this.shape[0]) {
      throw new Error(`Shape mismatch in horizontal stacking: cannot stack matrices with ${this.shape[0]} and ${right.length} rows.`)
    }
    return new LinearOperatorMatrix(this.operators.map((row, i) => [...row, ...right[i]]))
  }

  /**
   * Vertical stacking: append the rows of `other`, the Python `self % other`.
   *
   * @param other - A linear operator, for a matrix with one column, or a matrix with as many columns as this one.
   * @returns The matrix with the rows of this matrix followed by those of `other`.
   * @throws If the numbers of columns differ.
   */
  vstack(other: LinearOperator | LinearOperatorMatrix): LinearOperatorMatrix {
    const below = other instanceof LinearOperatorMatrix ? other.operators : [[other]]
    if (below[0].length !== this.shape[1]) {
      throw new Error(`Shape mismatch in vertical stacking: cannot stack matrices with ${this.shape[1]} and ${below[0].length} columns.`)
    }
    return new LinearOperatorMatrix([...this.operators, ...below])
  }
}
