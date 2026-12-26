import type { Tensor } from '../tensor/index.ts'
import { rearrange } from '../utils/rearrange.ts'
import { LinearOperator } from './LinearOperator.ts'

/** Rearranging of axes described by a pattern, see `rearrange`. */
export class RearrangeOp extends LinearOperator {
  readonly forwardPattern: string
  /** The pattern with input and output swapped. */
  readonly adjointPattern: string
  readonly additionalInfo: Readonly<Record<string, number>>

  /**
   * `pattern` describes the forward, e.g. `'... h w -> ... (w h)'`. `additionalInfo` holds sizes of axes, which
   * may be needed for the adjoint, e.g. `{ h: 2, w: 2 }`.
   */
  constructor(pattern: string, additionalInfo: Readonly<Record<string, number>> = {}) {
    super()
    const match = pattern.match(/(.+)->(.+)/)
    if (!match) throw new Error(`pattern should match (.+)->(.+) but got ${pattern}.`)
    this.adjointPattern = `${match[2]}->${match[1]}`
    this.forwardPattern = pattern
    this.additionalInfo = additionalInfo
  }

  forward(x: Tensor): Tensor {
    return rearrange(x, this.forwardPattern, this.additionalInfo)
  }

  adjoint(y: Tensor): Tensor {
    return rearrange(y, this.adjointPattern, this.additionalInfo)
  }
}
