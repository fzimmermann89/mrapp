import type { Tensor } from '../tensor/index.ts'
import { rearrange } from '../utils/rearrange.ts'
import { LinearOperator } from './LinearOperator.ts'

/**
 * Linear operator that rearranges axes as described by a pattern in the notation of einops, see `rearrange`.
 *
 * The adjoint applies the pattern with input and output swapped, which is also the inverse.
 */
export class RearrangeOp extends LinearOperator {
  /** The pattern of the forward. */
  readonly forwardPattern: string
  /** The pattern with input and output swapped. */
  readonly adjointPattern: string
  /** Sizes of named axes that the patterns cannot infer. */
  readonly additionalInfo: Readonly<Record<string, number>>

  /**
   * @param pattern - Pattern describing the forward, with space separated names of the axes and input and output
   *   separated by `->`, e.g. `'... h w -> ... (w h)'`.
   * @param additionalInfo - Sizes of named axes. They may be needed for the adjoint, which has to split axes that the
   *   forward merges, e.g. `{ h: 2, w: 2 }`.
   * @throws If the pattern has no `->`.
   */
  constructor(pattern: string, additionalInfo: Readonly<Record<string, number>> = {}) {
    super()
    const match = pattern.match(/(.+)->(.+)/)
    if (!match) throw new Error(`pattern should match (.+)->(.+) but got ${pattern}.`)
    this.adjointPattern = `${match[2]}->${match[1]}`
    this.forwardPattern = pattern
    this.additionalInfo = additionalInfo
  }

  /**
   * Rearrange the input tensor according to the pattern.
   *
   * @param x - The tensor to rearrange, in the layout of the left side of the pattern.
   * @returns The rearranged tensor, in the layout of the right side of the pattern.
   */
  forward(x: Tensor): Tensor {
    return rearrange(x, this.forwardPattern, this.additionalInfo)
  }

  /**
   * Rearrange the input tensor according to the reversed pattern.
   *
   * @param y - The tensor to rearrange, typically an output of `forward`.
   * @returns The tensor in the layout of the left side of the pattern.
   */
  adjoint(y: Tensor): Tensor {
    return rearrange(y, this.adjointPattern, this.additionalInfo)
  }
}
