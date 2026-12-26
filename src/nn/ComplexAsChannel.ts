import { isComplex, step, tidy } from '../tensor/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { rearrange } from '../utils/rearrange.ts'

/** A network on real tensors, as `OnnxModel`. */
export interface Module {
  /** Apply the network to real tensors and return its outputs. */
  forward(...x: Tensor[]): Tensor[] | Promise<Tensor[]>
}

/**
 * Wrap a real-valued network to treat complex numbers as a channel dimension.
 *
 * Real and imaginary part of each complex input `(batch, channel, *spatial)` become channels,
 * `(batch, 2 * channel, *spatial)`, before the wrapped module is applied; real inputs are passed on unchanged.
 * With `convertBack` the first output of the module, which then needs an even number of channels, is converted
 * back to a complex tensor. Further outputs of the module are dropped.
 */
export class ComplexAsChannel {
  /** The wrapped network. */
  readonly module: Module
  /** Whether the output of the network is converted back to a complex tensor. */
  readonly convertBack: boolean

  /**
   * @param module - The network to wrap, e.g. an `OnnxModel`.
   * @param convertBack - Convert the output of the network back to a complex tensor. Default `true`.
   */
  constructor(module: Module, convertBack = true) {
    this.module = module
    this.convertBack = convertBack
  }

  /**
   * Apply the module.
   *
   * @param x - Inputs of the network. Complex inputs have shape `(batch, channel, *spatial)`.
   * @returns The first output of the network: complex of shape `(batch, channel / 2, *spatial)` with
   *   `convertBack`, otherwise as returned by the network.
   */
  async forward(...x: Tensor[]): Promise<Tensor> {
    const real = tidy(() => x.map((c) => (isComplex(c.dtype) ? rearrange(c.viewAsReal(), 'batch channel ... complex -> batch (channel complex) ...') : c)))
    let outputs: Tensor[]
    try {
      outputs = await this.module.forward(...real)
    } finally {
      for (const [k, r] of real.entries()) if (r !== x[k]) r.dispose()
    }
    if (!this.convertBack) return step(outputs, ([y]) => y)
    return step(outputs, ([y]) => rearrange(y, 'batch (channel complex) ... -> batch channel ... complex', { complex: 2 }).contiguous().viewAsComplex())
  }
}
