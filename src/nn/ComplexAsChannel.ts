import { isComplex, step, tidy } from '../tensor/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { rearrange } from '../utils/rearrange.ts'

/** A network on real tensors, as `OnnxModel`. */
export interface Module {
  forward(...x: Tensor[]): Tensor[] | Promise<Tensor[]>
}

/**
 * Wrap a real-valued network to treat complex numbers as a channel dimension.
 *
 * Real and imaginary part of each complex input `(batch, channel, *spatial)` become channels,
 * `(batch, 2 * channel, *spatial)`, before the wrapped module is applied; real inputs are passed on unchanged.
 * With `convertBack` the first output of the module, which then needs an even number of channels, is converted
 * back to a complex tensor.
 */
export class ComplexAsChannel {
  readonly module: Module
  readonly convertBack: boolean

  constructor(module: Module, convertBack = true) {
    this.module = module
    this.convertBack = convertBack
  }

  /** Apply the module. */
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
