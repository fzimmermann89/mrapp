import { adjointPadNd, conv, convTranspose, normalizeDim, padNd } from '../tensor/index.ts'
import type { PadMode, Tensor } from '../tensor/index.ts'
import { LinearOperator } from './LinearOperator.ts'

export interface ConvolutionOpOptions {
  /** Spatial dimensions, in the order of the spatial dimensions of the kernel. By default the last ones. */
  dims?: readonly number[]
  /** Dimension of the input and output channels, distinct from `dims`. */
  channelDim?: number
  /** Cross-correlation as in PyTorch (default). `false` gives the mathematical convolution with a reversed kernel. */
  correlation?: boolean
  /** Boundary padding: zeros (`'constant'`), mirrored, repeated edge or periodic values. */
  padMode?: PadMode
}

/**
 * N-dimensional convolution or cross-correlation filter bank that keeps the spatial sizes.
 *
 * The kernel has shape `(outChannels, inChannels, *kernelSize)` with odd spatial sizes. The forward operator maps
 * `inChannels` to `outChannels` along `channelDim` as `out[o] = sum_i kernel[o, i] * x[i]`, after extending `x`
 * by half the kernel size according to `padMode`. The kernel is not conjugated. The adjoint is the Hermitian
 * adjoint including the padding.
 */
export class ConvolutionOp extends LinearOperator {
  /** Kernel with shape `(outChannels, inChannels, *kernelSize)`. */
  readonly kernel: Tensor
  readonly dims: readonly number[]
  readonly channelDim: number
  readonly correlation: boolean
  readonly padMode: PadMode
  private readonly pad: [number, number][]

  constructor(kernel: Tensor, options: ConvolutionOpOptions = {}) {
    super()
    if (kernel.rank < 3 || kernel.shape.slice(0, 2).includes(0)) {
      throw new Error('kernel must have shape (outChannels, inChannels, *kernelSize) with positive channels')
    }
    if (kernel.shape.slice(2).some((size) => size % 2 === 0)) throw new Error('Spatial kernel sizes must be positive and odd')
    const { dims = kernel.shape.slice(2).map((_, j) => 2 + j - kernel.rank), channelDim = 0, correlation = true, padMode = 'circular' } = options
    if (!['constant', 'reflect', 'replicate', 'circular'].includes(padMode)) {
      throw new Error("padMode must be 'constant', 'reflect', 'replicate', or 'circular'")
    }
    if (dims.length !== kernel.rank - 2) throw new Error('dims must contain one axis per spatial kernel dimension')
    this.kernel = kernel
    this.dims = dims
    this.channelDim = channelDim
    this.correlation = correlation
    this.padMode = padMode
    this.pad = kernel.shape.slice(2).map((size) => [size >> 1, size >> 1])
  }

  /** The kernel as used by the cross-correlation and the checked layout of `x` with `channels` channels. */
  private setup(x: Tensor, channels: number, message: string): [Tensor, { dims: number[]; channelDim: number }] {
    const dims = this.dims.map((d) => normalizeDim(d, x.rank))
    const channelDim = normalizeDim(this.channelDim, x.rank)
    if (dims.includes(channelDim)) throw new Error('channelDim must be distinct from the spatial axes')
    if (x.shape[channelDim] !== channels) throw new Error(message)
    let weight = this.kernel
    if (!this.correlation) weight = weight.flip(this.pad.map((_, j) => 2 + j))
    return [weight, { dims, channelDim }]
  }

  /** Apply the filter bank to `x` with `kernel.shape[1]` channels along `channelDim`. */
  forward(x: Tensor): Tensor {
    const [weight, layout] = this.setup(x, this.kernel.shape[1], 'Input channel size must match kernel.shape[1]')
    if (this.padMode === 'constant') return conv(x, weight, { ...layout, padding: this.pad })
    return conv(padNd(x, this.pad, { dims: layout.dims, mode: this.padMode }), weight, layout)
  }

  /** Apply the Hermitian adjoint to `y` with `kernel.shape[0]` channels along `channelDim`. */
  adjoint(y: Tensor): Tensor {
    const [weight, layout] = this.setup(y, this.kernel.shape[0], 'Adjoint input channel size must match kernel.shape[0]')
    const outputSize = layout.dims.map((d) => y.shape[d])
    if (this.padMode === 'constant') return convTranspose(y, weight.conj(), { ...layout, padding: this.pad, outputSize })
    const padded = convTranspose(y, weight.conj(), layout)
    return adjointPadNd(padded, this.pad, { dims: layout.dims, mode: this.padMode })
  }
}
