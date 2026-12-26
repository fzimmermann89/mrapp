import { adjointPadNd, conv, convTranspose, normalizeDim, padNd } from '../tensor/index.ts'
import type { PadMode, Tensor } from '../tensor/index.ts'
import { LinearOperator } from './LinearOperator.ts'

/** Options of `ConvolutionOp`. */
export interface ConvolutionOpOptions {
  /**
   * Spatial dimensions of the input, in the order of the spatial dimensions of the kernel. By default the last ones.
   */
  dims?: readonly number[]
  /** Dimension of the input and output channels, distinct from `dims`. 0 by default. */
  channelDim?: number
  /**
   * Cross-correlation as in PyTorch (default `true`). `false` gives the mathematical convolution with a reversed
   * kernel.
   */
  correlation?: boolean
  /**
   * Boundary padding: zeros (`'constant'`), mirrored (`'reflect'`), repeated edge (`'replicate'`) or periodic
   * (`'circular'`) values. `'circular'` by default.
   */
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
  /** Spatial dimensions of the input, in the order of the spatial dimensions of the kernel. */
  readonly dims: readonly number[]
  /** Dimension of the input and output channels. */
  readonly channelDim: number
  /** Whether the kernel is applied as a cross-correlation instead of a convolution. */
  readonly correlation: boolean
  /** Boundary padding. */
  readonly padMode: PadMode
  /** Padding before and after each spatial dimension: half the size of the kernel. */
  private readonly pad: [number, number][]

  /**
   * @param kernel - Kernel with shape `(outChannels, inChannels, *kernelSize)` and odd spatial sizes.
   * @param options - Dimensions, kind of the filter and boundary padding.
   * @throws If the kernel has no spatial dimension, a channel dimension of size zero or an even spatial size, if
   *   `padMode` is unknown or if `dims` does not hold one dimension per spatial dimension of the kernel.
   */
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

  /**
   * Apply the filter bank.
   *
   * @param x - Input with `kernel.shape[1]` channels along `channelDim`.
   * @returns Output with `kernel.shape[0]` channels along `channelDim` and the spatial sizes of `x`.
   * @throws If the number of channels of `x` does not match the kernel or if `channelDim` is one of `dims`.
   */
  forward(x: Tensor): Tensor {
    const [weight, layout] = this.setup(x, this.kernel.shape[1], 'Input channel size must match kernel.shape[1]')
    if (this.padMode === 'constant') return conv(x, weight, { ...layout, padding: this.pad })
    return conv(padNd(x, this.pad, { dims: layout.dims, mode: this.padMode }), weight, layout)
  }

  /**
   * Apply the Hermitian adjoint of the filter bank, including the adjoint of the padding.
   *
   * @param y - Input with `kernel.shape[0]` channels along `channelDim`.
   * @returns Output with `kernel.shape[1]` channels along `channelDim` and the spatial sizes of `y`.
   * @throws If the number of channels of `y` does not match the kernel or if `channelDim` is one of `dims`.
   */
  adjoint(y: Tensor): Tensor {
    const [weight, layout] = this.setup(y, this.kernel.shape[0], 'Adjoint input channel size must match kernel.shape[0]')
    const outputSize = layout.dims.map((d) => y.shape[d])
    if (this.padMode === 'constant') return convTranspose(y, weight.conj(), { ...layout, padding: this.pad, outputSize })
    const padded = convTranspose(y, weight.conj(), layout)
    return adjointPadNd(padded, this.pad, { dims: layout.dims, mode: this.padMode })
  }
}
