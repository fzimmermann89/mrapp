import type { Tensor } from '../tensor/index.ts'
import { slidingWindow, slidingWindowAdjoint } from '../utils/slidingWindow.ts'
import { LinearOperator } from './LinearOperator.ts'

export interface PatchOpOptions {
  /** Step between patches, by default the patch size. */
  stride?: number | readonly number[]
  /** Spacing between the elements of a patch. */
  dilation?: number | readonly number[]
  /** Size of the input along `dim`. If not given, it is taken from the first input of `forward`. Used by the adjoint. */
  domainSize?: number | readonly number[]
  /** Flatten the leading grid dimensions to a single patch dimension (default) or keep `(*grid, ...)`. */
  flattenPatches?: boolean
}

/**
 * Extraction of N-dimensional patches with a sliding window.
 *
 * The forward returns `(patches, ..., patchSize1, patchSize2, ...)`: the number of patches, followed by the
 * dimensions of the input with those in `dim` replaced by the patch sizes. The adjoint assembles patches to an
 * image and sums where they overlap.
 */
export class PatchOp extends LinearOperator {
  readonly dim: readonly number[]
  readonly patchSize: readonly number[]
  readonly stride: readonly number[]
  readonly dilation: readonly number[]
  domainSize?: readonly number[]
  readonly flattenPatches: boolean

  constructor(dim: number | readonly number[], patchSize: number | readonly number[], options: PatchOpOptions = {}) {
    super()
    this.dim = [dim].flat()
    if (new Set(this.dim).size !== this.dim.length) throw new Error('Axis indices must be unique')
    const check = (param: number | readonly number[], name: string): number[] => {
      const values = typeof param === 'number' ? this.dim.map(() => param) : [...param]
      if (values.length !== this.dim.length) throw new Error(`Length mismatch: ${name} must have length ${this.dim.length}`)
      if (values.some((value) => value <= 0)) throw new Error(`${name} must be positive`)
      return values
    }
    this.patchSize = check(patchSize, 'patchSize')
    this.stride = options.stride === undefined ? this.patchSize : check(options.stride, 'stride')
    this.dilation = check(options.dilation ?? 1, 'dilation')
    if (options.domainSize !== undefined) this.domainSize = check(options.domainSize, 'domainSize')
    this.flattenPatches = options.flattenPatches ?? true
  }

  /** Extract patches from `x`. */
  forward(x: Tensor): Tensor {
    const domainSize = this.dim.map((dim) => x.shape.at(dim)!)
    this.domainSize ??= domainSize
    if (this.domainSize.some((size, k) => size !== domainSize[k])) {
      throw new Error(`Domain size [${this.domainSize}] does not match input shape in dimensions [${this.dim}]: [${domainSize}]`)
    }
    const patches = slidingWindow(x, this.patchSize, { dims: this.dim, stride: this.stride, dilation: this.dilation })
    return this.flattenPatches ? patches.flatten(0, this.dim.length - 1) : patches
  }

  /** Adjoint by reshaping and permuting, for patches that tile the domain without overlap. */
  private adjointFast(patches: Tensor, domainSize: readonly number[]): Tensor {
    const grid = domainSize.map((size, k) => size / this.patchSize[k])
    const nDim = grid.length
    const unflattened = this.flattenPatches ? patches.unflatten(0, grid) : patches
    const rank = unflattened.rank - nDim
    const dim = this.dim.map((d) => ((d % rank) + rank) % rank)
    const permutation: number[] = []
    const shape: number[] = []
    unflattened.shape.slice(nDim).forEach((size, i) => {
      const j = dim.indexOf(i)
      if (j >= 0) permutation.push(j)
      permutation.push(nDim + i)
      shape.push(j >= 0 ? domainSize[j] : size)
    })
    return unflattened.permute(permutation).reshape(shape)
  }

  /** Adjoint by summation, for patches that overlap or do not cover the domain. */
  private adjointScatter(patches: Tensor, domainSize: readonly number[]): Tensor {
    const options = { dims: this.dim, stride: this.stride, dilation: this.dilation }
    if (!this.flattenPatches) return slidingWindowAdjoint(patches, domainSize, this.patchSize, options)
    const grid = domainSize.map((size, k) => Math.floor((size - (this.dilation[k] * (this.patchSize[k] - 1) + 1)) / this.stride[k]) + 1)
    const expected = grid.reduce((a, b) => a * b, 1)
    if (patches.shape[0] !== expected) {
      throw new Error(`Number of patches ${patches.shape[0]} does not match the number of expected patches ${expected}`)
    }
    return slidingWindowAdjoint(patches.unflatten(0, grid), domainSize, this.patchSize, options)
  }

  /**
   * Assemble patches of shape `(patches, ..., patchSize1, patchSize2, ...)` to an image with the domain sizes
   * along `dim`. Overlapping areas are summed.
   */
  adjoint(patches: Tensor): Tensor {
    const domainSize = this.domainSize
    if (domainSize === undefined) throw new Error('Domain size is not set. Please call forward first or set it at initialization.')
    const tiles =
      this.stride.every((stride, k) => stride === this.patchSize[k]) &&
      this.dilation.every((dilation) => dilation === 1) &&
      domainSize.every((size, k) => size % this.patchSize[k] === 0)
    return tiles ? this.adjointFast(patches, domainSize) : this.adjointScatter(patches, domainSize)
  }
}
