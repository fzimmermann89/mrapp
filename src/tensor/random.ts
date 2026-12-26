/** Seeded random tensors. */
import type { DType } from './dtype.ts'
import { Tensor, sizeOf, tensor } from './tensor.ts'
import type { Shape } from './tensor.ts'

/** Random number generator (xoshiro128**) with a reproducible stream. */
export class Generator {
  private state: Uint32Array

  constructor(seed = 0) {
    let z = seed >>> 0
    this.state = Uint32Array.from({ length: 4 }, () => {
      z = (z + 0x9e3779b9) >>> 0
      let t = z ^ (z >>> 16)
      t = Math.imul(t, 0x21f0aaad)
      t ^= t >>> 15
      t = Math.imul(t, 0x735a2d97)
      return (t ^ (t >>> 15)) >>> 0
    })
  }

  /** Uniform in [0, 1). */
  next(): number {
    const s = this.state
    const result = Math.imul(((Math.imul(s[1], 5) << 7) | (Math.imul(s[1], 5) >>> 25)) >>> 0, 9) >>> 0
    const t = s[1] << 9
    s[2] ^= s[0]
    s[3] ^= s[1]
    s[1] ^= s[2]
    s[0] ^= s[3]
    s[2] ^= t
    s[3] = (s[3] << 11) | (s[3] >>> 21)
    return result / 4294967296
  }

  /** Standard normal. */
  normal(): number {
    return Math.sqrt(-2 * Math.log(1 - this.next())) * Math.cos(2 * Math.PI * this.next())
  }

  private fill(shape: Shape, dtype: DType, sample: () => number): Tensor {
    const n = sizeOf(shape) * (dtype === 'complex64' ? 2 : 1)
    return tensor(Float32Array.from({ length: n }, sample), { shape, dtype })
  }

  /** Uniform values in `[low, high)`. Complex tensors have uniform real and imaginary parts. */
  rand(shape: Shape, dtype: DType = 'float32', low = 0, high = 1): Tensor {
    return this.fill(shape, dtype, () => low + (high - low) * this.next())
  }

  /** Standard normal values. Complex tensors have unit variance, split evenly between real and imaginary part. */
  randn(shape: Shape, dtype: DType = 'float32'): Tensor {
    const scale = dtype === 'complex64' ? Math.SQRT1_2 : 1
    return this.fill(shape, dtype, () => scale * this.normal())
  }

  /** Integers in `[low, high)`. */
  randint(shape: Shape, low: number, high: number): Tensor {
    return tensor(Int32Array.from({ length: sizeOf(shape) }, () => Math.floor(low + (high - low) * this.next())), { shape })
  }

  /** A random permutation of `0, ..., n - 1` on the host. */
  permutation(n: number): Int32Array {
    const out = Int32Array.from({ length: n }, (_, i) => i)
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor(this.next() * (i + 1))
      ;[out[i], out[j]] = [out[j], out[i]]
    }
    return out
  }
}
