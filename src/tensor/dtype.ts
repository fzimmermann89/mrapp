/** Element types. There is no float64 on WebGPU. */
export type DType = 'bool' | 'int32' | 'float32' | 'complex64'

const ORDER: DType[] = ['bool', 'int32', 'float32', 'complex64']

export const promote = (...dtypes: DType[]): DType => ORDER[Math.max(...dtypes.map((d) => ORDER.indexOf(d)))]

export const bytesOf = (dtype: DType): number => (dtype === 'complex64' ? 8 : 4)

export const wgslType = (dtype: DType): string =>
  ({ bool: 'u32', int32: 'i32', float32: 'f32', complex64: 'vec2<f32>' })[dtype]

export const isComplex = (dtype: DType): boolean => dtype === 'complex64'
export const isFloating = (dtype: DType): boolean => dtype === 'float32' || dtype === 'complex64'

/** Real dtype of the same precision. */
export const toReal = (dtype: DType): DType => (dtype === 'complex64' ? 'float32' : dtype)

/** A complex number on the JavaScript side. */
export class Complex {
  readonly re: number
  readonly im: number
  constructor(re: number, im = 0) {
    this.re = re
    this.im = im
  }
  conj(): Complex {
    return new Complex(this.re, -this.im)
  }
  abs(): number {
    return Math.hypot(this.re, this.im)
  }
  mul(other: Scalar): Complex {
    const o = toComplex(other)
    return new Complex(this.re * o.re - this.im * o.im, this.re * o.im + this.im * o.re)
  }
  add(other: Scalar): Complex {
    const o = toComplex(other)
    return new Complex(this.re + o.re, this.im + o.im)
  }
}

export type Scalar = number | boolean | Complex

export const complex = (re: number, im = 0): Complex => new Complex(re, im)
export const toComplex = (value: Scalar): Complex => (value instanceof Complex ? value : new Complex(Number(value)))

export const scalarDType = (value: Scalar): DType => {
  if (value instanceof Complex) return 'complex64'
  if (typeof value === 'boolean') return 'bool'
  if (Number.isInteger(value) && Math.abs(value) < 2 ** 31) return 'int32'
  return 'float32'
}

/** WGSL converting the expression `x` of type `from` to type `to`. */
export function wgslCast(x: string, from: DType, to: DType): string {
  if (from === to) return x
  if (to === 'complex64') return `vec2<f32>(${wgslCast(x, from, 'float32')}, 0.0)`
  if (from === 'complex64') return wgslCast(`${x}.x`, 'float32', to)
  if (to === 'bool') return `u32(${x} != ${from === 'float32' ? '0.0' : '0'})`
  return `${wgslType(to)}(${x})`
}
