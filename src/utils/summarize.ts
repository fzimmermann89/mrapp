import { Operator } from '../operators/Operator.ts'
import { Complex, Tensor, cat, isComplex, tensor, tidyAsync } from '../tensor/index.ts'
import type { DType, NestedArray, Scalar } from '../tensor/index.ts'

/** `nan`, `inf` or `-inf`. */
function nonFinite(value: number): string {
  if (Number.isNaN(value)) return 'nan'
  return value > 0 ? 'inf' : '-inf'
}

/** `mantissa e exponent` with a sign and at least two digits in the exponent. */
function exponential(value: number, digits: number, trim = false): string {
  const [mantissa, exponent] = value.toExponential(digits).split('e')
  return `${trim ? mantissa.replace(/\.?0+$/, '') : mantissa}e${exponent[0]}${exponent.slice(1).padStart(2, '0')}`
}

/** `value` with three significant digits, in scientific notation for very small or large values (`%.3g`). */
function general(value: number): string {
  if (!Number.isFinite(value)) return nonFinite(value)
  if (value === 0) return '0'
  const exponent = Number(value.toExponential(2).split('e')[1])
  if (exponent < -4 || exponent >= 3) return exponential(value, 2, true)
  const fixed = value.toFixed(2 - exponent)
  return fixed.includes('.') ? fixed.replace(/\.?0+$/, '') : fixed
}

/** A complex number as `re+imj` with three significant digits each. */
const generalComplex = (re: number, im: number): string => `${general(re)}${im < 0 ? '-' : '+'}${general(Math.abs(im))}j`

/** The values as strings of a common width as PyTorch prints them: four digits, scientific for wide ranges. */
function formatReal(values: number[], dtype: DType): string[] {
  let strings: string[]
  if (dtype === 'bool') strings = values.map((v) => String(v !== 0))
  else if (dtype === 'int32') strings = values.map(String)
  else {
    const magnitudes = values.filter((v) => Number.isFinite(v) && v !== 0).map(Math.abs)
    const [min, max] = [Math.min(...magnitudes), Math.max(...magnitudes)]
    const integers = magnitudes.every(Number.isInteger)
    const scientific = magnitudes.length > 0 && (max / min > 1000 || max > 1e8 || (!integers && min < 1e-4))
    strings = values.map((v) => {
      if (!Number.isFinite(v)) return nonFinite(v)
      if (scientific) return exponential(v, 4)
      if (integers) return `${v.toFixed(0)}.`
      return v.toFixed(4)
    })
  }
  const width = Math.max(...strings.map((s) => s.length))
  return strings.map((s) => s.padStart(width))
}

/** The elements of a vector as PyTorch prints them without line breaks, real or interleaved (re, im). */
function formatValues(values: number[], dtype: DType, edge: number, summarized: boolean): string {
  let elements: string[]
  let elementLength: number
  if (isComplex(dtype)) {
    const real = formatReal(values.filter((_, i) => i % 2 === 0), 'float32')
    const imag = formatReal(values.filter((_, i) => i % 2 === 1), 'float32')
    elements = real.map((re, i) => `${re}${/^\s*[+-]/.test(imag[i]) ? '' : '+'}${imag[i].trimStart()}j`)
    elementLength = real[0].length + imag[0].length + 3
  } else {
    elements = formatReal(values, dtype)
    elementLength = elements[0].length + 2
  }
  if (summarized) elements.splice(edge, 0, ' ...')
  const perLine = Math.max(1, Math.floor(80 / elementLength))
  const lines = Array.from({ length: Math.ceil(elements.length / perLine) }, (_, k) => elements.slice(k * perLine, (k + 1) * perLine).join(', '))
  return `[${lines.join(',')}]`
}

/**
 * Summarize the values of a tensor or an array of numbers to a string, e.g.
 * `Tensor<2, 4>, x ∈ [0, 7], μ=3.5, [0., 1.,  ..., 6., 7.]`.
 *
 * Constant values are reported as such. Range and mean are given and the values are abbreviated to the first and last
 * ones if there are more than `summarizationThreshold` elements; for complex values the range is that of the magnitude.
 * Reads the values back once, so unlike the Python function this is asynchronous; integers are exact up to 2^24.
 *
 * @param value - The tensor or array to summarize.
 * @param summarizationThreshold - The threshold of total elements triggering summarization.
 * @returns A string summary of the shape and values.
 */
export async function summarizeValues(value: Tensor | NestedArray<Scalar>[], summarizationThreshold = 6): Promise<string> {
  let head = 'Tensor:'
  if (value instanceof Tensor && value.rank > 0) head = `Tensor<${value.shape.join(', ')}>,`
  if (!(value instanceof Tensor)) {
    if (value.length === 0) return 'Array'
    head = `Array<${value.length}>,`
  }
  const x = tensor(value)
  if (x.size === 0) return `${head} []`
  const edge = summarizationThreshold < 4 ? 1 : 2
  const many = x.size > summarizationThreshold
  const summarized = many && x.size > 2 * edge
  const data = await tidyAsync((own) => own(() => {
    const flat = x.flatten()
    const items = summarized ? cat([flat.narrow(0, 0, edge), flat.narrow(0, flat.size - edge, edge)]) : flat
    const magnitude = isComplex(x.dtype) ? flat.abs() : flat
    const statistics = [magnitude.min(), magnitude.max(), isComplex(x.dtype) ? flat.mean() : flat.cast('float32').mean()]
    if (isComplex(x.dtype)) {
      const first = flat.narrow(0, 0, 1)
      statistics.push(flat.sub(first).abs().le(first.abs().mul(1e-5).add(1e-8)).all())
    }
    return cat([...statistics, items].map((part) => (isComplex(part.dtype) ? part.viewAsReal() : part.cast('float32')).flatten())).data()
  }))
  if (!(value instanceof Tensor)) x.dispose()

  const [min, max, mean] = data
  let constant = Math.abs(min - max) <= 1e-8 + 1e-5 * Math.abs(max)
  let constantValue = x.dtype === 'bool' ? String(min !== 0) : general(min)
  let range = `x ∈ [${general(min)}, ${general(max)}], μ=${general(mean)},`
  let items = Array.from(data.subarray(3))
  if (isComplex(x.dtype)) {
    constant = data[4] !== 0
    constantValue = generalComplex(data[5], data[6])
    range = `|x| ∈ [${general(min)}, ${general(max)}], μ=${generalComplex(data[2], data[3])},`
    items = Array.from(data.subarray(5))
  }
  if (constant) return `${head} constant ${constantValue}`
  if (many) head = `${head} ${range}`
  return `${head} ${formatValues(items, x.dtype, edge, summarized)}`
}

/**
 * Summarize an object to a human readable representation.
 *
 * - For tensors and arrays of numbers, a summary of shape and values is returned, see `summarizeValues`.
 * - If the object has a method `shortString`, it is used.
 * - For operators, only the class name is used.
 * - For other objects, the string conversion is used.
 *
 * @param obj - The object to summarize.
 * @returns The string summary.
 */
export async function summarizeObject(obj: unknown): Promise<string> {
  if (obj instanceof Tensor) return summarizeValues(obj)
  if (Array.isArray(obj)) {
    const numeric = obj.flat(Infinity).every((v) => typeof v === 'number' || typeof v === 'boolean' || v instanceof Complex)
    if (numeric) return summarizeValues(obj as NestedArray<Scalar>[])
    return String(obj)
  }
  const { shortString } = (obj ?? {}) as { shortString?: unknown }
  if (typeof shortString === 'function') return String(shortString.call(obj))
  if (obj instanceof Operator) return `${obj.constructor.name}(...)`
  return String(obj)
}
