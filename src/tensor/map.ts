/** Element-wise operations with broadcasting. */
import { kernelHead, run } from '../backend/device.ts'
import { Complex, complex, isComplex, isFloating, promote, scalarDType, toComplex, toReal, wgslCast, wgslType } from './dtype.ts'
import type { DType } from './dtype.ts'
import { MAX_RANK, Tensor, contiguousStrides, record } from './tensor.ts'
import type { Cotangent, Operand, Shape } from './tensor.ts'

export const PRELUDE = `
const PI = 3.141592653589793;
fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
fn cconj(a: vec2<f32>) -> vec2<f32> { return vec2<f32>(a.x, -a.y); }
fn cdiv(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  // scaled by the larger part of b, as its square may leave the range of f32
  let s = max(abs(b.x), abs(b.y));
  let c = b / s;
  return vec2<f32>(a.x * c.x + a.y * c.y, a.y * c.x - a.x * c.y) / (s * dot(c, c));
}
fn cexp(a: vec2<f32>) -> vec2<f32> { return exp(a.x) * vec2<f32>(cos(a.y), sin(a.y)); }
fn clog(a: vec2<f32>) -> vec2<f32> { return vec2<f32>(log(length(a)), atan2(a.y, a.x)); }
fn csqrt(a: vec2<f32>) -> vec2<f32> {
  let s = sqrt(0.5 * (length(a) + abs(a.x)));
  if (s == 0.0) { return vec2<f32>(0.0); }
  let t = 0.5 * a.y / s;
  if (a.x >= 0.0) { return vec2<f32>(s, t); }
  return vec2<f32>(abs(t), select(s, -s, a.y < 0.0));
}
fn cpow(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  if (dot(a, a) == 0.0) { return vec2<f32>(f32(dot(b, b) == 0.0), 0.0); }
  return cexp(cmul(b, clog(a)));
}
fn csgn(a: vec2<f32>) -> vec2<f32> { let r = length(a); if (r == 0.0) { return a; } return a / r; }
fn csin(a: vec2<f32>) -> vec2<f32> { return vec2<f32>(sin(a.x) * cosh(a.y), cos(a.x) * sinh(a.y)); }
fn ccos(a: vec2<f32>) -> vec2<f32> { return vec2<f32>(cos(a.x) * cosh(a.y), -sin(a.x) * sinh(a.y)); }
fn fpow(a: f32, b: f32) -> f32 {
  if (a >= 0.0) { return pow(a, b); }
  if (b != round(b)) { return sqrt(a); }
  return pow(-a, b) * (1.0 - 2.0 * abs(b - 2.0 * trunc(b / 2.0)));
}
fn ferf(x: f32) -> f32 {
  let t = 1.0 / (1.0 + 0.3275911 * abs(x));
  let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-x * x);
  return sign(x) * y;
}
// series for small arguments, where exp and log of a GPU lose the digits after the leading 1
fn fexpm1(x: f32) -> f32 {
  if (abs(x) >= 0.25) { return exp(x) - 1.0; }
  return x * (1.0 + x / 2.0 * (1.0 + x / 3.0 * (1.0 + x / 4.0 * (1.0 + x / 5.0 * (1.0 + x / 6.0 * (1.0 + x / 7.0))))));
}
fn flog1p(x: f32) -> f32 {
  if (abs(x) >= 0.25) { return log(1.0 + x); }
  let s = x / (2.0 + x);
  let q = s * s;
  return 2.0 * s * (1.0 + q * (1.0 / 3.0 + q * (1.0 / 5.0 + q * (1.0 / 7.0 + q / 9.0))));
}
fn fsinc(x: f32) -> f32 { if (x == 0.0) { return 1.0; } return sin(PI * x) / (PI * x); }
fn nonfinite(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u; }
fn fnan(x: f32) -> bool { return nonfinite(x) && (bitcast<u32>(x) & 0x007fffffu) != 0u; }
// max and min of WGSL may drop a NaN, these return it as PyTorch does
fn fmax(a: f32, b: f32) -> f32 { if (fnan(a)) { return a; } if (fnan(b)) { return b; } return max(a, b); }
fn fmin(a: f32, b: f32) -> f32 { if (fnan(a)) { return a; } if (fnan(b)) { return b; } return min(a, b); }
// rounded down. Division by zero gives zero, where WebAssembly would trap
fn ifloordiv(a: i32, b: i32) -> i32 {
  if (b == 0 || b == -1) { return a * b; }
  return a / b - i32(a % b != 0 && (a ^ b) < 0);
}
`

type Expression = string | Partial<Record<DType, string>>

export interface MapSpec {
  /** WGSL for the result in terms of the inputs `a`, `b`, `c`, by dtype of the inputs. */
  expr: Expression
  /** Dtype the inputs are converted to, from the promoted dtype of all inputs. */
  domain?: (dtype: DType) => DType
  /** Dtype of each input in the kernel, if they differ. */
  inputs?: (dtype: DType) => DType[]
  /** Dtype of the result from the dtype of the inputs. */
  out?: (dtype: DType) => DType
  vjp?: (grad: Tensor, out: Tensor, ...inputs: Operand[]) => Cotangent[]
  /** What the vjp reads the values of, by default the inputs and the result. The rest can be freed before it runs. */
  reads?: 'nothing' | 'result' | 'inputs'
}

const float = (dtype: DType): DType => (isFloating(dtype) ? dtype : 'float32')
const numeric = (dtype: DType): DType => (dtype === 'bool' ? 'int32' : dtype)
const real = (dtype: DType): DType => {
  if (isComplex(dtype)) throw new Error('Not defined for complex tensors')
  return 'float32'
}
/** The dtype of an order, which complex numbers do not have. */
const ordered = (dtype: DType): DType => {
  if (isComplex(dtype)) throw new Error('Not defined for complex tensors')
  return numeric(dtype)
}
const bool = (): DType => 'bool'
const I = complex(0, 1)

/** The element-wise kernels. The CPU backend generates its kernels from the same table. */
export const specs: Record<string, MapSpec> = {
  copy: { expr: 'a', vjp: (g) => [g], reads: 'nothing' },
  add: { expr: 'a + b', domain: numeric, vjp: (g) => [g, g], reads: 'nothing' },
  sub: { expr: 'a - b', domain: numeric, vjp: (g) => [g, () => neg(g)], reads: 'nothing' },
  mul: {
    expr: { complex64: 'cmul(a, b)', float32: 'a * b', int32: 'a * b' },
    domain: numeric,
    vjp: (g, _out, a, b) => [() => mulConj(g, b), () => mulConj(g, a)],
    reads: 'inputs',
  },
  mulConj: {
    expr: { complex64: 'cmul(a, cconj(b))', float32: 'a * b', int32: 'a * b' },
    domain: numeric,
    vjp: (g, _out, a, b) => [() => mul(g, b), () => mulConj(a, g)],
    reads: 'inputs',
  },
  div: {
    expr: { complex64: 'cdiv(a, b)', float32: 'a / b' },
    domain: float,
    vjp: (g, out, _a, b) => [() => divConj(g, b), () => neg(mulConj(g, div(out, b)))],
  },
  divConj: {
    expr: { complex64: 'cdiv(a, cconj(b))', float32: 'a / b' },
    domain: float,
    vjp: (g, out, _a, b) => [() => div(g, b), () => neg(mulConj(divConj(out, b), g))],
  },
  floorDivide: { expr: { float32: 'floor(a / b)', int32: 'ifloordiv(a, b)' }, domain: numeric },
  remainder: { expr: { float32: 'a - floor(a / b) * b', int32: 'a - ifloordiv(a, b) * b' }, domain: numeric },
  pow: {
    expr: { complex64: 'cpow(a, b)', float32: 'fpow(a, b)' },
    domain: float,
    vjp: (g, out, a, b) => [() => mulConj(g, mul(b, pow(a, sub(b, 1)))), () => mulConj(g, mul(out, log(a)))],
  },
  maximum: {
    expr: { float32: 'fmax(a, b)', int32: 'max(a, b)' },
    domain: ordered,
    vjp: (g, _out, a, b) => [() => where(ge(a, b), g, 0), () => where(ge(a, b), 0, g)],
    reads: 'inputs',
  },
  minimum: {
    expr: { float32: 'fmin(a, b)', int32: 'min(a, b)' },
    domain: ordered,
    vjp: (g, _out, a, b) => [() => where(le(a, b), g, 0), () => where(le(a, b), 0, g)],
    reads: 'inputs',
  },
  atan2: {
    expr: 'atan2(a, b)',
    domain: real,
    vjp: (g, _out, a, b) => {
      const scaled = div(g, add(square(a), square(b)))
      return [() => mul(scaled, b), () => neg(mul(scaled, a))]
    },
    reads: 'inputs',
  },
  eq: { expr: { complex64: 'u32(all(a == b))', float32: 'u32(a == b)', int32: 'u32(a == b)' }, domain: numeric, out: bool },
  ne: { expr: { complex64: 'u32(any(a != b))', float32: 'u32(a != b)', int32: 'u32(a != b)' }, domain: numeric, out: bool },
  lt: { expr: 'u32(a < b)', domain: ordered, out: bool },
  le: { expr: 'u32(a <= b)', domain: ordered, out: bool },
  logicalAnd: { expr: 'a & b', domain: bool },
  logicalOr: { expr: 'a | b', domain: bool },
  logicalNot: { expr: '1u - a', domain: bool },
  complexFrom: {
    expr: 'vec2<f32>(a, b)',
    domain: () => 'float32',
    out: () => 'complex64',
    vjp: (g) => [() => realPart(g), () => imagPart(g)],
    reads: 'nothing',
  },
  polar: {
    expr: 'a * vec2<f32>(cos(b), sin(b))',
    domain: () => 'float32',
    out: () => 'complex64',
    vjp: (g, out, _abs, angle) => [() => realPart(mulConj(g, polar(1, angle))), () => imagPart(mulConj(g, out))],
  },
  where: {
    expr: { complex64: 'select(c, b, a != 0u)', float32: 'select(c, b, a != 0u)', int32: 'select(c, b, a != 0u)', bool: 'select(c, b, a != 0u)' },
    inputs: (dtype) => ['bool', dtype, dtype],
    vjp: (g, _out, condition) => [null, () => where(condition, g, 0), () => where(condition, 0, g)],
    reads: 'inputs',
  },
  clamp: {
    expr: { float32: 'fmin(fmax(a, b), c)', int32: 'clamp(a, b, c)' },
    domain: ordered,
    vjp: (g, _out, a, low, high) => [where(logicalAnd(ge(a, low), le(a, high)), g, 0), null, null],
    reads: 'inputs',
  },
  neg: { expr: '-a', domain: numeric, vjp: (g) => [neg(g)], reads: 'nothing' },
  abs: {
    expr: { complex64: 'length(a)', float32: 'abs(a)', int32: 'abs(a)' },
    domain: numeric,
    out: toReal,
    vjp: (g, _out, a) => [mul(g, sgn(a))],
    reads: 'inputs',
  },
  conj: { expr: { complex64: 'cconj(a)', float32: 'a', int32: 'a', bool: 'a' }, vjp: (g) => [conj(g)], reads: 'nothing' },
  real: { expr: { complex64: 'a.x', float32: 'a', int32: 'a' }, domain: numeric, out: toReal, vjp: (g) => [g], reads: 'nothing' },
  imag: {
    expr: { complex64: 'a.y', float32: '0.0', int32: '0' },
    domain: numeric,
    out: toReal,
    vjp: (g, _out, a) => [isComplex((a as Tensor).dtype) ? mul(g, I) : null],
    reads: 'nothing',
  },
  angle: {
    expr: { complex64: 'atan2(a.y, a.x)', float32: 'select(0.0, PI, a < 0.0)' },
    domain: float,
    out: toReal,
    vjp: (g, _out, a) => [isComplex((a as Tensor).dtype) ? mul(mul(g, I), div(a, square(abs(a)))) : null],
    reads: 'inputs',
  },
  sgn: {
    expr: { complex64: 'csgn(a)', float32: 'sign(a)', int32: 'sign(a)' },
    domain: numeric,
  },
  exp: { expr: { complex64: 'cexp(a)', float32: 'exp(a)' }, domain: float, vjp: (g, out) => [mulConj(g, out)], reads: 'result' },
  expm1: { expr: 'fexpm1(a)', domain: real, vjp: (g, out) => [mul(g, add(out, 1))], reads: 'result' },
  log: { expr: { complex64: 'clog(a)', float32: 'log(a)' }, domain: float, vjp: (g, _out, a) => [divConj(g, a)], reads: 'inputs' },
  log1p: { expr: 'flog1p(a)', domain: real, vjp: (g, _out, a) => [div(g, add(a, 1))], reads: 'inputs' },
  sqrt: {
    expr: { complex64: 'csqrt(a)', float32: 'sqrt(a)' },
    domain: float,
    vjp: (g, out) => [div(g, mul(conj(out), 2))],
    reads: 'result',
  },
  square: {
    expr: { complex64: 'cmul(a, a)', float32: 'a * a', int32: 'a * a' },
    domain: numeric,
    vjp: (g, _out, a) => [mul(mulConj(g, a), 2)],
    reads: 'inputs',
  },
  reciprocal: {
    expr: { complex64: 'cdiv(vec2<f32>(1.0, 0.0), a)', float32: '1.0 / a' },
    domain: float,
    vjp: (g, out) => [neg(mulConj(g, square(out)))],
    reads: 'result',
  },
  sin: { expr: { complex64: 'csin(a)', float32: 'sin(a)' }, domain: float, vjp: (g, _out, a) => [mulConj(g, cos(a))], reads: 'inputs' },
  cos: { expr: { complex64: 'ccos(a)', float32: 'cos(a)' }, domain: float, vjp: (g, _out, a) => [neg(mulConj(g, sin(a)))], reads: 'inputs' },
  tan: { expr: 'tan(a)', domain: real, vjp: (g, out) => [mul(g, add(square(out), 1))], reads: 'result' },
  asin: { expr: 'asin(a)', domain: real, vjp: (g, _out, a) => [div(g, sqrt(sub(1, square(a))))], reads: 'inputs' },
  acos: { expr: 'acos(a)', domain: real, vjp: (g, _out, a) => [neg(div(g, sqrt(sub(1, square(a)))))], reads: 'inputs' },
  atan: { expr: 'atan(a)', domain: real, vjp: (g, _out, a) => [div(g, add(square(a), 1))], reads: 'inputs' },
  sinh: { expr: 'sinh(a)', domain: real, vjp: (g, _out, a) => [mul(g, cosh(a))], reads: 'inputs' },
  cosh: { expr: 'cosh(a)', domain: real, vjp: (g, _out, a) => [mul(g, sinh(a))], reads: 'inputs' },
  tanh: { expr: 'tanh(a)', domain: real, vjp: (g, out) => [mul(g, sub(1, square(out)))], reads: 'result' },
  sigmoid: { expr: '1.0 / (1.0 + exp(-a))', domain: real, vjp: (g, out) => [mul(g, mul(out, sub(1, out)))], reads: 'result' },
  relu: { expr: { float32: 'fmax(a, 0.0)', int32: 'max(a, 0)' }, domain: numeric, vjp: (g, _out, a) => [where(gt(a, 0), g, 0)], reads: 'inputs' },
  erf: {
    expr: 'ferf(a)',
    domain: real,
    vjp: (g, _out, a) => [mul(g, mul(exp(neg(square(a))), 2 / Math.sqrt(Math.PI)))],
    reads: 'inputs',
  },
  sinc: {
    expr: 'fsinc(a)',
    domain: real,
    vjp: (g, out, a) => [mul(g, where(eq(a, 0), 0, div(sub(cos(mul(a, Math.PI)), out), a)))],
  },
  floor: { expr: { float32: 'floor(a)', int32: 'a' }, domain: numeric },
  ceil: { expr: { float32: 'ceil(a)', int32: 'a' }, domain: numeric },
  round: { expr: { float32: 'round(a)', int32: 'a' }, domain: numeric },
  isFinite: { expr: { complex64: 'u32(!(nonfinite(a.x) || nonfinite(a.y)))', float32: 'u32(!nonfinite(a))' }, domain: float, out: bool },
  isNaN: { expr: { complex64: 'u32(fnan(a.x) || fnan(a.y))', float32: 'u32(fnan(a))' }, domain: float, out: bool },
}

/** Shape that all `shapes` broadcast to. */
export function broadcastShapes(...shapes: Shape[]): number[] {
  const rank = Math.max(0, ...shapes.map((s) => s.length))
  const out = new Array<number>(rank).fill(1)
  for (const shape of shapes) {
    shape.forEach((n, d) => {
      const o = rank - shape.length + d
      if (n !== 1 && out[o] !== 1 && out[o] !== n) {
        throw new Error(`Shapes ${shapes.map((s) => `[${s}]`).join(', ')} cannot be broadcast`)
      }
      if (n !== 1) out[o] = n
    })
  }
  return out
}

/** Strides for reading a tensor as if it had the broadcast shape `shape`. */
export function broadcastStrides(x: Tensor, shape: Shape): number[] {
  const lead = shape.length - x.rank
  return shape.map((_, d) => (d < lead || x.shape[d - lead] === 1 ? 0 : x.strides[d - lead]))
}

const NAMES = ['a', 'b', 'c', 'd']

/** WGSL statements that set `p0, p1, ...` to the element positions of strided inputs for the output element `i`. */
export function stridedPositions(count: number, base: number): string {
  const each = (f: (k: number) => string): string => Array.from({ length: count }, (_, k) => f(k)).join(' ')
  const slot = MAX_RANK + 1
  return `
  ${each((k) => `var p${k} = M[${base + slot * k}];`)}
  if (M[3] == 1) { ${each((k) => `p${k} += i;`)} } else {
    var rem = i;
    for (var d = M[2] - 1; d >= 0; d--) {
      let c = rem % M[4 + d];
      rem = rem / M[4 + d];
      ${each((k) => `p${k} += c * M[${base + slot * k + 1} + d];`)}
    }
  }`
}

/** Layout of the meta buffer of kernels with strided inputs: header, flags, output shape, then one slot per input. */
export const META_INPUTS = 4 + MAX_RANK

export function stridedMeta(shape: Shape, inputs: (Tensor | Complex)[], extra = 0): Int32Array {
  const slot = MAX_RANK + 1
  const meta = new Int32Array(META_INPUTS + slot * inputs.length + extra)
  const floats = new Float32Array(meta.buffer)
  const natural = contiguousStrides(shape)
  meta[2] = shape.length
  meta[3] = 1
  meta.set(shape, 4)
  inputs.forEach((x, k) => {
    const base = META_INPUTS + slot * k
    if (x instanceof Complex) {
      floats[base] = x.re
      floats[base + 1] = x.im
      // as an integer too, which float32 only holds up to 2^24
      meta[base + 2] = x.re
      return
    }
    const strides = broadcastStrides(x, shape)
    meta[base] = x.offset
    meta.set(strides, base + 1)
    if (!strides.every((s, d) => shape[d] === 1 || s === natural[d])) meta[3] = 0
  })
  return meta
}

/** Apply the element-wise kernel `name` to broadcast inputs. */
export function map(name: string, ...args: Operand[]): Tensor {
  const spec = specs[name]
  const tensors = args.filter((x) => x instanceof Tensor) as Tensor[]
  const stored = args.map((x) => (x instanceof Tensor ? x.dtype : scalarDType(x)))
  const promoted = promote(...(spec.inputs ? stored.slice(1) : stored))
  const domain = (spec.domain ?? ((d) => d))(promoted)
  const types = spec.inputs ? spec.inputs(domain) : args.map(() => domain)
  const outType = (spec.out ?? ((d) => d))(domain)
  const expr = typeof spec.expr === 'string' ? spec.expr : spec.expr[domain]
  if (expr === undefined) throw new Error(`${name} is not defined for ${domain}`)
  const shape = broadcastShapes(...tensors.map((x) => x.shape))
  const out = Tensor.empty(shape, outType)
  const isTensor = args.map((x) => x instanceof Tensor)
  const binding = args.map((_, k) => 1 + isTensor.slice(0, k).filter(Boolean).length)
  const slot = MAX_RANK + 1
  const wgsl = (): string => {
    const buffers = args.map((_, k) => `@group(0) @binding(${binding[k]}) var<storage, read> A${k}: array<${wgslType(stored[k])}>;`)
    const loads = args.map((_, k) => {
      const base = META_INPUTS + slot * k
      let value = wgslCast(`bitcast<f32>(M[${base}])`, 'float32', types[k])
      if (isTensor[k]) value = wgslCast(`A${k}[p${k}]`, stored[k], types[k])
      else if (types[k] === 'int32') value = `M[${base + 2}]`
      else if (types[k] === 'complex64') value = `vec2<f32>(bitcast<f32>(M[${base}]), bitcast<f32>(M[${base + 1}]))`
      return `let ${NAMES[k]} = ${value};`
    })
    return `${PRELUDE}
${kernelHead(`${buffers.filter((_, k) => isTensor[k]).join('\n')}
@group(0) @binding(${tensors.length + 1}) var<storage, read_write> O: array<${wgslType(outType)}>;`)}
  ${stridedPositions(args.length, META_INPUTS)}
  ${loads.join('\n  ')}
  O[i] = ${expr};
}`
  }
  run(
    `map:${name}:${stored}:${isTensor}:${types}`,
    wgsl,
    stridedMeta(
      shape,
      args.map((x) => (x instanceof Tensor ? x : toComplex(x))),
    ),
    [...tensors.map((x) => ({ buffer: x.storage.buffer })), { buffer: out.storage.buffer, write: true }],
    out.size,
  )
  if (spec.vjp) {
    const reads = { nothing: [], result: [out], inputs: tensors, all: [out, ...tensors] }[spec.reads ?? 'all']
    record(out, args, (grad) => spec.vjp!(grad, out, ...args), reads)
  }
  return out
}

const unary = (name: string) => (x: Operand) => map(name, x)
const binary = (name: string) => (a: Operand, b: Operand) => map(name, a, b)

export const add = binary('add')
export const sub = binary('sub')
export const mul = binary('mul')
export const div = binary('div')
/** `a * conj(b)`. */
export const mulConj = binary('mulConj')
/** `a / conj(b)`. */
export const divConj = binary('divConj')
export const floorDivide = binary('floorDivide')
export const remainder = binary('remainder')
export const maximum = binary('maximum')
export const minimum = binary('minimum')
export const atan2 = binary('atan2')
export const eq = binary('eq')
export const ne = binary('ne')
export const lt = binary('lt')
export const le = binary('le')
export const gt = (a: Operand, b: Operand): Tensor => lt(b, a)
export const ge = (a: Operand, b: Operand): Tensor => le(b, a)
export const logicalAnd = binary('logicalAnd')
export const logicalOr = binary('logicalOr')
/** Complex tensor from real and imaginary part. */
export const complexFrom = binary('complexFrom')
/** Complex tensor from magnitude and phase. */
export const polar = binary('polar')

export const neg = unary('neg')
export const abs = unary('abs')
export const sgn = unary('sgn')
export const exp = unary('exp')
export const expm1 = unary('expm1')
export const log = unary('log')
export const log1p = unary('log1p')
export const sqrt = unary('sqrt')
export const square = unary('square')
export const reciprocal = unary('reciprocal')
export const sin = unary('sin')
export const cos = unary('cos')
export const tan = unary('tan')
export const asin = unary('asin')
export const acos = unary('acos')
export const atan = unary('atan')
export const sinh = unary('sinh')
export const cosh = unary('cosh')
export const tanh = unary('tanh')
export const sigmoid = unary('sigmoid')
export const relu = unary('relu')
export const erf = unary('erf')
export const sinc = unary('sinc')
export const floor = unary('floor')
export const ceil = unary('ceil')
export const round = unary('round')
export const isFinite = unary('isFinite')
export const isNaN = unary('isNaN')
export const logicalNot = unary('logicalNot')
export const angle = unary('angle')
/** Real part. A view for real tensors. */
export const realPart = (x: Tensor): Tensor => (isComplex(x.dtype) ? map('real', x) : x)
export const imagPart = unary('imag')

/** Complex conjugate. Real tensors and scalars are returned as they are. */
export function conj<T extends Operand>(x: T): T {
  if (x instanceof Complex) return x.conj() as T
  if (x instanceof Tensor && isComplex(x.dtype)) return map('conj', x) as T
  return x
}

export function pow(x: Operand, exponent: Operand): Tensor {
  if (exponent === 2 && x instanceof Tensor) return square(x)
  return map('pow', x, exponent)
}

export const where = (condition: Operand, a: Operand, b: Operand): Tensor => map('where', condition, a, b)
export function clamp(x: Tensor, min?: number, max?: number): Tensor {
  if (isFloating(x.dtype)) return map('clamp', x, min ?? -Infinity, max ?? Infinity)
  // an omitted bound must not turn integers into floats
  const low = min === undefined ? x : maximum(x, min)
  return max === undefined ? low : minimum(low, max)
}

const castSpecs = new Map<DType, string>()

/** Convert to `dtype`. Complex to real keeps the real part. */
export function cast(x: Tensor, dtype: DType): Tensor {
  if (x.dtype === dtype) return x
  let name = castSpecs.get(dtype)
  if (!name) {
    name = `cast:${dtype}`
    specs[name] = {
      expr: Object.fromEntries((['bool', 'int32', 'float32', 'complex64'] as DType[]).map((from) => [from, wgslCast('a', from, dtype)])),
      out: () => dtype,
      vjp: isFloating(dtype) ? (g) => [g] : undefined,
      reads: 'nothing',
    }
    castSpecs.set(dtype, name)
  }
  return map(name, x)
}

/** Copy into a new tensor that is contiguous in memory. */
export const copy = unary('copy')
export const contiguous = (x: Tensor): Tensor => (x.isContiguous ? x : copy(x))
