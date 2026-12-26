/** Sampling of images at grid positions with interpolation, its adjoint and its derivatives. */
import { defineKernels, kernelHead, product, run } from '../backend/device.ts'
import { Tensor, cast, contiguous, isComplex, record, sizeOf, tensor, tidy, wgslType } from '../tensor/index.ts'
import type { DType, Shape } from '../tensor/index.ts'

export type InterpolationMode = 'bilinear' | 'nearest' | 'bicubic'
export type PaddingMode = 'zeros' | 'border' | 'reflection'

export interface GridSampleOptions {
  /** `bilinear` is trilinear in 3D, `bicubic` is only supported in 2D. */
  interpolationMode?: InterpolationMode
  /** How the input is continued outside of its extent. */
  paddingMode?: PaddingMode
  /** If true, the grid values -1 and 1 are the centers of the corner pixels, otherwise their outer edges. */
  alignCorners?: boolean
}

export interface GridSampleSpec {
  dim: number
  mode: InterpolationMode
  padding: PaddingMode
  align: boolean
}

/** Samples ordered by the input cell they fall into; needed to apply the adjoint of a sampling. */
export interface GridSampleTable {
  /** Sample positions within their batch, ordered by cell. */
  order: Tensor
  /** Where the samples of each cell start in `order`. */
  start: Tensor
  /** Spatial shape of the sampled input. */
  inputShape: Shape
}

const TAPS = { nearest: 1, bilinear: 2, bicubic: 4 }
/** Cells around an input cell whose samples can reach it, relative to the cell. */
const REACH = { nearest: [-1, 0], bilinear: [-1, 0], bicubic: [-2, 2] }
const margin = (mode: InterpolationMode): number => (mode === 'bicubic' ? 3 : 2)

// Layout of the meta buffer behind the header of `run`.
const [CHANNELS, SAMPLES, BATCH, SIZE, OFFSET_A, OFFSET_GRID, OFFSET_B, ALIGN, PADDING, MAPS] = [2, 3, 4, 5, 8, 9, 10, 11, 12, 13]
const PADDINGS: PaddingMode[] = ['zeros', 'border', 'reflection']

export function gridSampleSpec(grid: Tensor, options: GridSampleOptions): GridSampleSpec {
  const { interpolationMode: mode = 'bilinear', paddingMode: padding = 'zeros', alignCorners: align = true } = options
  const dim = grid.shape.at(-1)!
  if (dim !== 2 && dim !== 3) throw new Error(`only 2d and 3d supported, not ${dim}`)
  if (!(mode in TAPS)) throw new Error(`Interpolation mode ${mode} not supported`)
  if (!['zeros', 'border', 'reflection'].includes(padding)) throw new Error(`Padding mode ${padding} not supported`)
  if (mode === 'bicubic' && dim === 3) throw new Error('Bicubic only implemented for 2D')
  if (grid.dtype !== 'float32') throw new Error(`Grid should be a real floating dtype, got ${grid.dtype}`)
  return { dim, mode, padding, align }
}

const each = (dim: number, f: (d: number) => string, separator = '\n  '): string => Array.from({ length: dim }, (_, d) => f(d)).join(separator)

/** Nested loops over the interpolation taps `k0, k1, ...` of all dimensions around `body`. */
const overTaps = (dim: number, taps: number, body: string): string =>
  each(dim, (d) => `for (var k${d} = 0; k${d} < ${taps}; k${d}++) {`, ' ') + `\n    ${body}\n  ` + '}'.repeat(dim)

/** WGSL position of the tap `(k0, k1, ...)` within one image, or a negative value if a tap lies outside. */
const tapOffset = (dim: number): string =>
  Array.from({ length: dim }, (_, d) => `t${d}.i[k${d}]`).reduce((acc, index, d) => `(${acc}) * M[${SIZE + d}] + ${index}`)

/**
 * WGSL shared by all kernels: coordinates, padding and interpolation weights of one dimension. The padding mode
 * and whether corners are aligned are read from the meta buffer.
 */
function common(dim: number, mode: InterpolationMode): string {
  const taps = TAPS[mode]
  const weights = {
    nearest: `
  let p = padded(u, size);
  t.i[0] = inside(i32(round(p.x)), size);
  t.w[0] = 1.0;`,
    bilinear: `
  let p = padded(u, size);
  let f = floor(p.x);
  let a = p.x - f;
  let slope = p.y * f32(size - M[${ALIGN}]) / 2.0;
  t.i[0] = inside(i32(f), size);
  t.i[1] = inside(i32(f) + 1, size);
  t.w = array<f32, 2>(1.0 - a, a);
  t.d = array<f32, 2>(-slope, slope);`,
    bicubic: `
  let f = floor(u);
  let a = u - f;
  let b = 1.0 - a;
  t.w[0] = ((A * (a + 1.0) - 5.0 * A) * (a + 1.0) + 8.0 * A) * (a + 1.0) - 4.0 * A;
  t.w[1] = ((A + 2.0) * a - (A + 3.0)) * a * a + 1.0;
  t.w[2] = ((A + 2.0) * b - (A + 3.0)) * b * b + 1.0;
  t.w[3] = ((A * (b + 1.0) - 5.0 * A) * (b + 1.0) + 8.0 * A) * (b + 1.0) - 4.0 * A;
  for (var k = 0; k < 4; k++) { t.i[k] = inside(i32(padded(f + f32(k - 1), size).x), size); }`,
  }[mode]
  return `
const A = -0.75;
const DIM = ${dim};
const MARGIN = ${margin(mode)};
/** Index (negative if outside), weight and derivative of the weight by the grid value for each tap. */
struct Taps { i: array<i32, ${taps}>, w: array<f32, ${taps}>, d: array<f32, ${taps}> }
fn inside(j: i32, size: i32) -> i32 { return select(-1, j, j >= 0 && j < size); }
/** Coordinate reflected into the range given by twice its bounds, and the derivative of the reflection. */
fn reflected(v: f32, low2: f32, high2: f32) -> vec2<f32> {
  if (low2 == high2) { return vec2<f32>(0.0); }
  let low = low2 / 2.0;
  let span = (high2 - low2) / 2.0;
  let away = abs(v - low);
  let direction = select(1.0, -1.0, v < low);
  let flips = floor(away / span);
  let extra = away - flips * span;
  if (flips - 2.0 * floor(flips / 2.0) == 0.0) { return vec2<f32>(extra + low, direction); }
  return vec2<f32>(span - extra + low, -direction);
}
fn clipped(v: vec2<f32>, size: i32) -> vec2<f32> {
  if (v.x <= 0.0) { return vec2<f32>(0.0); }
  if (v.x >= f32(size - 1)) { return vec2<f32>(f32(size - 1), 0.0); }
  return v;
}
fn padded(v: f32, size: i32) -> vec2<f32> {
  if (M[${PADDING}] == 0) { return vec2<f32>(v, 1.0); }
  if (M[${PADDING}] == 1) { return clipped(vec2<f32>(v, 1.0), size); }
  if (M[${ALIGN}] == 1) { return clipped(reflected(v, 0.0, 2.0 * f32(size - 1)), size); }
  return clipped(reflected(v, -1.0, 2.0 * f32(size) - 1.0), size);
}
fn unnormalize(g: f32, size: i32) -> f32 {
  if (M[${ALIGN}] == 1) { return (g + 1.0) / 2.0 * f32(size - 1); }
  return ((g + 1.0) * f32(size) - 1.0) / 2.0;
}
fn taps(g: f32, size: i32) -> Taps {
  var t: Taps;
  let u = unnormalize(g, size);${weights}
  return t;
}
fn bin(g: f32, size: i32) -> i32 {
  return clamp(i32(floor(padded(unnormalize(g, size), size).x)), -MARGIN, size + MARGIN - 1) + MARGIN;
}`
}

/** WGSL loading the taps `t0, t1, ...` (in the order of the spatial dimensions) of the sample at grid position `g`. */
const loadTaps = (dim: number): string => each(dim, (d) => `let t${d} = taps(G[g + ${dim - 1 - d}], M[${SIZE + d}]);`)

/** Meta buffer of the kernels. */
function meta(spec: GridSampleSpec, channels: number, samples: number, inputShape: Shape, offsets: number[], maps: number[][]): Int32Array {
  const out = new Int32Array(MAPS + maps.length * maps[0].length)
  out.set([channels, samples, maps[0].length], CHANNELS)
  out.set(inputShape.slice(-spec.dim), SIZE)
  out.set(offsets, OFFSET_A)
  out.set([Number(spec.align), PADDINGS.indexOf(spec.padding)], ALIGN)
  maps.forEach((map, k) => out.set(map, MAPS + k * map.length))
  return out
}

/** The dimensions and interpolation modes that exist, and each with the dtypes of the images. */
const SPECS: [number, InterpolationMode][] = product([2, 3], ['nearest', 'bilinear', 'bicubic'] as InterpolationMode[]).filter(([dim, mode]) => dim === 2 || mode !== 'bicubic')
const typed = (specs = SPECS): [number, InterpolationMode, DType][] => specs.flatMap(([dim, mode]) => (['float32', 'complex64'] as DType[]).map((dtype): [number, InterpolationMode, DType] => [dim, mode, dtype]))

/** For each element of the broadcast batch `full`, the flat index of the element of the batch `own` it reads. */
export function batchMap(own: Shape, full: Shape): number[] {
  const lead = full.length - own.length
  return Array.from({ length: sizeOf(full) }, (_, n) => {
    let [index, rest] = [0, n]
    const position = new Array<number>(full.length).fill(0)
    for (let d = full.length - 1; d >= 0; d--) {
      position[d] = rest % full[d]
      rest = Math.floor(rest / full[d])
    }
    own.forEach((size, d) => (index = index * size + (size === 1 ? 0 : position[d + lead])))
    return index
  })
}

const identity = (n: number): number[] => Array.from({ length: n }, (_, i) => i)

const forwardKernel = defineKernels('gridSample:forward', typed(), (dim, mode, dtype) => {
  const type = wgslType(dtype)
  return `${common(dim, mode)}
${kernelHead(`@group(0) @binding(1) var<storage, read> X: array<${type}>;
@group(0) @binding(2) var<storage, read> G: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<${type}>;`)}
  let n = i / (M[${CHANNELS}] * M[${SAMPLES}]);
  let g = M[${OFFSET_GRID}] + (M[${MAPS} + M[${BATCH}] + n] * M[${SAMPLES}] + i % M[${SAMPLES}]) * DIM;
  ${loadTaps(dim)}
  let x = M[${OFFSET_A}] + (M[${MAPS} + n] * M[${CHANNELS}] + (i / M[${SAMPLES}]) % M[${CHANNELS}]) * ${each(dim, (d) => `M[${SIZE + d}]`, ' * ')};
  var acc = ${type}();
  ${overTaps(dim, TAPS[mode], `if (${each(dim, (d) => `t${d}.i[k${d}] >= 0`, ' && ')}) { acc += ${each(dim, (d) => `t${d}.w[k${d}]`, ' * ')} * X[x + ${tapOffset(dim)}]; }`)}
  O[i] = acc;
}`
})

/**
 * Sample `x` of shape `(batchX, channels, *spatial)` at `grid` of shape `(batchGrid, *samples, dim)`. Batch `n` of
 * the result reads the batches `xMap[n]` and `gridMap[n]`.
 */
export function sampleKernel(x: Tensor, grid: Tensor, xMap: number[], gridMap: number[], spec: GridSampleSpec): Tensor {
  // copies of views that are not contiguous are only needed by the kernel
  return tidy(() => {
    const [image, g] = [contiguous(x), contiguous(grid)]
    const [channels, samples] = [x.shape[1], sizeOf(grid.shape.slice(1, -1))]
    const out = Tensor.empty([xMap.length, channels, ...grid.shape.slice(1, -1)], x.dtype)
    run(
      ...forwardKernel(spec.dim, spec.mode, x.dtype),
      meta(spec, channels, samples, x.shape, [image.offset, g.offset], [xMap, gridMap]),
      [{ buffer: image.storage.buffer }, { buffer: g.storage.buffer }, { buffer: out.storage.buffer, write: true }],
      out.size,
      2 * TAPS[spec.mode] ** spec.dim,
    )
    return out
  })
}

const adjointKernelOf = defineKernels('gridSample:adjoint', typed(), (dim, mode, dtype) => {
  const type = wgslType(dtype)
  const [low, high] = REACH[mode]
  const size = (d: number): string => `M[${SIZE + d}]`
  const cellBin = Array.from({ length: dim }, (_, d) => `b${d}`).reduce((acc, b, d) => `(${acc}) * (${size(d)} + 2 * MARGIN) + ${b}`, `M[${MAPS} + M[${BATCH}] + n]`)
  const hits = each(dim, (d) => `var w${d} = 0.0; for (var k = 0; k < ${TAPS[mode]}; k++) { if (t${d}.i[k] == c${d}) { w${d} += t${d}.w[k]; } }`)
  return `${common(dim, mode)}
${kernelHead(`@group(0) @binding(1) var<storage, read> Y: array<${type}>;
@group(0) @binding(2) var<storage, read> G: array<f32>;
@group(0) @binding(3) var<storage, read> order: array<i32>;
@group(0) @binding(4) var<storage, read> start: array<i32>;
@group(0) @binding(5) var<storage, read_write> O: array<${type}>;`)}
  let cells = ${each(dim, size, ' * ')};
  let n = i / (M[${CHANNELS}] * cells);
  var rest = i % cells;
  ${Array.from({ length: dim }, (_, k) => dim - 1 - k)
    .map((d) => `let c${d} = rest % ${size(d)}; rest = rest / ${size(d)};`)
    .join('\n  ')}
  let y = M[${OFFSET_A}] + (M[${MAPS} + n] * M[${CHANNELS}] + (i / cells) % M[${CHANNELS}]) * M[${SAMPLES}];
  let grid = M[${OFFSET_GRID}] + M[${MAPS} + M[${BATCH}] + n] * M[${SAMPLES}] * DIM;
  var acc = ${type}();
  ${each(dim, (d) => `for (var b${d} = c${d} + MARGIN + ${low}; b${d} <= c${d} + MARGIN + ${high}; b${d}++) {`, ' ')}
    let cell = ${cellBin};
    for (var q = start[cell]; q < start[cell + 1]; q++) {
      let g = grid + order[q] * DIM;
      ${loadTaps(dim)}
      ${hits}
      acc += ${each(dim, (d) => `w${d}`, ' * ')} * Y[y + order[q]];
    }
  ${'}'.repeat(dim)}
  O[i] = acc;
}`
})

/**
 * Adjoint of `sampleKernel` with respect to `x`: distributes `y` of shape `(batchY, channels, *samples)` onto images
 * of shape `(batch, channels, *inputShape)`.
 */
export function adjointKernel(y: Tensor, grid: Tensor, table: GridSampleTable, yMap: number[], gridMap: number[], spec: GridSampleSpec): Tensor {
  // copies of views that are not contiguous are only needed by the kernel
  return tidy(() => {
    const [values, g] = [contiguous(y), contiguous(grid)]
    const [channels, samples] = [y.shape[1], sizeOf(grid.shape.slice(1, -1))]
    const inputShape = table.inputShape.slice(-spec.dim)
    const out = Tensor.empty([yMap.length, channels, ...inputShape], y.dtype)
    run(
      ...adjointKernelOf(spec.dim, spec.mode, y.dtype),
      meta(spec, channels, samples, inputShape, [values.offset, g.offset], [yMap, gridMap]),
      [
        { buffer: values.storage.buffer },
        { buffer: g.storage.buffer },
        { buffer: table.order.storage.buffer },
        { buffer: table.start.storage.buffer },
        { buffer: out.storage.buffer, write: true },
      ],
      out.size,
      (8 * TAPS[spec.mode] ** spec.dim * Math.max(1, samples)) / Math.max(1, sizeOf(inputShape)),
    )
    return out
  })
}

const gridKernel = defineKernels(
  'gridSample:grid',
  typed(SPECS.filter(([, mode]) => mode === 'bilinear')),
  (dim, mode, dtype) => {
  const type = wgslType(dtype)
  const cotangentAt = `Y[M[${OFFSET_B}] + (n * M[${CHANNELS}] + c) * M[${SAMPLES}] + s]`
  const weight = each(dim, (d) => `select(t${d}.w[k${d}], t${d}.d[k${d}], e == ${d})`, ' * ')
  return `${common(dim, mode)}
${kernelHead(`@group(0) @binding(1) var<storage, read> X: array<${type}>;
@group(0) @binding(2) var<storage, read> G: array<f32>;
@group(0) @binding(3) var<storage, read> Y: array<${type}>;
@group(0) @binding(4) var<storage, read_write> O: array<f32>;`)}
  let n = i / (M[${SAMPLES}] * DIM);
  let s = (i / DIM) % M[${SAMPLES}];
  let e = DIM - 1 - i % DIM;
  let g = M[${OFFSET_GRID}] + (n * M[${SAMPLES}] + s) * DIM;
  ${loadTaps(dim)}
  let cells = ${each(dim, (d) => `M[${SIZE + d}]`, ' * ')};
  var total = 0.0;
  for (var c = 0; c < M[${CHANNELS}]; c++) {
    let x = M[${OFFSET_A}] + (n * M[${CHANNELS}] + c) * cells;
    var acc = ${type}();
    ${overTaps(dim, 2, `if (${each(dim, (d) => `t${d}.i[k${d}] >= 0`, ' && ')}) { acc += ${weight} * X[x + ${tapOffset(dim)}]; }`)}
    total += ${isComplex(dtype) ? `dot(${cotangentAt}, acc)` : `${cotangentAt} * acc`};
  }
  O[i] = total;
}`
})

/**
 * Cotangent of the grid of `sampleKernel` for the cotangent `gradOutput` of its result, for equal batches:
 * `x` is `(batch, channels, *spatial)`, `grid` is `(batch, *samples, dim)` and `gradOutput` is `(batch, channels, *samples)`.
 */
function gridGradKernel(x: Tensor, grid: Tensor, gradOutput: Tensor, spec: GridSampleSpec): Tensor {
  // copies of views that are not contiguous are only needed by the kernel
  return tidy(() => {
    const dtype = isComplex(x.dtype) || isComplex(gradOutput.dtype) ? 'complex64' : 'float32'
    const [image, g, cotangent] = [contiguous(cast(x, dtype)), contiguous(grid), contiguous(cast(gradOutput, dtype))]
    const [channels, samples] = [x.shape[1], sizeOf(grid.shape.slice(1, -1))]
    const out = Tensor.empty(grid.shape, 'float32')
    const batch = identity(x.shape[0])
    run(
      ...gridKernel(spec.dim, spec.mode, dtype),
      meta(spec, channels, samples, x.shape, [image.offset, g.offset, cotangent.offset], [batch, batch]),
      [{ buffer: image.storage.buffer }, { buffer: g.storage.buffer }, { buffer: cotangent.storage.buffer }, { buffer: out.storage.buffer, write: true }],
      out.size,
      channels * 2 ** (spec.dim + 1),
    )
    return out
  })
}

/** The cells depend on the mode only through their margin, which nearest and bilinear share. */
const binMode = (mode: InterpolationMode): InterpolationMode => (mode === 'nearest' ? 'bilinear' : mode)
const binKernelOf = defineKernels('gridSample:bin', SPECS.filter(([, mode]) => mode === binMode(mode)), (dim, mode) => {
  const bins = Array.from({ length: dim }, (_, d) => `bin(G[g + ${dim - 1 - d}], M[${SIZE + d}])`).reduce((acc, b, d) => `(${acc}) * (M[${SIZE + d}] + 2 * MARGIN) + ${b}`, `i / M[${SAMPLES}]`)
  return `${common(dim, mode)}
${kernelHead(`@group(0) @binding(1) var<storage, read> G: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<i32>;`)}
  let g = M[${OFFSET_GRID}] + i * DIM;
  O[i] = ${bins};
}`
})

/** The cell of each sample of `grid` with shape `(batch, *samples, dim)`, numbered over batches and padded cells. */
function binKernel(grid: Tensor, inputShape: Shape, spec: GridSampleSpec): Tensor {
  // copies of views that are not contiguous are only needed by the kernel
  return tidy(() => {
    const g = contiguous(grid)
    const samples = sizeOf(grid.shape.slice(1, -1))
    const out = Tensor.empty([grid.shape[0], samples], 'int32')
    run(...binKernelOf(spec.dim, binMode(spec.mode)), meta(spec, 1, samples, inputShape, [0, g.offset], [[0]]), [{ buffer: g.storage.buffer }, { buffer: out.storage.buffer, write: true }], out.size, 4)
    return out
  })
}

/** Build the table for the adjoint of sampling images of spatial shape `inputShape` at `grid` of shape `(batch, *samples, dim)`. */
export async function tableKernel(grid: Tensor, inputShape: Shape, spec: GridSampleSpec): Promise<GridSampleTable> {
  const shape = inputShape.slice(-spec.dim)
  const binned = binKernel(grid.detach(), shape, spec)
  const bins = (await binned.data()) as Int32Array
  binned.dispose()
  const samples = sizeOf(grid.shape.slice(1, -1))
  const count = grid.shape[0] * shape.reduce((a, n) => a * (n + 2 * margin(spec.mode)), 1)
  const start = new Int32Array(count + 1)
  for (const b of bins) start[b + 1]++
  for (let b = 0; b < count; b++) start[b + 1] += start[b]
  const next = start.slice(0, count)
  const order = new Int32Array(Math.max(1, bins.length))
  bins.forEach((b, j) => (order[next[b]++] = j % samples))
  return { order: tensor(order), start: tensor(start), inputShape: shape }
}

function checkShapes(image: Tensor, grid: Tensor, dim: number): void {
  if (image.rank !== dim + 2 || grid.rank !== dim + 2) {
    throw new Error(`For a ${dim}D sampling, the image has to be (batch, channels, *spatial) and the grid (batch, *samples, ${dim})`)
  }
  if (image.shape[0] !== grid.shape[0]) throw new Error(`image and grid must have same batch size, got [${image.shape}] and [${grid.shape}]`)
}

/**
 * Table that the adjoint of sampling at `grid` needs, which is also the gradient of `gridSample` with respect to its
 * input. Reads the grid back once.
 *
 * `grid` has shape `(batch, *samples, 2 | 3)` and `inputShape` is the spatial shape of the sampled images.
 */
export function gridSampleTable(grid: Tensor, inputShape: Shape, options: GridSampleOptions = {}): Promise<GridSampleTable> {
  return tableKernel(grid, inputShape, gridSampleSpec(grid, options))
}

/**
 * Sample `input` of shape `(batch, channels, y, x)` or `(batch, channels, z, y, x)` at the positions `grid` of shape
 * `(batch, *samples, 2 | 3)`, as `torch.nn.functional.grid_sample`. Returns `(batch, channels, *samples)`.
 *
 * The last dimension of the grid holds the normalised coordinates in the order (x, y) or (x, y, z), from -1 to 1 over
 * the input. Differentiable with respect to `grid` for bilinear interpolation. The gradient with respect to `input`
 * needs the `table` from `gridSampleTable` for the same grid.
 */
export function gridSample(input: Tensor, grid: Tensor, options: GridSampleOptions & { table?: GridSampleTable } = {}): Tensor {
  const spec = gridSampleSpec(grid, options)
  checkShapes(input, grid, spec.dim)
  const batch = identity(input.shape[0])
  return record(sampleKernel(input, grid, batch, batch, spec), [input, grid], (g) => {
    let gradInput: Tensor | null = null
    let gradGrid: Tensor | null = null
    if (input.requiresGrad) {
      if (!options.table) throw new Error('The gradient of gridSample with respect to its input needs the table of gridSampleTable')
      gradInput = gridSampleAdjoint(g, grid, options.table, options)
    }
    if (grid.requiresGrad) {
      if (spec.mode !== 'bilinear') throw new Error('The gradient with respect to the grid is only implemented for bilinear interpolation')
      gradGrid = gridGradKernel(input, grid, g, spec)
    }
    return [gradInput, gradGrid]
  })
}

/**
 * Adjoint of `gridSample` with respect to its input: maps `y` of shape `(batch, channels, *samples)` to
 * `(batch, channels, *table.inputShape)`. Differentiable with respect to `y`, and to `grid` for bilinear interpolation.
 */
export function gridSampleAdjoint(y: Tensor, grid: Tensor, table: GridSampleTable, options: GridSampleOptions = {}): Tensor {
  const spec = gridSampleSpec(grid, options)
  checkShapes(y, grid, spec.dim)
  const batch = identity(y.shape[0])
  return record(adjointKernel(y, grid, table, batch, batch, spec), [y, grid], (g) => {
    let gradGrid: Tensor | null = null
    if (grid.requiresGrad) {
      if (spec.mode !== 'bilinear') throw new Error('The gradient with respect to the grid is only implemented for bilinear interpolation')
      gradGrid = gridGradKernel(g, grid, y, spec)
    }
    return [y.requiresGrad ? gridSample(g, grid, { ...options, table }) : null, gradGrid]
  })
}
