/** What the viewers show: planes and intensity statistics of the result, planes and sample positions of the input. */
import * as mr2 from "mr2";
import type { Display, KspacePlane, Orientation, Requests, Slice, Trajectory, WindowStats } from "./protocol";

type IData = mr2.data.IData;
type KData = mr2.data.KData;
type Tensor = mr2.Tensor;

/** Values of `tensor` on the host; the tensors that `fn` creates are freed. */
const read = (fn: () => Tensor) => mr2.tidyAsync((own) => own(fn).data()) as Promise<Float32Array>;

/** Select the leading dimensions of `x` at `indices`. */
const at = (x: Tensor, indices: number[]) => indices.reduce((selected, index) => selected.select(0, index), x);

function checkBatch(batch: number[], dims: number[]) {
  if (batch.length !== dims.length || batch.some((index, i) => !(index >= 0 && index < dims[i]))) throw new Error("Batch index out of range");
}

/** The displayed component along the coil dimension `axis`. Coils are only combined for the magnitude, as RSS has no phase. */
function displayValues(data: Tensor, axis: number, { component, coil }: Display): Tensor {
  if (coil === undefined) {
    if (component === "magnitude") return mr2.utils.vectorNorm(data, axis);
    if (data.shape.at(axis) !== 1) throw new Error("Select a coil to view complex components");
    coil = 0;
  }
  if (!(coil >= 0 && coil < data.shape.at(axis)!)) throw new Error("Coil index out of range");
  const values = data.select(axis, coil);
  const complex = mr2.isComplex(values.dtype);
  if (component === "magnitude") return values.abs();
  if (component === "phase") return complex ? values.angle() : values.lt(0).cast("float32").mul(Math.PI);
  if (component === "real") return complex ? values.real() : values;
  return complex ? values.imag() : mr2.zerosLike(values);
}

/** One 2D plane of the image in the requested orientation. */
export async function slice(image: IData, { orientation, index, batch, display }: Requests["slice"][0]): Promise<Slice> {
  const axis = (["yx", "zx", "zy"] as Orientation[]).indexOf(orientation);
  const shape = image.shape;
  checkBatch(batch, shape.slice(0, -4));
  if (!(index >= 0 && index < shape.at(axis - 3)!)) throw new Error("Slice index out of range");
  const data = await read(() => displayValues(at(image.data.expand(shape), batch).select(axis + 1, index), 0, display));
  const [rows, columns] = shape.slice(-3).filter((_, i) => i !== axis);
  return { data, shape: [rows, columns] };
}

/** Name of each dimension before the coils: the counter that varies along it if there is exactly one. */
export function batchLabels(image: IData): string[] {
  const shape = image.shape;
  return shape.slice(0, -4).map((size, axis) => {
    const names = (image.header.idx.items() as [string, Tensor][])
      .filter(([, counter]) => size > 1 && counter.rank >= shape.length - axis && counter.shape.at(axis - shape.length) === size)
      .map(([name]) => name);
    return names.length === 1 ? names[0][0].toUpperCase() + names[0].slice(1) : `Dim ${axis + 1}`;
  });
}

/** Intensity distribution and geometry of the selected display component. `mapping` names the maps of a quantitative result. */
export async function stats(image: IData, mapping: { axis: number; labels: string[] } | null, { batch, display }: Requests["stats"][0]): Promise<WindowStats> {
  const shape = image.shape;
  checkBatch(batch, shape.slice(0, -4));
  const labels = batchLabels(image);
  if (mapping) labels[mapping.axis] = "Map";
  // one intensity window across the slices of a 2D stack
  const selection = batch.map((index, i) => (labels[i] === "Slice" ? null : [index, index + 1])) as mr2.Index[];
  const values = await read(() => displayValues(image.data.expand(shape).index(...selection), -4, display));
  let finite = values.filter(Number.isFinite).sort();
  if (!finite.length) finite = new Float32Array(1);
  const percentile = (q: number) => {
    const position = (q / 100) * (finite.length - 1);
    const low = Math.floor(position);
    return finite[low] + (position - low) * (finite[Math.min(low + 1, finite.length - 1)] - finite[low]);
  };
  const lo = percentile(0);
  let [p001, p01, p99, p999, hi] = [0.1, 1, 99, 99.9, 100].map(percentile);
  if (lo === hi) hi = lo + Math.max(1, Math.abs(lo) * 0.01);
  if (p01 === p99) [p01, p99] = [lo, hi];
  if (p001 === p999) [p001, p999] = [lo, hi];
  const histogram = Array<number>(128).fill(0);
  for (const value of finite) histogram[Math.min(127, Math.floor(((value - lo) / (hi - lo)) * 128))]++;
  const [z, y, x] = image.header.resolution.zyx.map((meters) => meters * 1000);
  return { p01, p99, robust: [p001, p999], extent: [lo, hi], histogram, spacing: [z, y, x], batch_labels: labels, map_labels: mapping?.labels ?? [], map_axis: mapping?.axis ?? null };
}

/** Log magnitude (-80..0 dB relative to `peak`) and phase (-pi..pi) of interleaved complex `samples` as bytes, magnitudes first. */
function encodeSamples(samples: Float32Array, peak: number, missing?: Uint8Array): Uint8Array {
  const count = samples.length / 2;
  const pixels = new Uint8Array((missing ? 3 : 2) * count);
  for (let i = 0; i < count; i++) {
    const [re, im] = [samples[2 * i], samples[2 * i + 1]];
    if (missing?.[i]) continue;
    const magnitude = Math.hypot(re, im) / (peak > 0 ? peak : 1);
    pixels[i] = Math.round(255 * (1 + Math.log10(Math.max(magnitude, 1e-4)) / 4));
    pixels[count + i] = Math.round((255 * (Math.atan2(im, re) / Math.PI + 1)) / 2);
    if (missing) pixels[2 * count + i] = 255;
  }
  return pixels;
}

/** Replace samples that are not finite by zero. */
function zeroNonFinite(samples: Float32Array): Float32Array {
  for (let i = 0; i < samples.length; i += 2) if (!Number.isFinite(samples[i]) || !Number.isFinite(samples[i + 1])) samples[i] = samples[i + 1] = 0;
  return samples;
}

/** Grid positions (kz, ky) of each readout and kx of each sample for Cartesian lines, independent of how they are packed. */
async function gridAxes(raw: KData, batch: number[]): Promise<[z: Int32Array, y: Int32Array, x: Int32Array] | null> {
  const { traj, header, data } = raw;
  const [k2, k1, k0] = data.shape.slice(-3);
  if (traj.kz.shape.at(-1) !== 1 || traj.ky.shape.at(-1) !== 1 || traj.kx.shape.at(-3) !== 1 || traj.kx.shape.at(-2) !== 1) return null;
  const axes: { positions: Int32Array; shape: number[] }[] = [];
  for (const [coordinate, size] of [[traj.kz, header.encodingMatrix.z], [traj.ky, header.encodingMatrix.y], [traj.kx, header.encodingMatrix.x]] as const) {
    const shape = coordinate.shape.slice(-3);
    const values = await read(() => at(coordinate.expand([...data.shape.slice(0, -4), 1, ...shape]), [...batch, 0]));
    const positions = Int32Array.from(values, (value) => Math.round(value) + Math.floor(size / 2));
    if (values.some((value) => Math.abs(value - Math.round(value)) > traj.gridDetectionTolerance) || positions.some((p) => p < 0 || p >= size)) return null;
    axes.push({ positions, shape });
  }
  const [zAxis, yAxis, { positions: x }] = axes;
  if (Math.max(zAxis.shape[0], yAxis.shape[0]) !== k2 || Math.max(zAxis.shape[1], yAxis.shape[1]) !== k1 || x.length !== k0) return null;
  const broadcast = ({ positions, shape }: (typeof axes)[number]) =>
    Int32Array.from({ length: k2 * k1 }, (_, i) => positions[(Math.floor(i / k1) % shape[0]) * shape[1] + ((i % k1) % shape[1])]);
  const [z, y] = [broadcast(zAxis), broadcast(yAxis)];
  if (new Set(x).size !== x.length || new Set(z.map((value, i) => value * header.encodingMatrix.y + y[i])).size !== z.length) return null;
  return [z, y, x];
}

/** One input plane as log magnitude, phase and, if samples are missing, a mask. Large planes keep the strongest sample of each block. */
export async function kspace(raw: KData, { indices }: Requests["kspace"][0]): Promise<KspacePlane> {
  const batches = raw.data.shape.slice(0, -4);
  const coils = raw.data.shape.at(-4)!;
  const [k2, k1, k0] = raw.data.shape.slice(-3);
  const batch = indices.length ? indices.slice(0, -2) : batches.map(() => 0);
  const coil = indices.at(-2) ?? 0;
  checkBatch(batch, batches);
  if (!(coil >= 0 && coil < coils)) throw new Error("Coil out of range");
  const axes = await gridAxes(raw, batch);
  const [partitions, rows, columns] = axes ? raw.header.encodingMatrix.zyx : [k2, k1, k0];
  const partition = indices.at(-1) ?? (axes ? Math.floor(partitions / 2) : 0);
  if (!(partition >= 0 && partition < partitions)) throw new Error("Partition out of range");

  const data = zeroNonFinite(await read(() => at(raw.data, [...batch, coil])));
  // readouts of the plane: their position in the data and their row
  const lines = axes
    ? Array.from(axes[0], (z, i) => [i, axes[1][i], z]).filter(([, , z]) => z === partition)
    : Array.from({ length: k1 }, (_, y) => [partition * k1 + y, y]);
  const [dy, dx] = [Math.ceil(rows / 1024), Math.ceil(columns / 1024)];
  const display: [number, number] = [Math.ceil(rows / dy), Math.ceil(columns / dx)];
  // the strongest acquired sample of each block: taking every nth point could miss all lines of an accelerated scan
  const magnitude = new Float32Array(display[0] * display[1]).fill(-1);
  const plane = new Float32Array(2 * magnitude.length);
  for (const [line, y] of lines) {
    for (let sample = 0; sample < k0; sample++) {
      const source = 2 * (line * k0 + sample);
      const target = Math.floor(y / dy) * display[1] + Math.floor((axes ? axes[2][sample] : sample) / dx);
      const amplitude = Math.hypot(data[source], data[source + 1]);
      if (amplitude <= magnitude[target]) continue;
      magnitude[target] = amplitude;
      plane.set(data.subarray(source, source + 2), 2 * target);
    }
  }
  const missing = Uint8Array.from(magnitude, (value) => +(value < 0));
  const mask = missing.some(Boolean);
  const pixels = encodeSamples(plane, magnitude.reduce((a, b) => Math.max(a, b), 0), mask ? missing : undefined);
  return { shape: [...batches, coils, partitions, rows, columns], display, indices: [...batch, coil, partition], cartesian: axes !== null, stride: [dy, dx], origin: [0, 0], mask, pixels };
}

/** `count` of `total` positions in ascending order, chosen without replacement with a fixed seed. */
function choose(total: number, count: number): number[] {
  const all = Array.from({ length: total }, (_, i) => i);
  if (count >= total) return all;
  const rng = new mr2.Generator(0);
  for (let i = 0; i < count; i++) {
    const j = i + Math.floor(rng.next() * (total - i));
    [all[i], all[j]] = [all[j], all[i]];
  }
  return all.slice(0, count).sort((a, b) => a - b);
}

/** Sample positions (kx, ky) of one plane in readout order and, with `coil`, the values there. */
export async function trajectory(raw: KData, { batch, partition, coil }: Requests["trajectory"][0]): Promise<Trajectory> {
  const shape = raw.data.shape;
  const [coils, partitions, rows, columns] = shape.slice(-4);
  checkBatch(batch, shape.slice(0, -4));
  if (!(partition >= 0 && partition < partitions)) throw new Error("Partition out of range");
  if (coil !== undefined && !(coil >= 0 && coil < coils)) throw new Error("Coil out of range");
  const selected = [...batch, coil ?? 0, partition];
  const [kx, ky, kz] = await Promise.all([raw.traj.kx, raw.traj.ky, raw.traj.kz].map((axis) => read(() => at(axis.expand(shape), selected))));
  // Keep every readout where possible. A fixed stride can alias interleaved spokes, so very large planes are sampled randomly.
  const limit = 262144;
  const count = Math.min(rows, Math.floor(limit / Math.min(columns, 8)));
  const samples = Math.min(columns, Math.floor(limit / count));
  const readouts = choose(rows, count);
  const positions = Array.from({ length: samples }, (_, i) => Math.floor((i * (columns - 1)) / Math.max(samples - 1, 1)));
  const at2 = readouts.flatMap((row) => positions.map((column) => row * columns + column));
  const result: Trajectory = {
    display: [count, samples],
    projection: kz.some((value) => value !== kz[0]),
    readouts: rows,
    subsampled: samples < columns || count < rows,
    points: Float32Array.from({ length: 2 * at2.length }, (_, i) => (i % 2 ? ky : kx)[at2[i >> 1]]),
  };
  if (coil === undefined) return result;
  const plane = zeroNonFinite(await read(() => at(raw.data, selected)));
  let peak = 0;
  for (let i = 0; i < plane.length; i += 2) peak = Math.max(peak, Math.hypot(plane[i], plane[i + 1]));
  const values = encodeSamples(Float32Array.from({ length: 2 * at2.length }, (_, i) => plane[2 * at2[i >> 1] + (i % 2)]), peak);
  return { ...result, shape: [...shape], indices: selected, values };
}
