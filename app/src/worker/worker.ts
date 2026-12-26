/// <reference lib="webworker" />
/** The worker that owns the library: it holds the measurement and the result and answers the requests of the page. */
import * as mr2 from "mr2";
import { algorithms, describe } from "@/algorithms";
import type { Context } from "@/algorithms/algorithm";
import { locate } from "@/networks";
import { postprocess } from "./postprocessing";
import { loadNoise, preprocess, readInput, separateSliceStacks, type Input } from "./preprocessing";
import type { Reply, Request, Requests } from "./protocol";
import { kspace, slice, stats, trajectory } from "./views";

type IData = mr2.data.IData;

let input: (Input & { file: File }) | null = null;
let result: { image: IData; mapping: { axis: number; labels: string[] } | null } | null = null;

const post = (reply: Reply, transfer: Transferable[] = []) => self.postMessage(reply, transfer);

function need<T>(value: T | null, message: string): T {
  if (value === null) throw new Error(message);
  return value;
}
/** Number of measurements that were asked for. */
let loads = 0;
const measurement = () => need(input, "No measurement loaded");
const image = () => need(result, "No reconstruction available");

/** The adapter of WebGPU, asked for `attempts` times within a second: a browser that just started has none yet. */
async function findAdapter(attempts: number): Promise<GPUAdapter | null> {
  for (; navigator.gpu && attempts > 0; attempts--, await new Promise((resolve) => setTimeout(resolve, 100))) {
    const adapter = await navigator.gpu.requestAdapter().catch(() => null);
    if (adapter) return adapter;
  }
  return null;
}

const handlers: { [K in keyof Requests]: (args: Requests[K][0]) => Promise<Requests[K][1]> } = {
  async init({ backend, ortPath, modelsPath }) {
    // the networks are looked for while the library starts
    const located = locate(ortPath, modelsPath);
    const gpu = await findAdapter(backend ? 1 : 10);
    await mr2.init({ backend: backend ?? (gpu ? "gpu" : "cpu") });
    await located;
    return { backend: mr2.backend.backend(), threads: mr2.backend.threads(), algorithms: describe(!!gpu) };
  },

  async load({ file, trajectory }) {
    input = result = null;
    const load = ++loads;
    const read = { ...(await readInput(file, trajectory)), file };
    // a measurement that was chosen later stays
    if (load === loads) input = read;
    return { format: read.format, shape: [...read.kdata.data.shape] };
  },

  async run({ params, noise, files }) {
    const { kdata: raw, file, calibration: readCalibration } = measurement();
    const algorithm = need(algorithms.find(({ id }) => id === params.algorithm) ?? null, `Unknown algorithm ${params.algorithm}`);
    const started = performance.now();
    const progress: Context["progress"] = (stage, iteration, iterations) => post({ progress: { stage, iteration, iterations } });
    result = null;
    progress("Preprocessing");
    const noiseFile = params.prewhitening === "embedded" ? file : params.prewhitening === "upload" ? need(noise ?? null, "Select a noise file") : null;
    const [kdata, calibration] = preprocess(raw, (await readCalibration?.()) ?? null, noiseFile && (await loadNoise(noiseFile)), params.compressed_coils as number);
    progress("Reconstructing");
    const context: Context = { calibration, coils: kdata.data.shape.at(-4)!, files, progress };
    let image = await algorithm.run(kdata, params, context);
    if (!algorithm.maps) image = await postprocess(image, params, context);
    image = await separateSliceStacks(image);
    // the queued work is part of the reconstruction time
    await mr2.backend.sync();
    result = { image, mapping: algorithm.maps?.(params) ?? null };
    return { shape: image.shape, seconds: (performance.now() - started) / 1000 };
  },

  slice: (args) => slice(image().image, args),
  stats: (args) => stats(image().image, image().mapping, args),
  kspace: (args) => kspace(measurement().kdata, args),
  trajectory: (args) => trajectory(measurement().kdata, args),
  // maps keep their values, the frames of images their contrast
  dicom: ({ name }) => image().image.toDicom({ seriesDescription: name, rescaleSlope: image().mapping ? "frame" : 1 }),
};

/** The buffers of the typed arrays of a reply, which are moved to the page instead of copied. */
const buffers = (value: unknown): ArrayBuffer[] =>
  ArrayBuffer.isView(value) ? (value.buffer instanceof ArrayBuffer ? [value.buffer] : []) : value !== null && typeof value === "object" ? Object.values(value).flatMap(buffers) : [];

self.onmessage = async ({ data: { id, type, args } }: MessageEvent<Request>) => {
  try {
    const result = await (handlers[type] as (args: unknown) => Promise<unknown>)(args);
    post({ id, result }, [...new Set(buffers(result))]);
  } catch (error) {
    console.error(error);
    const message = error instanceof Error ? error.message : String(error);
    post({ id, error: /GPU/.test(message) ? `The GPU failed: ${message}\nSet the device to CPU (WebAssembly) and run the reconstruction again.` : message });
  }
};
