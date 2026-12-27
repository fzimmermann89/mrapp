/** Reading of the input, shared coil transforms and slice ordering. */
import * as mr2 from "mr2";
import { fields } from "@/algorithms/algorithm";
import type { InputInfo } from "./protocol";

const { KData, KNoise, IData, ImageIdx, KTrajectoryCartesian, KTrajectoryIsmrmrd } = mr2.data;
type KData = mr2.data.KData;
type IData = mr2.data.IData;
type KNoise = mr2.data.KNoise;
type Tensor = mr2.Tensor;

/** The settings of the device, of reading the file and of the steps here. */
export const preprocessingFields = fields([
  {
    key: "device", group: "preprocessing", type: "string", title: "Device", default: "gpu",
    enum: ["gpu", "cpu"], labels: { gpu: "GPU (WebGPU)", cpu: "CPU (WebAssembly)" },
    description: "GPU runs the reconstruction with WebGPU. CPU runs it as WebAssembly on several threads.",
  },
  {
    key: "prewhitening", group: "preprocessing", type: "string", title: "Noise prewhitening", default: "off",
    enum: ["off", "embedded", "upload"], labels: { embedded: "Embedded noise scans", upload: "Noise file" },
    description: "Use noise scans from the input or a separate measurement to reduce correlated noise between coils.",
  },
  {
    key: "compressed_coils", group: "preprocessing", type: "integer", title: "Compressed coils", default: 0, minimum: 0,
    description: "Enter the number of virtual coils to keep after PCA compression. Zero keeps all acquired coils.",
  },
  {
    key: "trajectory_calculator", group: "preprocessing", type: "string", title: "Trajectory", default: "auto",
    enum: ["auto", "ismrmrd", "cartesian"], labels: { auto: "Automatic", ismrmrd: "From file" },
    description: "Automatic uses the Cartesian grid if declared in the header or for Twix files. Otherwise it reads stored coordinates.",
  },
]);

export interface Input {
  kdata: KData;
  format: InputInfo["format"];
  /** Reads the calibration lines that are stored with an accelerated scan, if there are any. */
  calibration?: () => Promise<KData>;
}

/**
 * Read a measurement. `trajectory` is `cartesian`, `ismrmrd` for the stored coordinates, or `auto`: the Cartesian
 * grid if the header declares it or for Twix files, which store no coordinates, and the stored coordinates otherwise.
 * Of several datasets in an ISMRMRD file the last one by name is read, as `KData.fromFile` does.
 */
export async function readInput(file: File, trajectory: string): Promise<Input> {
  const bytes = new Uint8Array(await file.arrayBuffer());
  const twix = mr2.data.isTwixFile(bytes);
  const unknown = () => Promise.reject(new Error("Unsupported or damaged file. Expected ISMRMRD (.h5, .mrd), Siemens Twix (.dat) or MR2 (.mr2)."));
  if (!twix && (await KData.isMr2File(bytes).catch(unknown))) return { kdata: await KData.fromFile(bytes), format: "mr2" };
  const [header, acquisitions] = twix ? mr2.data.readTwix(bytes) : await mr2.data.readIsmrmrd(bytes, { dataset: -1 }).then((file) => [file.header, file.acquisitions] as const);
  const encoding = header.encoding[0];
  if (trajectory === "auto") trajectory = twix || encoding?.trajectory === "cartesian" ? "cartesian" : "ismrmrd";
  const calculator = trajectory === "cartesian" ? new KTrajectoryCartesian() : new KTrajectoryIsmrmrd();
  const read = (acquisitionFilterCriterion?: mr2.data.AcquisitionFilter) => KData.fromIsmrmrd(header, acquisitions, calculator, { acquisitionFilterCriterion });
  return {
    kdata: await read(),
    format: twix ? "twix" : "ismrmrd",
    calibration: encoding?.parallelImaging?.calibrationMode === "embedded" ? () => read(mr2.data.isCoilCalibrationAcquisition) : undefined,
  };
}

/** Noise scans of an ISMRMRD file or an MR2 noise measurement. */
export async function loadNoise(file: File): Promise<KNoise> {
  try {
    return await KNoise.fromFile(file);
  } catch (error) {
    throw new Error(`Prewhitening requires ISMRMRD noise scans or an MR2 noise measurement. Could not load noise: ${(error as Error).message}`);
  }
}

/** Whiten before PCA and apply the same coil basis to any calibration lines. */
export function preprocess(kdata: KData, calibration: KData | null, noise: KNoise | null, compressedCoils: number): [KData, KData | null] {
  const coils = kdata.data.shape.at(-4)!;
  if (!(compressedCoils >= 0 && compressedCoils <= coils)) throw new Error(`Compressed coil count must be between 0 and ${coils}`);
  if (calibration && calibration.data.shape.at(-4) !== coils) throw new Error("Calibration and imaging coil counts must match");
  let transform = (data: KData) => data;
  if (noise) {
    if (noise.data.rank < 4 || noise.data.shape.at(-4) !== coils) throw new Error(`Noise measurement must have ${coils} coils`);
    // pool the acquisitions into one covariance estimate, independent of image batches
    const pooled = new KNoise(noise.data.moveaxis(-4, 0).reshape([1, coils, 1, 1, -1]));
    if (pooled.data.shape.at(-1)! < coils) throw new Error("Noise measurement has insufficient samples");
    transform = (data) => mr2.algorithms.prewhitenKspace(data, pooled);
  }
  kdata = transform(kdata);
  calibration &&= transform(calibration);
  if (compressedCoils) {
    // calibration can have a different spatial shape, so only the coil axis is transformed
    const pca = new mr2.operators.PCACompressionOp(kdata.data.moveaxis(-4, -1).reshape([-1, coils]), compressedCoils);
    const compress = (data: KData) => new KData(data.header, pca.forward(data.data.moveaxis(-4, -1)).moveaxis(-1, -4), data.traj);
    kdata = compress(kdata);
    calibration &&= compress(calibration);
  }
  return [kdata, calibration];
}

/** Restore `(frame, slice)` for complete 2D stacks acquired in the same order. */
export async function separateSliceStacks<T extends KData | IData>(data: T): Promise<T> {
  if (data.shape.length !== 5 || data.shape.at(-3) !== 1) return data;
  const idx = data instanceof IData ? data.header.idx : await ImageIdx.fromAcqidx(data.header.acqInfo.idx);
  const slices = await idx.slice.data();
  const count = new Set(slices).size;
  if (slices.length !== data.shape[0] || !(count > 1 && count < slices.length) || slices.length % count) return data;
  if (slices.some((value, i) => value !== slices[i % count])) return data;
  for (const [name, counter] of idx.items() as [string, Tensor][]) {
    if (name === "slice" || counter.size === 1) continue;
    if (counter.size !== slices.length) return data;
    const values = await counter.data();
    if (values.some((value, i) => value !== values[i - (i % count)])) return data;
  }
  return data.rearrange("(b s) c z y x -> b s c z y x", { s: count }) as T;
}

/** The `q`-th percentile of ascending values, interpolated between the nearest two. */
export function percentile(sorted: ArrayLike<number>, q: number): number {
  const position = (q / 100) * (sorted.length - 1);
  const low = Math.floor(position);
  return sorted[low] + (position - low) * (sorted[Math.min(low + 1, sorted.length - 1)] - sorted[low]);
}

/** Reference intensity in scanner units, shared across slices and contrasts: the 99th percentile of the magnitude. */
export async function imageScale(image: Tensor): Promise<number> {
  const values = await mr2.tidyAsync((own) => own(() => image.abs().flatten().index([null, null, 1 + Math.floor(image.size / 1e6)])).data());
  return Math.max(percentile(values.sort(), 99), 2 ** -23);
}

/**
 * Standard deviation of the noise in the real and in the imaginary part of images `(..., y, x)`: from the median of
 * the diagonal differences of neighbouring pixels, which hold little of the image. Only pixels that are brighter than
 * the mean count: coil maps amplify the noise of the background, or set it to zero.
 */
export async function noiseLevel(image: Tensor): Promise<number> {
  const differences = await mr2.tidyAsync((own) =>
    own(() => {
      const along = (x: Tensor, dim: number) => x.narrow(dim, 1, x.shape.at(dim)! - 1).sub(x.narrow(dim, 0, x.shape.at(dim)! - 1));
      const diagonal = along(along(image, -1), -2).div(2);
      const parts = (diagonal.dtype === "complex64" ? diagonal.viewAsReal() : diagonal.unsqueeze(-1)).abs();
      const magnitude = image.abs();
      const bright = magnitude.narrow(-2, 1, image.shape.at(-2)! - 1).narrow(-1, 1, image.shape.at(-1)! - 1).gt(magnitude.mean());
      return mr2.where(bright.unsqueeze(-1), parts, 0).flatten().index([null, null, 1 + Math.floor(parts.size / 1e6)]);
    }).data(),
  );
  const values = differences.filter((value) => value > 0).sort();
  return Math.max((values[values.length >> 1] ?? 0) / 0.6745, 2 ** -23);
}
