/** Messages between the page and the worker that owns the library and all tensors. */
import type { AlgorithmInfo, Params } from "@/algorithms/schema";

export type Backend = "gpu" | "cpu";
export type Orientation = "zy" | "zx" | "yx";
export type Point = [number, number];

export interface Display {
  component: "magnitude" | "phase" | "real" | "imaginary";
  /** Without a coil the magnitude is the root sum of squares over the coils. */
  coil?: number;
}

export interface InputFiles {
  file: File;
  noise?: File;
  pulseq?: File;
}

export interface InputInfo {
  format: "mr2" | "ismrmrd" | "twix";
  /** Shape of the k-space data, `(*other, coils, k2, k1, k0)`. */
  shape: number[];
}

export interface ResultInfo {
  /** Shape of the image, `(*other, coils, z, y, x)`. */
  shape: number[];
  /** Duration of the reconstruction in seconds. */
  seconds: number;
}

export interface WindowStats {
  p01: number;
  p99: number;
  robust: Point;
  extent: Point;
  histogram: number[];
  /** Voxel size in mm along z, y, x. */
  spacing: [number, number, number];
  batch_labels: string[];
  map_labels: string[];
  map_axis: number | null;
}

export interface Slice {
  data: Float32Array;
  shape: Point;
}

/** One plane of the input as bytes: log magnitude (-80..0 dB of the peak), phase (-pi..pi) and, with `mask`, which pixels were acquired. */
export interface KspacePlane {
  shape: number[];
  indices: number[];
  display: Point;
  stride: Point;
  origin: Point;
  cartesian: boolean;
  mask: boolean;
  pixels: Uint8Array;
}

/** Sample positions of one plane in readout order, and with a coil the values there, encoded as in `KspacePlane`. */
export interface Trajectory {
  /** Readouts and samples per readout of `points`. */
  display: Point;
  /** Whether kz varies, so that the points are a projection. */
  projection: boolean;
  readouts: number;
  subsampled: boolean;
  /** Interleaved kx, ky. */
  points: Float32Array;
  shape?: number[];
  indices?: number[];
  values?: Uint8Array;
}

export interface Progress {
  stage: string;
  completed?: number;
  total?: number;
  iteration?: number;
  iterations?: number;
}

/** Arguments and result of each request. */
export interface Requests {
  init: [{ backend: Backend }, { backend: Backend }];
  describe: [{ key: string; source: string }, AlgorithmInfo];
  load: [InputFiles & { trajectory: string }, InputInfo];
  export_image: [{ format: "h5" | "npy" | "nii" }, Uint8Array];
  script: [{ filenames: { path: string; noise?: string; pulseq?: string } }, Uint8Array];
  run: [{ params: Params; source: string }, ResultInfo];
  slice: [{ orientation: Orientation; index: number; batch: number[]; display: Display }, Slice];
  stats: [{ batch: number[]; display: Display }, WindowStats];
  kspace: [{ indices: number[] }, KspacePlane];
  trajectory: [{ batch: number[]; partition: number; coil?: number }, Trajectory];
  dicom: [{ name: string }, Uint8Array[]];
}

export type Request = { [K in keyof Requests]: { id: number; type: K; args: Requests[K][0] } }[keyof Requests];
export type Reply = { id: number; result: unknown } | { id: number; error: string } | { progress: Progress };
