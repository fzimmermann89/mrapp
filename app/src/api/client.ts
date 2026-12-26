/** The page's side of the worker: starts it, sends requests and resolves them with the replies. */
import type { Backend, Display, Orientation, Progress, Reply, Requests } from "@/worker/protocol";

export type { Display };
export type WindowStats = Requests["stats"][1];

let worker: Worker | undefined;
let nextId = 0;
const pending = new Map<number, { resolve: (value: never) => void; reject: (error: Error) => void }>();
let onProgress: (progress: Progress) => void = () => {};

/** Receive the progress reports of the running reconstruction. */
export function listen(listener: typeof onProgress) {
  onProgress = listener;
}

export function call<K extends keyof Requests>(type: K, args: Requests[K][0]): Promise<Requests[K][1]> {
  return new Promise((resolve, reject) => {
    pending.set(nextId, { resolve, reject });
    worker!.postMessage({ id: nextId++, type, args });
  });
}

/**
 * Start a worker on `backend`, or on the best one there is. A worker that is already running is stopped, with all that it holds: this is how a
 * reconstruction is canceled and how the backend is changed. Its open requests fail.
 */
export function start(backend?: Backend) {
  worker?.terminate();
  for (const { reject } of pending.values()) reject(new Error("Canceled"));
  pending.clear();
  worker = new Worker(new URL("../worker/worker.ts", import.meta.url), { type: "module" });
  worker.onmessage = ({ data }: MessageEvent<Reply>) => {
    if ("progress" in data) return onProgress(data.progress);
    const request = pending.get(data.id);
    pending.delete(data.id);
    if ("error" in data) request?.reject(new Error(data.error));
    else request?.resolve(data.result as never);
  };
  worker.onerror = (event) => {
    for (const { reject } of pending.values()) reject(new Error(event.message || "The worker failed"));
    pending.clear();
  };
  return call("init", { backend, ortPath: new URL("ort/", document.baseURI).href, modelsPath: new URL("models/", document.baseURI).href });
}

// The viewers name what they show by an id, which is part of the keys of their queries: the worker holds one
// measurement and one result, and a new id marks that they changed.

export async function fetchSlice(_id: string, orientation: Orientation, index: number, batch: number[], display: Display) {
  const { data, shape } = await call("slice", { orientation, index, batch, display });
  return { data, metadata: { shape } };
}

export const fetchWindowStats = (_id: string, batch: number[], display: Display) => call("stats", { batch, display });
export const fetchKspace = (_id: string, indices: number[]) => call("kspace", { indices });
export const fetchTrajectory = (_id: string, batch: number[], partition: number, coil?: number) => call("trajectory", { batch, partition, coil });
