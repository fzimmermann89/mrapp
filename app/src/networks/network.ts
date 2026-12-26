/**
 * What a built-in network is: one object with its description, its file in `public/models/`, its settings and `build`.
 * And what all networks share: a file is fetched when a reconstruction first uses it and kept in the Cache API, which
 * holds large files for certain and without a server that allows caching, as the HTTP cache does not. Images run
 * through a network plane by plane.
 */
import * as mr2 from "mr2";
import type { Context, ParamsOf } from "@/algorithms/algorithm";
import type { Setting } from "@/algorithms/schema";

type Tensor = mr2.Tensor;
type OnnxModel = mr2.nn.OnnxModel;

/** A network on one plane `(1, 2, y, x)` with real and imaginary part as channels, which gives a plane of that shape. */
export type PlaneNetwork = (plane: Tensor) => Promise<Tensor>;

/** What a denoiser is given: images of single coils or combined ones, complex or magnitudes. */
export interface ImageKind {
  coilwise: boolean;
  magnitude: boolean;
  /** Standard deviation of the noise in the real and in the imaginary part, in the units of the planes. */
  noise: number;
}

/** What `build` makes of the loaded file and the settings, and what else each role describes. */
interface Roles<Params> {
  /** Planes are in units of the 99th percentile of the image magnitude. */
  denoiser: { build: (model: OnnxModel, params: Params, image: ImageKind) => PlaneNetwork };
  /**
   * The network of all iterations of a MoDL as trained by the example of MRtwo: `weights` are the regularization
   * weights of the iterations, which start from the image of `initialIterations` CG iterations. Planes are in units
   * in which fully sampled k-space data has the standard deviation one, or larger ones for noisy data: `maximumNoise`
   * is the standard deviation of the noise in the real and in the imaginary part up to which the network denoises well.
   */
  modl: { weights: readonly number[]; initialIterations: number; maximumNoise: number; build: (model: OnnxModel, params: Params) => PlaneNetwork };
}

type Described<Params, Fields> = {
  [Role in keyof Roles<Params>]: {
    id: string;
    name: string;
    description: string;
    role: Role;
    /** Name of the file in `public/models/` and its size, which the menu shows. */
    file: string;
    megabytes: number;
    /** Settings of the network, shown while it is chosen. */
    fields: Fields;
  } & Roles<Params>[Role];
}[keyof Roles<Params>];

export type Network = Described<Record<string, unknown>, readonly Setting[]>;

/** Declare a built-in network. `build` receives the settings with the types that `fields` gives them. */
export const network = <const Fields extends readonly Setting[]>(definition: Described<ParamsOf<Fields>, Fields>) => definition as unknown as Network;

/** A network without settings or other inputs than the plane. */
export const plain =
  (model: OnnxModel): PlaneNetwork =>
  async (plane) =>
    (await model.forward(plane))[0];

/**
 * A function of complex images `(..., y, x)` from a network: each plane runs on its own, which takes less time on the
 * CPU than several at once and a fraction of their memory, in units of the reference intensity `scale`.
 */
export function onImages(network: PlaneNetwork, scale: number): (image: Tensor) => Promise<Tensor> {
  const planewise = new mr2.nn.ComplexAsChannel({
    async forward(planes) {
      const device = mr2.backend.backend() === "gpu" ? mr2.getDevice() : null;
      const results: Tensor[] = [];
      for (let index = 0; index < planes.shape[0]; index++) {
        const plane = planes.narrow(0, index, 1);
        device?.pushErrorScope("out-of-memory");
        let outOfMemory: GPUError | null | undefined;
        try {
          results.push(await network(plane));
        } finally {
          plane.dispose();
          outOfMemory = await device?.popErrorScope();
        }
        // without memory for its buffers a network gives zeros
        if (outOfMemory) throw new Error("The GPU has too little free memory for the network at this image size: run it on the CPU");
        // the GPU frees the buffers of this plane before the next one needs as many
        await mr2.backend.sync();
      }
      return [mr2.step(results, () => mr2.cat(results))];
    },
  });
  return async (image) => {
    const planes = mr2.tidy(() => image.reshape([-1, 1, ...image.shape.slice(-2)]).div(scale));
    const result = await planewise.forward(planes);
    return mr2.step([planes, result], () => result.mul(scale).reshape(image.shape));
  };
}

const copies = () => caches.open("mrapp-models").catch(() => null);
/** A response with the file: hosts that answer every path with the page send HTML. */
const found = (response: Response) => response.ok && !response.headers.get("content-type")?.startsWith("text/html");
/** What tells a new deployment of a file from the cached one. Lengths are those of the transfer, which may be compressed, and tell nothing. */
const stamp = (response: Response) => ["etag", "last-modified"].map((name) => response.headers.get(name)).join();

/** The stamp of the file at `url` on the server, null if there is no connection but a copy in the cache, and undefined if the file is not deployed. */
export async function probe(url: string): Promise<string | null | undefined> {
  const head = await fetch(url, { method: "HEAD" }).catch(() => null);
  if (head) return found(head) ? stamp(head) : undefined;
  return (await (await copies())?.match(url)) ? null : undefined;
}

/** The file of `network` at `url` from the cache, or from the server if it is not there or has another `stamp`, which reports the megabytes received. */
export async function download({ name, megabytes }: Network, url: string, current: string | null, progress: Context["progress"]): Promise<ArrayBuffer> {
  const cache = await copies();
  let response = await cache?.match(url);
  if (!response || (current !== null && response.headers.get("stamp") !== current)) {
    response = await fetch(url);
    if (!found(response)) throw new Error(`${name} could not be fetched from ${url} (${response.status})`);
    const parts: Uint8Array<ArrayBuffer>[] = [];
    let received = 0;
    const reader = response.body!.getReader();
    for (let part = await reader.read(); !part.done; part = await reader.read()) {
      parts.push(part.value);
      if (Math.floor(received / 1e6) !== Math.floor((received += part.value.length) / 1e6)) progress(`Downloading ${name} (MB)`, Math.floor(received / 1e6), Math.ceil(megabytes));
    }
    const copy = new Response(new Blob(parts), { headers: { stamp: stamp(response) } });
    // written while the network is loaded. A browser without room for the copy fetches the file again next time
    void cache?.put(url, copy.clone()).catch(() => undefined);
    response = copy;
  }
  progress(`Loading ${name}`);
  return response.arrayBuffer();
}
