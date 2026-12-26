/** The registry of the built-in networks, and the loaded networks that the settings of a reconstruction choose. */
import * as mr2 from "mr2";
import type { Context } from "@/algorithms/algorithm";
import { OWN_FILE, type Field, type Setting } from "@/algorithms/schema";
import { imageScale, noiseLevel } from "@/worker/preprocessing";
import { modlFastmri } from "./modlFastmri";
import { download, onImages, plain, probe, type ImageKind, type Network } from "./network";
import { scoreQmri } from "./scoreQmri";

type OnnxModel = mr2.nn.OnnxModel;
type Role = Network["role"];

/** The built-in networks, in the order of the menus. */
const networks: Network[] = [scoreQmri, modlFastmri];

/** The values of a setting for a network of `role` that choose a network. */
export const chosen = (role: Role) => [...networks.filter((network) => network.role === role).map(({ id }) => id), OWN_FILE];

let runtime = "";
/** Where the built-in networks that are deployed with the app are, by their id. */
const deployed = new Map<string, { url: string; stamp: string | null }>();
/** The built-in networks that this worker has loaded, by their id. */
const builtins = new Map<string, Promise<OnnxModel>>();
/** The network of the user of each network setting, by its key. */
const own = new Map<string, { file: File; model: OnnxModel }>();

/**
 * Look for the built-in networks in the folder `models` on the server or, without connection, in the cache: the app
 * only offers those that are there. `ort` is the folder with the WebAssembly files of onnxruntime.
 */
export async function locate(ort: string, models: string): Promise<void> {
  runtime = ort;
  await Promise.all(
    networks.map(async ({ id, file }) => {
      const stamp = await probe(models + file);
      if (stamp !== undefined) deployed.set(id, { url: models + file, stamp });
    }),
  );
}

/** The conditions of a setting of a network with the keys that its settings have for the network setting `key`. */
const prefixed = (key: string, conditions: Setting["visible_when"] = {}) => Object.fromEntries(Object.entries(conditions).map(([name, values]) => [`${key}_${name}`, values]));

/**
 * A field as the page shows it. A network setting becomes a choice between none if it is optional, the deployed
 * networks of its role, which its hint describes, and a file of the user, followed by the settings of those networks,
 * which have its key as prefix.
 */
export function offered(field: Field): Field[] {
  if (field.type !== "network") return [field];
  const available = networks.filter(({ id, role }) => role === field.role && deployed.has(id));
  const choices = [...(field.optional ? ["none"] : []), ...available.map(({ id }) => id), OWN_FILE];
  const labels = { none: "Off", [OWN_FILE]: "Your ONNX file…", ...Object.fromEntries(available.map(({ id, name, megabytes }) => [id, `${name} (${megabytes} MB)`])) };
  const settings = available.flatMap(({ id, fields }) => fields.map((setting) => ({ ...setting, key: `${field.key}_${setting.key}`, group: field.group, visible_when: { [field.key]: [id], ...prefixed(field.key, setting.visible_when) } })));
  const description = [field.description, ...available.map(({ name, description }) => `${name}: ${description}`)].join(" ");
  return [{ ...field, description, default: choices[0], enum: choices, labels }, ...settings];
}

/** A built-in network, loaded by the first reconstruction of the worker that uses it. A load that failed is tried again. */
function builtin(network: Network, progress: Context["progress"]): Promise<OnnxModel> {
  const { url, stamp } = deployed.get(network.id)!;
  const load = async () => mr2.nn.OnnxModel.load(await download(network, url, stamp, progress));
  if (!builtins.has(network.id)) {
    builtins.set(
      network.id,
      load().catch((error: unknown) => {
        builtins.delete(network.id);
        throw error;
      }),
    );
  }
  return builtins.get(network.id)!;
}

/** The network in the file of the user for the setting `key`. Each setting keeps one, until it is given another file. */
async function user(key: string, file: File | undefined): Promise<OnnxModel> {
  if (!file) throw new Error("Select an ONNX file");
  const held = own.get(key);
  // the page sends a copy of the file with every run
  if (held && held.file.name === file.name && held.file.size === file.size && held.file.lastModified === file.lastModified) return held.model;
  own.delete(key);
  await held?.model.dispose();
  const model = await mr2.nn.OnnxModel.load(file);
  own.set(key, { file, model });
  return model;
}

/**
 * The loaded network that the settings `params` choose with `key`. `network` describes it and `settings` are its
 * settings if it is a built-in one of `role`; else it is the file of the user.
 */
export async function load<R extends Role>(
  role: R,
  key: string,
  params: Record<string, unknown>,
  { files, progress }: Context,
): Promise<{ network?: Extract<Network, { role: R }>; model: OnnxModel; settings: Record<string, unknown> }> {
  // onnxruntime fetches its WebAssembly files from here when the first network is loaded
  (await mr2.nn.onnxruntime()).env.wasm.wasmPaths = runtime;
  const network = networks.find((network): network is Extract<Network, { role: R }> => network.role === role && network.id === params[key]);
  if (!network) return { model: await user(key, files[key]), settings: {} };
  const settings = Object.fromEntries(network.fields.map((setting) => [setting.key, params[`${key}_${setting.key}`]]));
  return { network, model: await builtin(network, progress), settings };
}

/** The denoiser that the settings choose with `key` for complex images `(..., y, x)` of the kind `kind` with the intensity and the noise of `image`. */
export async function denoiser(key: string, params: Record<string, unknown>, context: Context, kind: Omit<ImageKind, "noise">, image: mr2.Tensor) {
  const { network, model, settings } = await load("denoiser", key, params, context);
  const scale = await imageScale(image);
  return onImages(network ? network.build(model, settings, { ...kind, noise: (await noiseLevel(image)) / scale }) : plain(model), scale);
}
