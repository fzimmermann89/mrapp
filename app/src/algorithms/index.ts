/** The registry of the reconstruction methods. */
import type { Algorithm } from "./algorithm";
import { direct } from "./direct";
import { gaussianSplat } from "./gaussianSplat";
import { grappa } from "./grappa";
import { lowRank } from "./lowRank";
import { offered } from "@/networks";
import { modl } from "./modl";
import { pnp } from "./pnp";
import { quantitative } from "./quantitative";
import type { AlgorithmInfo, Field } from "./schema";
import { sense } from "./sense";
import { tgv } from "./tgv";
import { tv } from "./tv";
import { wavelet } from "./wavelet";

/** The methods that reconstruct images, in the order of the menu. Mapping can use each of them. */
const imageAlgorithms = [direct, sense, wavelet, grappa, tv, tgv, lowRank, pnp, modl, gaussianSplat];

export const algorithms: Algorithm[] = [...imageAlgorithms, quantitative(imageAlgorithms)];

/** Without WebGPU the device can only be the CPU. */
const onDevice = (field: Field, gpu: boolean): Field => (field.key === "device" && !gpu ? { ...field, default: "cpu", enum: ["cpu"] } : field);

/** What the page learns about the methods: everything but their code. */
export const describe = (gpu: boolean): AlgorithmInfo[] =>
  algorithms.map(({ id, name, description, defaults, signal_models = [], grid_fields = [], ...method }) => {
    const fields = method.fields.flatMap((field) => offered(onDevice(field, gpu)));
    const default_params = { ...defaults, ...Object.fromEntries(fields.map((field) => [field.key, field.default])), algorithm: id };
    return { id, name, description, fields, default_params, signal_models, grid_fields };
  });
