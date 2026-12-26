/** What a reconstruction method is: one object with its description, its settings and `run`. */
import type * as mr2 from "mr2";
import type { AlgorithmInfo, Field, Params, Setting } from "./schema";

type KData = mr2.data.KData;
type IData = mr2.data.IData;

/** Optional calibration lines, the files of the networks and progress reporting of a run. */
export interface Context {
  calibration: KData | null;
  /** Number of coils of the measurement after coil compression. */
  coils: number;
  /** The ONNX files of the user, by the key of the setting that chooses the network. */
  files: Record<string, File>;
  progress: (stage: string, iteration?: number, iterations?: number) => void;
  /** Index of the frame whose sensitivity maps all frames of a series share. */
  csmReference?: mr2.Index[];
}

type Value<F extends Setting> = F extends { type: "integer" | "number" } ? number : F extends { type: "boolean" } ? boolean : F extends { enum: readonly (infer Choice)[] } ? Choice : string;
/** The settings that a list of fields describes. */
export type ParamsOf<Fields extends readonly Setting[]> = { [F in Fields[number] as F["key"]]: Value<F> };

/** A list of fields that keeps their keys and types, so that the settings of a method are typed. */
export const fields = <const Fields extends readonly Field[]>(list: Fields): Fields => list;

export interface Algorithm extends Pick<AlgorithmInfo, "id" | "name" | "description" | "fields">, Partial<Pick<AlgorithmInfo, "signal_models" | "grid_fields">> {
  /** Initial settings that are not the default of a field. */
  defaults?: Record<string, unknown>;
  /**
   * For methods that return parameter maps instead of images: the axis of the result along which the maps are
   * stacked and their names. Such a method applies the postprocessing itself, before its fit.
   */
  maps?: (params: Params) => { axis: number; labels: string[] };
  run: (kdata: KData, params: Params, context: Context) => Promise<IData>;
}

/** Declare a method. `run` receives the settings with the types that `fields` gives them. */
export function algorithm<const Fields extends readonly Field[]>(
  definition: Omit<Algorithm, "fields" | "run"> & { fields: Fields; run: (kdata: KData, params: Params & ParamsOf<Fields>, context: Context) => Promise<IData> },
): Algorithm {
  return definition as unknown as Algorithm;
}
