/**
 * How the reconstruction methods and their settings are described. The worker sends these descriptions to the page,
 * which generates the forms from them. The methods themselves are in the other files of this folder.
 */

/** A setting. One of type `network` chooses a network of `role`: the page gets it with the networks there are as `enum`, see `networks/index.ts`. */
export interface Setting {
  key: string;
  type: "integer" | "number" | "string" | "boolean" | "network";
  title: string;
  default?: string | number | boolean;
  description?: string;
  minimum?: number;
  maximum?: number;
  enum?: readonly string[];
  /** Labels of choices that are not just the capitalized value. */
  labels?: Readonly<Record<string, string>>;
  /** The field is shown only while each named setting has one of the listed values. */
  visible_when?: Readonly<Record<string, readonly string[]>>;
  role?: "denoiser" | "modl";
  /** Whether the network can be left out. */
  optional?: boolean;
}

/** The value of a network setting that chooses an ONNX file of the user. */
export const OWN_FILE = "file";

export interface Field extends Setting {
  group: "preprocessing" | "solver" | "postprocessing";
}

export interface Grid {
  minimum: number;
  maximum: number;
  samples: number;
  spacing: "linear" | "logarithmic";
}

export interface SignalParameter {
  key: string;
  title: string;
  description?: string;
  /** Default grid, for parameters that can be fitted. */
  grid?: Grid;
  /** Default value, for parameters that can be fixed. */
  fixed?: number;
  fit: boolean;
}

export interface SignalInfo {
  model: string;
  label: string;
  /** Header field that holds the acquisition times, if any. */
  timing: "te" | "ti" | null;
  parameters: SignalParameter[];
}

export type SignalModel = { model: string } & Record<string, Grid | number | string>;
export type Params = { algorithm: string; signal_model?: SignalModel } & Record<string, unknown>;

export interface AlgorithmInfo {
  id: string;
  name: string;
  description: string;
  default_params: Params;
  fields: readonly Field[];
  signal_models: SignalInfo[];
  grid_fields: readonly Field[];
}
