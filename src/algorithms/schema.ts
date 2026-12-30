/** Python dataclass fields become form controls in the worker's describe response. */
export interface Field {
  key: string;
  type: "integer" | "number" | "string" | "boolean";
  title: string;
  description?: string;
  minimum?: number;
  maximum?: number;
  enum?: string[];
  labels?: Record<string, string>;
  group: "preprocessing" | "solver";
}
export type Params = { algorithm: string } & Record<string, unknown>;
export interface AlgorithmInfo {
  id: string;
  name: string;
  description: string;
  default_params: Params;
  fields: Field[];
}
