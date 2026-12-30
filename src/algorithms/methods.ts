import catalog from "./catalog.json";
import type { AlgorithmInfo } from "./schema";
import type { Backend } from "@/worker/protocol";

const files = import.meta.glob("../../methods/*.py", { query: "?raw", import: "default", eager: true }) as Record<string, string>;
export const originals = Object.fromEntries(
  Object.entries(files).map(([path, source]) => [path.split("/").pop()!.slice(0, -3), source]),
);
const key = (id: string) => "mrapp:method:" + id;

// Keep a validated description with each edit. Opening MRapp never executes stored user code.
function saved(id: string): { source: string; method: AlgorithmInfo } | undefined {
  try {
    const value = JSON.parse(localStorage.getItem(key(id)) ?? "null");
    if (value?.method?.id === id && typeof value.source === "string") return value;
  } catch {
    return undefined;
  }
}
// Only carry shared choices that the new Python method supports.
export function paramsFor(method: AlgorithmInfo, previous: Record<string, unknown>) {
  const params = { ...method.default_params };
  for (const field of method.fields) {
    const value = previous[field.key];
    if (field.group === "preprocessing" && typeof value === "string" && field.enum?.includes(value)) {
      params[field.key] = value;
    }
  }
  return params;
}

export function catalogFor(device: Backend): AlgorithmInfo[] {
  return (catalog as AlgorithmInfo[]).map((original) => {
    const method = saved(original.id)?.method ?? original;
    return { ...method, default_params: paramsFor(method, { device }) };
  });
}
export function sourceFor(id: string) {
  return saved(id)?.source ?? originals[id];
}
export function saveSource(method: AlgorithmInfo, source: string) {
  if (source === originals[method.id]) localStorage.removeItem(key(method.id));
  else localStorage.setItem(key(method.id), JSON.stringify({ source, method }));
}
