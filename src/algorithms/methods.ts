import catalog from "./catalog.json";
import type { AlgorithmInfo } from "./schema";
import type { Backend } from "@/worker/protocol";

const files = import.meta.glob("../../methods/*.py", { query: "?raw", import: "default", eager: true }) as Record<
  string,
  string
>;
export const originals = Object.fromEntries(
  Object.entries(files).map(([path, source]) => [path.split("/").pop()!.slice(0, -3), source]),
);
const prefix = "mrapp:method:";
const key = (id: string) => prefix + id;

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
    if (field.group === "solver" && method.id !== previous.algorithm) continue;
    if (typeof value !== typeof params[field.key]) continue;
    if (field.enum && !field.enum.includes(String(value))) continue;
    if (typeof value === "number") {
      if (!Number.isFinite(value) || (field.type === "integer" && !Number.isInteger(value))) continue;
      if (value < (field.minimum ?? -Infinity) || value > (field.maximum ?? Infinity)) continue;
    }
    if (value !== undefined) {
      params[field.key] = value;
    }
  }
  return params;
}

export function catalogFor(device: Backend): AlgorithmInfo[] {
  const methods = (catalog as AlgorithmInfo[]).map((original) => {
    const method = saved(original.id)?.method ?? original;
    return { ...method, default_params: paramsFor(method, { device }) };
  });
  for (const storageKey of Object.keys(localStorage).sort()) {
    if (!storageKey.startsWith(prefix + "local_")) continue;
    const method = saved(storageKey.slice(prefix.length))?.method;
    if (method) methods.push({ ...method, default_params: paramsFor(method, { device }) });
  }
  return methods;
}

export function removeMethod(id: string) {
  localStorage.removeItem(key(id));
}

export function newMethod(source: string, names: string[]) {
  let index = 1;
  while (names.includes("My method " + index)) index++;
  const title = 'name = "My method ' + index + '"';
  const assignment = /^name[ \t]*=[ \t]*(?:"[^"\\\n]*"|'[^'\\\n]*')[ \t]*$/gm;
  return {
    id: "local_" + crypto.randomUUID().replaceAll("-", ""),
    source: source.match(assignment)?.length === 1 ? source.replace(assignment, title) : source + "\n" + title + "\n",
  };
}

export function sourceFor(id: string) {
  return saved(id)?.source ?? originals[id];
}
export function saveSource(method: AlgorithmInfo, source: string) {
  if (source === originals[method.id]) localStorage.removeItem(key(method.id));
  else {
    try {
      localStorage.setItem(key(method.id), JSON.stringify({ source, method }));
    } catch {
      throw Error("Cannot save this method. Check browser storage permissions and free space.");
    }
  }
}
