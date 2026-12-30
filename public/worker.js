import { loadTorch } from "./torch/torch.js";

let py;
async function text(path) {
  const res = await fetch(path);
  if (!res.ok) throw Error("Cannot load " + path);
  return res.text();
}

async function request(action, args) {
  py.globals.set("_action", action);
  py.globals.set("_payload", JSON.stringify(args));
  const result = await py.runPythonAsync("request(_action, _payload)");
  try {
    return result.toJs({ dict_converter: Object.fromEntries, create_pyproxies: false });
  } finally {
    result.destroy();
  }
}

async function handle(type, args) {
  if (type === "init") {
    const backend = args.backend;
    const runtime = await loadTorch({ mode: backend === "gpu" ? "native" : "cpu", lab: true });
    py = runtime.py;
    const weights = await fetch("./modl-fastmri.f32");
    if (!weights.ok) throw Error("Missing MoDL weights");
    py.FS.writeFile("modl-fastmri.f32", new Uint8Array(await weights.arrayBuffer()));
    py.FS.writeFile("reconstruction.py", await text("reconstruction.py"));
    await py.runPythonAsync(await text("session.py"));
    return { backend };
  }
  if (type === "load") {
    const suffix = args.file.name.toLowerCase().match(/\.(mr2|mrd|ismrmrd|dat|h5)$/)?.[0] ?? ".h5";
    const path = "scan" + suffix;
    py.FS.writeFile(path, new Uint8Array(await args.file.arrayBuffer()));
    try {
      return await request(type, { path, trajectory: args.trajectory });
    } finally {
      py.FS.unlink(path);
    }
  }
  if (type === "run") postMessage({ progress: { stage: "Running MR2" } });
  return request(type, args);
}

// Only one request may enter a suspended Pyodide interpreter at a time.
let pending = Promise.resolve();
onmessage = ({ data: { id, type, args } }) => {
  pending = pending.then(async () => {
    try {
      postMessage({ id, result: await handle(type, args) });
    } catch (error) {
      postMessage({ id, error: String(error) });
    }
  });
};
