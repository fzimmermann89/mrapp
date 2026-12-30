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
  const result = await py.runPythonAsync("await request(_action, _payload)");
  try {
    return result.toJs({ dict_converter: Object.fromEntries, create_pyproxies: false });
  } finally {
    result.destroy();
  }
}

async function handle(type, args) {
  if (type === "init") {
    const backend = args.backend;
    const report = (stage, completed) => postMessage({ progress: { stage, completed, total: 5 } });
    report("Loading Python and packages", 0);
    const [runtime, reconstruction, session] = await Promise.all([
      loadTorch(backend === "gpu", report),
      text("reconstruction.py"),
      text("session.py"),
    ]);
    py = runtime;
    report("Importing MR2", 4);
    py.FS.writeFile("reconstruction.py", reconstruction);
    await py.runPythonAsync(session);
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
  if (type === "run" || type === "describe") {
    await py.loadPackagesFromImports(args.source);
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
