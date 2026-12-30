import { loadPyodide } from "./runtime/pyodide.mjs";
import { connect } from "./gpu.js";

async function bytes(file) {
  const response = await fetch(new URL(file, import.meta.url));
  if (!response.ok) throw Error("Cannot load " + file);
  return new Uint8Array(await response.arrayBuffer());
}

// Pyodide downloads the wheels during boot. Fetch the MR2 archives alongside them.
export async function loadTorch(native, report) {
  const runtime = new URL("./runtime/", import.meta.url);
  const response = await fetch(new URL("startup.json", runtime));
  if (!response.ok) throw Error("Cannot load the Python package list");
  const { wheel, packages, sizes } = await response.json();
  const total = Object.values(sizes).reduce((sum, size) => sum + size, 0);
  let loaded = 0;
  // Resource timings also cover the wheel requests made internally by Pyodide.
  const observer = new PerformanceObserver((list) => {
    for (const entry of list.getEntries()) {
      if (!entry.name.startsWith(runtime.href)) continue;
      const name = decodeURIComponent(new URL(entry.name).pathname.split("/").pop());
      if (!Object.hasOwn(sizes, name)) continue;
      loaded += sizes[name];
      delete sizes[name];
    }
    const label =
      loaded === total
        ? "Installing Python packages"
        : "Loading Python · " + (loaded / 1e6).toFixed(1) + " / " + (total / 1e6).toFixed(1) + " MB";
    report(label, loaded / total);
  });
  observer.observe({ type: "resource" });
  const [py, core, modules, extension, kernels] = await Promise.all([
    loadPyodide({ indexURL: runtime.href, packages: [...packages, new URL(wheel, runtime).href] }),
    bytes("core.zip"),
    bytes("modules.zip"),
    native ? bytes("native.so") : null,
    connect(native),
  ]).finally(() => observer.disconnect());
  report("Unpacking MR2", 1);
  py.unpackArchive(core, "zip");
  py.unpackArchive(modules, "zip");
  report("Importing PyTorch", 2);
  py.runPython(`
import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
import torch
`);
  report(native ? "Connecting WebGPU" : "Starting Wasm CPU", 3);
  if (native) {
    py.FS.writeFile("/native.so", extension);
    py.registerJsModule("native_kernels", kernels.native());
    py.runPython("import native_backend; native_backend.install()");
  }
  py.globals.set("_nufft", kernels.nufft);
  py.runPython("import pytorch_finufft.functional as _finufft; _finufft._kernel = _nufft");
  return py;
}
