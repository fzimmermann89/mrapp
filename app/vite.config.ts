import { createReadStream, readFileSync } from "node:fs";
import path from "node:path";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig, type Plugin } from "vite";

const library = path.resolve(__dirname, "..");
const stub = path.resolve(__dirname, "src/worker/stub.ts");
// SharedArrayBuffer, which the threads of the CPU backend need, only exists on cross-origin isolated pages.
const headers = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};
const ortFiles = ["ort-wasm-simd-threaded.jsep.mjs", "ort-wasm-simd-threaded.jsep.wasm"];
const ortDist = path.join(library, "node_modules/onnxruntime-web/dist");

/** Serve the WebAssembly files of onnxruntime under /ort/, where the worker points `env.wasm.wasmPaths`. */
function onnxruntimeFiles(): Plugin {
  return {
    name: "onnxruntime-files",
    configureServer(server) {
      server.middlewares.use("/ort", (request, response, next) => {
        const name = (request.url ?? "").slice(1).split("?")[0];
        if (!ortFiles.includes(name)) return next();
        // the threads of onnxruntime are workers of this file, which an isolated page only starts with the headers
        for (const [header, value] of Object.entries(headers)) response.setHeader(header, value);
        response.setHeader("Content-Type", name.endsWith(".wasm") ? "application/wasm" : "text/javascript");
        createReadStream(path.join(ortDist, name)).pipe(response);
      });
    },
    generateBundle(_options, bundle) {
      // onnxruntime also names its WebAssembly file relative to its own module, which makes it an asset a second time
      for (const name of Object.keys(bundle)) if (/ort-wasm.*\.wasm$/.test(name)) delete bundle[name];
      for (const name of ortFiles) {
        this.emitFile({ type: "asset", fileName: `ort/${name}`, source: readFileSync(path.join(ortDist, name)) });
      }
    },
  };
}

export default defineConfig({
  // Relative asset paths by default, so that the build runs under any path, such as that of GitHub Pages, and from
  // the files of Electron. BASE sets an absolute one.
  base: process.env.BASE ?? "./",
  plugins: [react(), tailwindcss(), onnxruntimeFiles()],
  resolve: {
    alias: [
      { find: "@", replacement: path.resolve(__dirname, "src") },
      { find: "mr2", replacement: path.join(library, "src/index.ts") },
      // what the library only imports under Node
      { find: /^(webgpu|h5wasm\/node|onnxruntime-node|node:.*)$/, replacement: stub },
    ],
  },
  worker: { format: "es" },
  // the worker's dependencies are found at the start instead of on first use, which would reload the page
  optimizeDeps: { entries: ["index.html", "src/worker/worker.ts"] },
  build: { target: "esnext" },
  server: { headers, fs: { allow: [library] } },
  preview: { headers },
});
