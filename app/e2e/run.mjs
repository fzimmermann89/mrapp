/**
 * End-to-end test of the production build in headless Chromium: loads the fixtures of the library through the form,
 * runs reconstructions on the CPU and, with a WebGPU adapter, on the GPU, compares both, cancels a long run, applies a
 * network, exports DICOM and saves screenshots to e2e/screenshots.
 *
 * Usage: npm run build && node e2e/run.mjs [path to chrome]
 * It then repeats a reconstruction on dist served as GitHub Pages does, under a path and without the headers of
 * cross-origin isolation, and once more without the service worker that replaces them.
 *
 * With the network of the built-in denoiser in dist/models and the reference that models/check_denoiser.py writes, it
 * denoises the measurements of that reference on each device: those among the fixtures and those listed in
 * MEASUREMENTS=<file>,<file>. DENOISER=<file> serves another export of the network. PROFILES=<folder> keeps the profile
 * of the browser, with the cached network, there instead of in e2e/, for times that do not depend on a slow disk.
 *
 * It runs the built-in MoDL on the Cartesian fixture and, if they are there, on the measurements of the reference of
 * PyTorch in MODL=<folder>, by default ~/.cache/mrapp-modl: fastmri.json with the image and the fully sampled image of
 * each measurement.
 *
 * URL=http://127.0.0.1:5173/ tests the development server instead. SITE=full|pages|unisolated runs one site, ONLY=radial,cartesian only those fixtures and ONLY=extras only what follows them, ONLY=denoiser only the built-in denoiser, ONLY=modl only the built-in MoDL. GPU=swiftshader uses the software WebGPU adapter, GPU=none runs without WebGPU. ZENODO=1 also downloads the demo measurement from zenodo.org. REAL=<file> also reconstructs that measurement.
 */
import { execSync, spawn } from "node:child_process";
import { createReadStream, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { homedir } from "node:os";
import { dirname, extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { unzipSync } from "fflate";

const app = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const dist = join(app, "dist");
const fixtures = join(app, "../tests/fixtures");
const screenshots = join(app, "e2e/screenshots");
const cache = join(homedir(), ".cache/ms-playwright");
const chrome = process.argv[2] ?? join(cache, readdirSync(cache).find((d) => /^chromium-\d+$/.test(d)), "chrome-linux64/chrome");
mkdirSync(screenshots, { recursive: true });
const model = process.env.DENOISER ?? join(dist, "models/score-qmri.onnx");
const reference = join(app, "e2e/denoiser.json");
/** What the denoiser gives in Python, by the name of the measurement, if the network is there to compare. */
const references = existsSync(model) && existsSync(reference) ? JSON.parse(readFileSync(reference)) : null;
const modl = process.env.MODL ?? join(homedir(), ".cache/mrapp-modl");

const types = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml", ".wasm": "application/wasm" };
const requested = [];
/**
 * Serve dist under `prefix`: with the headers of cross-origin isolation as a host should, or as GitHub Pages does
 * without them, where the service worker of the app adds them, or also without that service worker. `fail` makes
 * the server unreachable.
 */
function serve({ prefix = "/", headers = true, worker = true, denoiser = existsSync(model) } = {}) {
  let down = false;
  const server = createServer((request, response) => {
    if (down) return void request.destroy();
    const path = decodeURIComponent(new URL(request.url, "http://localhost").pathname);
    if (request.method === "GET") requested.push(path);
    const name = path.startsWith(prefix) ? path.slice(prefix.length) || "index.html" : null;
    const network = name === "models/score-qmri.onnx";
    const file = name === null || (name === "isolation.js" && !worker) || (network && !denoiser) ? null : network ? model : join(dist, name);
    if (!file || !(network || file.startsWith(dist)) || !existsSync(file) || !statSync(file).isFile()) return void response.writeHead(404).end();
    response.writeHead(200, {
      "Content-Type": types[extname(file)] ?? "application/octet-stream",
      "Content-Length": statSync(file).size,
      ...(headers && { "Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "require-corp" }),
    });
    if (request.method === "HEAD") return void response.end();
    createReadStream(file).pipe(response);
  }).listen(0);
  return { url: `http://localhost:${server.address().port}${prefix}`, close: () => server.close(), denoiser, fail: (value) => (down = value) };
}

/** Resident memory in MB of the process `root` and all processes that descend from it. */
function memory(root) {
  const rows = execSync("ps -eo pid=,ppid=,rss=").toString().trim().split("\n").map((row) => row.trim().split(/\s+/).map(Number));
  const tree = new Set([root]);
  for (let size = 0; size !== tree.size; ) {
    size = tree.size;
    for (const [pid, parent] of rows) if (tree.has(parent)) tree.add(pid);
  }
  return Math.round(rows.reduce((sum, [pid, , rss]) => sum + (tree.has(pid) ? rss : 0), 0) / 1024);
}

const adapters = {
  native: ["--enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan", "--use-vulkan=native", "--use-angle=vulkan", "--ignore-gpu-blocklist", "--disable-gpu-sandbox", "--disable-vulkan-surface"],
  swiftshader: ["--use-webgpu-adapter=swiftshader", "--enable-unsafe-swiftshader", "--disable-gpu-sandbox"],
  none: ["--disable-features=WebGPU"],
};

/** Start Chromium and open the app. Returns the functions that drive the page. */
async function open(adapter, url) {
  const profile = mkdtempSync(join(process.env.PROFILES ?? join(app, "e2e"), ".profile-"));
  const downloads = join(profile, "downloads");
  const child = spawn(chrome, ["--headless=new", "--no-sandbox", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--window-size=1500,950", "--enable-unsafe-webgpu", "--disable-gpu-watchdog", ...adapters[adapter], "about:blank"]);
  const endpoint = await new Promise((resolve, reject) => {
    let log = "";
    child.stderr.on("data", (chunk) => {
      log += chunk;
      const match = log.match(/DevTools listening on (ws:\/\/\S+)/);
      if (match) resolve(match[1]);
    });
    child.on("exit", () => reject(new Error(log.slice(-2000))));
  });
  const target = await (await fetch(`http://localhost:${new URL(endpoint).port}/json/new?about:blank`, { method: "PUT" })).json();
  const socket = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((resolve) => socket.addEventListener("open", resolve));
  const replies = new Map();
  const errors = [];
  const external = [];
  socket.addEventListener("message", (event) => {
    const message = JSON.parse(event.data);
    if (message.id !== undefined) return replies.get(message.id)?.(message);
    if (message.method === "Runtime.exceptionThrown") errors.push(message.params.exceptionDetails.exception?.description ?? message.params.exceptionDetails.text);
    if (message.method === "Runtime.consoleAPICalled" && message.params.type === "error") errors.push(message.params.args.map((arg) => arg.description ?? arg.value).join(" "));
    if (message.method === "Network.requestWillBeSent" && !/^(data:|blob:|about:)/.test(message.params.request.url) && !message.params.request.url.startsWith(new URL(url).origin)) external.push(message.params.request.url);
  });
  let count = 0;
  const send = (method, params = {}) =>
    new Promise((resolve, reject) => {
      const id = ++count;
      replies.set(id, (message) => (message.error ? reject(new Error(`${method}: ${message.error.message}`)) : resolve(message.result)));
      socket.send(JSON.stringify({ id, method, params }));
    });
  const evaluate = async (expression) => {
    const { result, exceptionDetails } = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
    if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
    return result.value;
  };
  const waitFor = async (expression, seconds = 120) => {
    for (const end = Date.now() + 1000 * seconds; Date.now() < end; await new Promise((resolve) => setTimeout(resolve, 50))) {
      // a page that reloads has no context to evaluate in
      const value = await evaluate(expression).catch(() => null);
      if (value) return value;
    }
    throw new Error(`Timeout waiting for ${expression}\n${errors.join("\n")}`);
  };
  /** Click the middle of the element that `expression` evaluates to, with the mouse. */
  const click = async (expression) => {
    const [x, y] = await waitFor(`(() => { const e = ${expression}; if (!e) return null; e.scrollIntoView({ block: "center" }); const r = e.getBoundingClientRect(); return r.width ? [r.x + r.width / 2, r.y + r.height / 2] : null })()`, 20);
    await send("Input.dispatchMouseEvent", { type: "mouseMoved", x, y });
    for (const type of ["mousePressed", "mouseReleased"]) await send("Input.dispatchMouseEvent", { type, x, y, button: "left", clickCount: 1 });
  };
  const close = async () => {
    socket.close();
    child.kill();
    await new Promise((resolve) => child.on("exit", resolve));
    rmSync(profile, { recursive: true, force: true });
  };
  await Promise.all([send("Runtime.enable"), send("Network.enable"), send("Page.enable"), send("DOM.enable")]);
  await send("Browser.setDownloadBehavior", { behavior: "allow", downloadPath: downloads });
  await send("Page.navigate", { url });
  await waitFor("document.querySelector('[data-status]') !== null", 120).catch(async (error) => {
    await close();
    throw error;
  });
  return {
    evaluate, waitFor, click, errors, external, downloads, close,
    /** Run `task` and return its result with the largest memory of the browser while it ran, in MB. */
    async peak(task) {
      let most = memory(child.pid);
      const timer = setInterval(() => (most = Math.max(most, memory(child.pid))), 250);
      try {
        return [await task(), most];
      } finally {
        clearInterval(timer);
      }
    },
    /** Put files into a file input, as the file dialog does. */
    async files(selector, ...paths) {
      const { root } = await send("DOM.getDocument");
      const { nodeId } = await send("DOM.querySelector", { nodeId: root.nodeId, selector });
      await send("DOM.setFileInputFiles", { nodeId, files: paths });
    },
    /** Size of the page as on a phone, or of the window again without arguments. */
    resize: (width, height) => send(width ? "Emulation.setDeviceMetricsOverride" : "Emulation.clearDeviceMetricsOverride", width ? { width, height, deviceScaleFactor: 2, mobile: true } : {}),
    async screenshot(name) {
      const { data } = await send("Page.captureScreenshot", { format: "png" });
      writeFileSync(join(screenshots, `${name}.png`), Buffer.from(data, "base64"));
    },
  };
}

const withText = (selector, text) => `[...document.querySelectorAll(${JSON.stringify(selector)})].find((e) => e.textContent.trim() === ${JSON.stringify(text)})`;
const field = (key) => `document.getElementById(${JSON.stringify(key)})`;
const status = "document.querySelector('[data-status]').dataset.status";
const ready = `${withText("button", "Run reconstruction")}?.disabled === false`;
let failures = 0;
function check(condition, message) {
  if (!condition) failures++;
  console.log(`${condition ? "  ok  " : "  FAIL"} ${message}`);
}

/**
 * The tests of one browser on one site. `kind` is `full`, `pages` for a site that is isolated by the service worker
 * or `unisolated` for one that cannot be.
 */
async function run(adapter, { url, denoiser, fail }, kind = "full") {
  const page = await open(adapter, url);
  const { evaluate, waitFor, click } = page;
  if (kind === "pages") await waitFor("crossOriginIsolated && document.querySelector('[data-status]') !== null", 60);
  const gpu = await evaluate(`(async () => { const a = await navigator.gpu?.requestAdapter(); return a ? [a.info.vendor, a.info.architecture, a.info.description].join(" ") : null })()`);
  const isolated = await evaluate("crossOriginIsolated");
  console.log(`${kind} site ${url}\nWebGPU adapter (${adapter}): ${gpu ?? "none"}; cross-origin isolated: ${isolated}; service worker: ${await evaluate("!!navigator.serviceWorker.controller")}`);
  const devices = gpu ? ["cpu", "gpu"] : ["cpu"];

  /** Choose the option with `value` in the select of a setting. */
  async function choose(key, value) {
    const label = await waitFor(`${field(key)}?.parentElement.querySelector('select option[value="${value}"]')?.textContent`, 20);
    if ((await evaluate(`${field(key)}.textContent.trim()`)) === label) return;
    await click(field(key));
    await click(withText("[role=option]", label));
    await waitFor(`${field(key)}?.textContent.trim() === ${JSON.stringify(label)}`, 20);
  }
  /** Type a number or text into a setting. */
  const type = (key, value) =>
    evaluate(`(() => { const e = ${field(key)}; Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set.call(e, ${JSON.stringify(String(value))}); e.dispatchEvent(new Event("input", { bubbles: true })) })()`);
  async function load(file) {
    await page.files('input[aria-label="Measurement file"]', file);
    await waitFor(`${ready} || document.body.textContent.includes("Could not read the file")`);
    return evaluate("document.querySelector('[role=status]')?.textContent ?? document.querySelector('pre')?.textContent ?? 'loaded'");
  }
  /** Set the settings, run and wait for the end. Returns the middle slice of the first image, or the error. */
  async function reconstruct(algorithm, device, settings = {}) {
    await choose("algorithm", algorithm);
    await choose("params.device", device);
    await waitFor(ready);
    for (const [key, value] of Object.entries(settings)) await ((await evaluate(`${field(`params.${key}`)}.tagName`)) === "INPUT" ? type : choose)(`params.${key}`, value);
    // each network setting that chooses a file has its own input, which is new whenever the file is chosen
    for (const id of await evaluate(`[...document.querySelectorAll('input[id^="networks."]')].filter((e) => !e.files.length).map((e) => e.id)`)) await page.files(`[id="${id}"]`, join(fixtures, "nn/cnn.onnx"));
    await click(withText("button", "Run reconstruction"));
    await waitFor(`${status} === "running" || ${status} === "finished" || ${status} === "failed"`, 20);
    const end = await waitFor(`["finished", "failed"].includes(${status}) && ${status}`, 600);
    if (end === "failed") return { error: await evaluate("document.querySelector('pre').textContent") };
    return evaluate(`(async () => {
      const root = document.querySelector('[data-status]');
      const shape = root.dataset.shape.split(",").map(Number);
      const { data } = await mrapp.call("slice", { orientation: "yx", index: shape.at(-3) >> 1, batch: shape.slice(0, -4).map(() => 0), display: { component: "magnitude" } });
      return { shape, seconds: Number(root.querySelector(".job-meta [title^=Duration]").textContent.split(" ")[0]), engine: root.querySelector(".job-actions span").textContent, data: [...data] };
    })()`);
  }
  /** Run `task` and return its result with the seconds that each stage of the status line was shown. */
  async function stages(task) {
    await evaluate(`(() => {
      const seen = (window.stages = []);
      window.watch?.disconnect();
      window.watch = new MutationObserver(() => {
        const stage = document.querySelector('[role=status]')?.textContent.trim().replace(/ \\d+\\/\\d+$/, "") ?? "";
        if (stage !== seen.at(-1)?.[0]) seen.push([stage, performance.now()]);
      });
      window.watch.observe(document.body, { subtree: true, childList: true, characterData: true });
    })()`);
    const result = await task();
    const seen = await evaluate("window.stages");
    return [result, seen.slice(0, -1).map(([stage, time], i) => `${stage} ${((seen[i + 1][1] - time) / 1000).toFixed(1)} s`).join(", ")];
  }
  const norm = (values) => Math.sqrt(values.reduce((sum, value) => sum + value * value, 0));
  /** Run a method on all devices and compare the images. */
  async function compare(name, algorithm, settings, tolerance) {
    const images = {};
    for (const device of devices) {
      const result = await reconstruct(algorithm, device, settings);
      if (result.error) {
        check(false, `${name} ${algorithm} ${device}: ${result.error.split("\n")[0]}`);
        continue;
      }
      images[device] = result.data;
      check(result.data.every(Number.isFinite) && norm(result.data) > 0, `${name} ${algorithm} on ${result.engine}: ${result.shape.join("x")} in ${result.seconds} s, finite and non-zero (norm ${norm(result.data).toExponential(3)})`);
    }
    if (images.cpu && images.gpu) {
      const difference = norm(images.cpu.map((value, i) => value - images.gpu[i])) / norm(images.cpu);
      check(difference < tolerance, `${name} ${algorithm}: CPU and GPU differ by ${difference.toExponential(2)} (tolerance ${tolerance})`);
    }
  }

  try {
  /** ZENODO=1 downloads the demo measurement from zenodo.org and reconstructs it. */
  async function demo() {
    if (!process.env.ZENODO) return;
    await click(`[...document.querySelectorAll("button")].find((e) => e.textContent.startsWith("Load demo data"))`);
    await waitFor(`${ready} && document.body.textContent.includes("Subject01-Brain-T2_average0")`, 300);
    const result = await reconstruct("direct_reconstruction", "cpu");
    check(!result.error && Math.hypot(...result.data) > 0, `${kind}: demo measurement of Zenodo reconstructs, ${result.error ?? `shape ${result.shape} on ${result.engine}`}`);
    check(page.external.length > 0 && page.external.every((address) => address.startsWith("https://zenodo.org/")), `${kind}: only zenodo.org is asked for the demo`);
  }
  if (denoiser !== undefined) {
    const offered = await evaluate(`!!${field("params.post_denoiser")}.parentElement.querySelector('select option[value="score-qmri"]')`);
    check(offered === denoiser, `${kind}: the built-in denoiser is ${offered ? "" : "not "}offered ${denoiser ? "with" : "without"} its network`);
  }
  if (kind !== "full") {
    await load(join(fixtures, "ismrmrd_radial.h5"));
    check(isolated === (kind === "pages"), `${kind}: cross-origin isolated is ${isolated}`);
    for (const device of devices) {
      const result = await reconstruct("direct_reconstruction", device);
      const threads = Number(/(\d+) threads/.exec(result.engine)?.[1] ?? 1);
      const expected = device === "gpu" ? result.engine === "WebGPU" : kind === "pages" ? threads > 1 : result.engine.includes("one thread");
      check(!result.error && Math.hypot(...result.data) > 0 && expected, `${kind}: direct reconstruction on ${result.error ?? result.engine} in ${result.seconds} s`);
    }
    if (kind === "pages" && denoiser) {
      const result = await reconstruct("direct_reconstruction", "cpu", { post_denoiser: "score-qmri" });
      check(!result.error && Math.hypot(...result.data) > 0, `pages: built-in denoiser on ${result.error ?? result.engine} in ${result.seconds} s, network from ${requested.findLast((path) => path.endsWith(".onnx"))}`);
      await choose("params.post_denoiser", "none");
    }
    if (kind === "pages") {
      const result = await reconstruct("pnp_admm", "cpu", { denoiser: "file" });
      check(!result.error && Math.hypot(...result.data) > 0, `pages: PnP with cnn.onnx on ${result.error ?? result.engine} in ${result.seconds} s, onnxruntime from ${[...new Set(requested.filter((path) => path.includes("/ort/")))].at(-1)}`);
    }
    await demo();
    await page.screenshot(kind);
    if (kind === "pages") {
      fail(true);
      await evaluate("void setTimeout(() => location.reload())");
      const started = await waitFor("performance.getEntriesByType('navigation')[0].deliveryType === 'cache-storage' && document.querySelector('[data-status]') !== null", 30).catch(() => false);
      check(started, "pages: the app starts from the copies of the service worker while the server is unreachable");
      fail(false);
    }
    return gpu;
  }
  await page.screenshot("empty");
  await page.resize(390, 844);
  await click(withText("main button", "Choose a file"));
  check(await waitFor("document.getElementById('jobs').matches(':popover-open')", 10).catch(() => false), "phone: the empty page opens the drawer with the file");
  await page.resize();
  await page.waitFor("document.querySelector('.job-header .jobs-toggle').offsetWidth === 0", 10);
  const data = { radial: "ismrmrd_radial.h5", cartesian: "ismrmrd_cartesian.h5", twix_vb: "twix_vb.dat", twix_vd: "twix_vd.dat", mr2: "kdata.mr2" };
  const cases = {
    radial: [["direct_reconstruction", {}, 1e-3], ["sense", {}, 1e-2], ["sense", { iterations: 3 }, 1e-3], ["tv", { iterations: 30 }, 1e-2], ["wavelet", { iterations: 30 }, 1e-2], ["tgv", { iterations: 30 }, 1e-2], ["gaussian_splat", { gaussians: 64, iterations: 20 }, 0.2]],
    cartesian: [["direct_reconstruction", {}, 1e-3], ["sense", {}, 1e-3], ["grappa", {}, 1e-3], ["tv", { iterations: 30 }, 1e-2],
      // the two repetitions of this fixture stand in for a series
      ["low_rank", { iterations: 5 }, 1e-2], ["low_rank", { mode: "local", patch_size: 4, iterations: 5 }, 1e-2], ["quantitative", { times_ms: "10,50" }, 1e-2]],
  };
  // The readouts of these fixtures have different slice orientations: they test the readers, and the library refuses to make an image of them.
  const unfit = ["twix_vb", "twix_vd", "mr2"];
  for (const [name, file] of Object.entries(data)) {
    if (process.env.ONLY && !process.env.ONLY.split(",").includes(name)) continue;
    console.log(`${name}: ${await load(join(fixtures, file))}`);
    if (name === "radial") await page.screenshot("form");
    const plane = await evaluate(`mrapp.call("kspace", { indices: [] }).then(({ shape, pixels }) => ({ shape, peak: Math.max(...pixels) }))`);
    check(plane.peak > 0, `${name} k-space plane of ${plane.shape.join("x")} has values`);
    for (const [algorithm, settings, tolerance] of cases[name] ?? []) await compare(name, algorithm, settings, tolerance);
    if (unfit.includes(name)) {
      const { error } = await reconstruct("direct_reconstruction", "cpu");
      check(error?.startsWith("Dimension mismatch"), `${name} direct reconstruction is refused: ${error}`);
    }
  }

  if (!process.env.ONLY || process.env.ONLY === "extras") {
    console.log("postprocessing, cancel, network and export on the radial fixture");
    await load(join(fixtures, data.radial));
    await compare("radial with CLAHE", "direct_reconstruction", { post_equalization: "clahe", post_clahe_tile_size: 8 }, 1e-2);
    await choose("params.post_equalization", "none");

    // a run that would take very long, canceled from the status panel once it iterates
    await choose("algorithm", "tv");
    await choose("params.device", "cpu");
    await waitFor(ready);
    await type("params.iterations", 5000000);
    await click(withText("button", "Run reconstruction"));
    await waitFor(`document.querySelector('progress')?.value > 3`, 60);
    const iteration = await evaluate("document.querySelector('[role=status]').textContent");
    const canceled = Date.now();
    await click(`[...document.querySelectorAll('[data-status] button')].find((e) => e.textContent.trim() === "Cancel")`);
    await waitFor(`${status} === "idle" && ${ready}`, 60);
    check(true, `canceled at "${iteration}"; the form was ready again after ${Date.now() - canceled} ms`);
    await type("params.iterations", 30);
    const after = await reconstruct("direct_reconstruction", "cpu");
    check(!after.error && norm(after.data) > 0, `direct reconstruction after the cancel: ${after.error ?? `${after.seconds} s`}`);

    const local = !process.env.URL;
    if (local) check(!requested.some((path) => path.startsWith("/ort/")), "no file of onnxruntime was requested before a network was used");
    await compare("radial with cnn.onnx", "pnp_admm", { denoiser: "file" }, 1e-2);
    if (local) check(requested.includes("/ort/ort-wasm-simd-threaded.jsep.wasm"), `onnxruntime loaded ${[...new Set(requested.filter((path) => path.startsWith("/ort/")))].join(", ")}`);
    await compare("radial with cnn.onnx", "modl", { network: "file" }, 1e-2);
    await compare("radial with cnn.onnx as denoiser", "direct_reconstruction", { post_denoiser: "file" }, 1e-2);
    // the denoiser of the method and that of the postprocessing each have their file
    await compare("radial with cnn.onnx twice", "pnp_admm", { denoiser: "file", post_denoiser: "file" }, 1e-2);
    await page.screenshot("networks");
    await choose("params.post_denoiser", "none");

    await reconstruct("sense", devices.at(-1));
    await new Promise((resolve) => setTimeout(resolve, 1500));
    await page.screenshot("reconstruction");
    // on a phone the header is one row, and the drawer stays open while a setting is chosen
    await page.resize(390, 844);
    await page.waitFor("document.querySelector('.job-header .jobs-toggle').offsetWidth > 0", 10);
    await page.screenshot("phone");
    check((await evaluate("document.querySelector('.job-header').offsetHeight")) <= 52, "phone: the header is one row");
    await click("document.querySelector('.job-header .jobs-toggle')");
    await choose("algorithm", "tv");
    check(await evaluate("document.getElementById('jobs').matches(':popover-open')"), "phone: the drawer stays open after a choice");
    await page.screenshot("phone-drawer");
    await choose("algorithm", "sense");
    for (let taps = 0; taps < 2; taps++) await click(field("algorithm"));
    await new Promise((resolve) => setTimeout(resolve, 300));
    check(await evaluate("document.getElementById('jobs').matches(':popover-open')"), "phone: the drawer stays open after two taps on a choice");
    if (await evaluate("!!document.querySelector('[role=option]')")) await click(withText("[role=option]", "Iterative SENSE"));
    await waitFor("!document.querySelector('[role=option]')", 10);
    await click("document.querySelector('#jobs .drawer-scrim')");
    check(!(await evaluate("document.getElementById('jobs').matches(':popover-open')")), "phone: a tap beside the drawer closes it");
    await page.resize();
    await page.waitFor("document.querySelector('.job-header .jobs-toggle').offsetWidth === 0", 10);
    await click(`document.querySelector('[data-status] button:has([aria-label=Export])')`);
    await click(withText("[role=menuitem]", "DICOM (zip)"));
    const archive = await (async () => {
      for (let i = 0; i < 200; i++, await new Promise((resolve) => setTimeout(resolve, 100))) {
        const done = existsSync(page.downloads) && readdirSync(page.downloads).find((name) => name.endsWith(".zip"));
        if (done) return join(page.downloads, done);
      }
    })();
    const entries = archive ? Object.entries(unzipSync(readFileSync(archive))) : [];
    check(entries.length > 0 && entries.every(([, bytes]) => String.fromCharCode(...bytes.subarray(128, 132)) === "DICM"), `DICOM export: ${archive?.split("/").at(-1)} with ${entries.length} files (${entries.map(([name, bytes]) => `${name} ${bytes.length} B`).slice(0, 3).join(", ")})`);

    await click(withText("[data-status] button", "K-space"));
    await new Promise((resolve) => setTimeout(resolve, 2500));
    await page.screenshot("kspace");
    const layout = `document.querySelector('select[aria-label="K-space layout"]')`;
    await evaluate(`(() => { ${layout}.value = "samples"; ${layout}.dispatchEvent(new Event("change", { bubbles: true })) })()`);
    check(await waitFor(`document.querySelector('[aria-label="K-space viewer"]').textContent.includes("kx–ky samples")`, 20).catch(() => false), "k-space: the samples of the first plane show without a choice of coil");
  }

  if (references && (!process.env.ONLY || process.env.ONLY === "denoiser")) {
    console.log(`built-in denoiser, ${model} (${(statSync(model).size / 1e6).toFixed(1)} MB)`);
    const local = !process.env.URL;
    const fetched = () => requested.filter((path) => path.endsWith("models/score-qmri.onnx")).length;
    const distance = (a, b) => norm(a.map((value, i) => value - b[i])) / norm(b);
    if (local) check(fetched() === 0, "the network was not fetched before the denoiser was used");
    for (const [name, expected] of Object.entries(references)) {
      const file = [join(fixtures, name), ...(process.env.MEASUREMENTS ?? "").split(",")].find((path) => path.endsWith(name) && existsSync(path));
      if (!file) continue;
      console.log(`${name}: ${await load(file)}`);
      await choose("params.trajectory_calculator", "cartesian");
      await waitFor(ready);
      const images = {};
      for (const device of devices) {
        const plain = await reconstruct("direct_reconstruction", device, { post_denoiser: "none" });
        // the first run of each device fetches the network, the second finds it in the cache
        await evaluate(`caches.delete("mrapp-models")`);
        const before = fetched();
        const [[first, firstStages], most] = await page.peak(() => stages(() => reconstruct("direct_reconstruction", device, { post_denoiser: "score-qmri" })));
        await waitFor(`caches.open("mrapp-models").then((cache) => cache.keys()).then((keys) => keys.length === 1)`, 120);
        // a run on the other device starts a new worker, which has to load the network again
        await reconstruct("direct_reconstruction", devices.find((other) => other !== device) ?? device, { post_denoiser: "none" });
        const [later, laterStages] = await stages(() => reconstruct("direct_reconstruction", device, { post_denoiser: "score-qmri" }));
        if (first.error || later.error) {
          check(false, `${name} denoised on ${device}: ${(first.error ?? later.error).split("\n")[0]}`);
          continue;
        }
        const [again, againStages] = await stages(() => reconstruct("direct_reconstruction", device, { post_denoiser: "score-qmri" }));
        images[device] = later.data;
        check(!local || fetched() === before + 1, `${name} on ${later.engine}: ${plain.seconds} s without denoiser, ${first.seconds} s with it on the first run (${firstStages}), ${later.seconds} s in a new worker (${laterStages}), which took the network from the cache, ${again.seconds} s in the same worker (${againStages}); browser memory up to ${most} MB`);
        check(distance(plain.data, expected.direct) < 1e-3, `${name} on ${device}: direct reconstruction differs from Python by ${distance(plain.data, expected.direct).toExponential(2)} (tolerance 1e-3)`);
        check(distance(later.data, expected.denoised) < 1e-2, `${name} on ${device}: denoised image differs from Python by ${distance(later.data, expected.denoised).toExponential(2)} (tolerance 1e-2), from the image before by ${distance(later.data, plain.data).toExponential(2)}`);
      }
      if (images.cpu && images.gpu) check(distance(images.gpu, images.cpu) < 1e-2, `${name}: denoised on CPU and GPU differ by ${distance(images.gpu, images.cpu).toExponential(2)} (tolerance 1e-2)`);
    }
    await load(join(fixtures, "ismrmrd_cartesian.h5"));
    await compare("cartesian with score-qmri", "pnp_admm", { denoiser: "score-qmri", iterations: 2 }, 1e-2);
    await choose("params.post_denoiser", "none");
    await choose("params.trajectory_calculator", "auto");
  }

  if (!process.env.ONLY || process.env.ONLY === "modl") {
    console.log("built-in MoDL");
    const distance = (a, b) => norm(a.map((value, i) => value - b[i])) / norm(b);
    const psnr = (a, b) => (10 * Math.log10((Math.max(...b) ** 2 * b.length) / norm(a.map((value, i) => value - b[i])) ** 2)).toFixed(2);
    await load(join(fixtures, "ismrmrd_cartesian.h5"));
    await compare("cartesian with the built-in network", "modl", { network: "modl-fastmri" }, 1e-2);
    const expected = existsSync(join(modl, "fastmri.json")) ? JSON.parse(readFileSync(join(modl, "fastmri.json"))) : {};
    for (const [name, { modl: image, target }] of Object.entries(expected)) {
      console.log(`${name}: ${await load(join(modl, name))}`);
      const images = {};
      for (const device of devices) {
        const start = await reconstruct("sense", device, { csm_algorithm: image ? "none" : "walsh", iterations: 5 });
        const [first, firstStages] = await stages(() => reconstruct("modl", device, { network: "modl-fastmri" }));
        const [again, againStages] = await stages(() => reconstruct("modl", device));
        if (start.error || first.error || again.error) {
          check(false, `${name} on ${device}: ${(start.error ?? first.error ?? again.error).split("\n")[0]}`);
          continue;
        }
        images[device] = again.data;
        check(Number(psnr(again.data, target)) > Number(psnr(start.data, target)), `${name} on ${again.engine}: ${again.shape.join("x")}, ${first.seconds} s on the first run (${firstStages}), ${again.seconds} s on the next (${againStages}); PSNR to the fully sampled image ${psnr(again.data, target)} dB, of 5 CG iterations ${psnr(start.data, target)} dB`);
        if (image) check(distance(again.data, image) < 1e-2, `${name} on ${device}: differs from PyTorch by ${distance(again.data, image).toExponential(2)} (tolerance 1e-2)`);
      }
      if (images.cpu && images.gpu) check(distance(images.gpu, images.cpu) < 1e-2, `${name}: CPU and GPU differ by ${distance(images.gpu, images.cpu).toExponential(2)} (tolerance 1e-2)`);
    }
    await choose("params.csm_algorithm", "walsh");
  }

  if (process.env.REAL) {
    console.log(`${process.env.REAL}: ${await load(process.env.REAL)}`);
    for (const algorithm of (process.env.REAL_ALGORITHMS ?? "direct_reconstruction,sense").split(",")) await compare("real", algorithm, {}, 1e-2);
    await new Promise((resolve) => setTimeout(resolve, 2500));
    await page.screenshot("real");
    await click(withText("[data-status] button", "K-space"));
    await new Promise((resolve) => setTimeout(resolve, 4000));
    await page.screenshot("real-kspace");
  }

  check(page.external.length === 0, `requests to other origins: ${page.external.join(", ") || "none"}`);
  await demo();
  } finally {
    if (page.errors.length) console.log(`console errors:\n${[...new Set(page.errors)].join("\n")}`);
    await page.close();
  }
  return gpu;
}

// URL=<address> tests a server that already runs, such as that of `npm run dev`
const sites = process.env.URL
  ? [[{ url: process.env.URL, close() {} }, "full"]]
  : [[serve(), "full"], [serve({ prefix: "/mrapp/", headers: false }), "pages"], [serve({ prefix: "/mrapp/", headers: false, worker: false, denoiser: false }), "unisolated"]];
let adapter = process.env.GPU ?? "native";
for (const [site, kind] of sites) {
  if (process.env.SITE && process.env.SITE !== kind) continue;
  try {
    // without a native adapter the GPU backend is tested on the software adapter
    if (!(await run(adapter, site, kind)) && adapter === "native") await run((adapter = "swiftshader"), site, kind);
  } finally {
    site.close();
  }
}
console.log(failures ? `${failures} checks failed` : "all checks passed");
process.exit(failures ? 1 : 0);
