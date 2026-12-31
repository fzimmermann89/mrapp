/** Exercise the production bundle under a GitHub Pages project path. */
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { unzipSync } from "fflate";
import { browser, pageFor } from "./browser.mjs";
const page = await pageFor("dist");
const requests = [];
const workers = [];
page.on("worker", (worker) => {
  if (worker.url().endsWith("/worker.js")) workers.push(worker);
});
page.context().on("request", (request) => requests.push(request.url()));
const button = (name) => page.getByRole("button", { name, exact: true });
try {
  await page.goto("https://localhost/mrapp/");
  await page.getByLabel("Loading reconstruction tools").waitFor();
  assert.equal(await page.getByRole("progressbar").count(), 1);
  await page.getByText(/Load demo data/).click();
  await button("Run reconstruction").click();
  await button("Cancel").click();
  await button("Run reconstruction").waitFor({ timeout: 5000 });
  assert.equal(await page.getByLabel("Output name").count(), 0);
  assert.equal(
    await page.getByRole("link", { name: "MRapp on GitHub" }).getAttribute("href"),
    "https://github.com/fzimmermann89/mrapp",
  );
  await page.getByLabel("Loading reconstruction tools").waitFor();
  assert.equal(await page.getByRole("progressbar").count(), 1);
  assert(!requests.some((url) => /Editor-|libraries.json|modl-fastmri|matplotlib-/.test(url)));
  await button("Edit Direct code").click();
  await page.getByText(/Pyright · 0 problems/).waitFor({ timeout: 30000 });
  await page.keyboard.press("Control+End");
  await page.keyboard.insertText("\nvalue: int = 'bad'\n");
  await page.getByText(/Pyright · 1 problem/).waitFor({ timeout: 15000 });
  await page.keyboard.insertText("value.");
  await page.keyboard.press("Control+Space");
  await page.locator(".suggest-widget").getByText("bit_length", { exact: true }).first().waitFor({ timeout: 15000 });
  await page.keyboard.press("Escape");
  await button("Restore default").click();
  await page.locator(".monaco-editor .view-lines").first().click();
  await page.keyboard.press("Control+End");
  await page.keyboard.insertText('\nname = "Edited method"\n');
  await button("Save locally").click();
  await page.locator("#algorithm").filter({ hasText: "Edited method · Edited" }).waitFor();
  assert(await page.evaluate(() => localStorage.getItem("mrapp:method:direct")?.includes("Edited method")));
  await page.locator("#algorithm").click();
  await page.getByRole("option", { name: /New from Edited method/ }).click();
  await button("Save locally").click();
  await page.locator("#algorithm").filter({ hasText: "My method 1" }).waitFor({ timeout: 15000 });
  assert.equal(
    await page.evaluate(() => Object.keys(localStorage).filter((k) => k.startsWith("mrapp:method:local_")).length),
    1,
  );
  await button("Run reconstruction").click();
  await page.locator("[data-status=finished]").waitFor();
  assert(!requests.some((url) => /modl-fastmri|matplotlib-/.test(url)));
  await page.getByLabel("YX image").first().waitFor();
  async function download(label, filename) {
    await button("Export").click();
    const [download] = await Promise.all([
      page.waitForEvent("download", { timeout: 30000 }),
      page.getByRole("menuitem", { name: label, exact: true }).click(),
    ]);
    assert.equal(download.suggestedFilename(), filename);
    return readFile(await download.path());
  }
  assert.equal((await download("HDF5", "brain_reconstruction.h5")).toString("ascii", 1, 4), "HDF");
  assert.equal((await download("NumPy", "brain_reconstruction.npy")).toString("ascii", 1, 6), "NUMPY");
  assert.equal((await download("NIfTI", "brain_reconstruction.nii")).toString("ascii", 4, 7), "n+2");
  const dicom = unzipSync(await download("DICOM (zip)", "brain_reconstruction.dicom.zip"));
  assert.equal(Buffer.from(Object.values(dicom)[0]).toString("ascii", 128, 132), "DICM");
  const script = (await download("Python script", "reconstruct.py")).toString();
  assert.match(script, /My method 1/);
  assert.match(script, /brain\.h5/);
  assert.deepEqual(await download("Input file", "brain.h5"), await readFile("public/demo/brain.h5"));
  // A CPU-only method must reuse the loaded interpreter and measurement.
  const workerCount = workers.length;
  const before = requests.length;
  const device = page.locator('[id="params.device"]');
  const originalDevice = await device.innerText();
  for (const name of ["Gaussian splat", "Edited method"]) {
    await page.locator("#algorithm").click();
    await page.getByRole("option", { name: new RegExp("^" + name) }).click();
    if (name === "Gaussian splat") {
      assert.equal(await device.innerText(), "CPU (Wasm)");
      await page.locator('[id="params.iterations"]').fill("2");
    } else {
      assert.equal(await device.innerText(), originalDevice);
    }
    await button("Run reconstruction").click();
    await page.locator("[data-status=finished] .job-meta").getByText(name, { exact: true }).waitFor({ timeout: 30000 });
    await page.getByLabel("YX image").first().waitFor();
  }
  assert.equal(workers.length, workerCount);
  assert.deepEqual(
    requests.slice(before).filter((url) => url.includes("/torch/")),
    [],
  );
  await button("K-space").click();
  await page.getByLabel("Raw K-space").waitFor();
  assert.equal(await page.getByLabel("K-space layout").count(), 0);
  await page.setViewportSize({ width: 390, height: 844 });
  await button("Open settings").click();
  await button("View result").click();
  await page.getByLabel("YX image").first().waitFor({ timeout: 5000 });
  await page.reload();
  await page.getByLabel("Loading reconstruction tools").waitFor();
  assert.equal(await page.getByRole("progressbar").count(), 1);
  assert.equal(await page.locator("main").isVisible(), false);
  await page.locator("#algorithm").filter({ hasText: "Edited method · Edited" }).waitFor({ timeout: 10000 });
  await page.locator("#algorithm").click();
  await page.getByRole("option", { name: /^My method 1/ }).click();
  await button("Edit My method 1 code").click();
  const editor = page.getByRole("dialog", { name: "Edit reconstruction" });
  await button("Editor options").waitFor();
  await page.setViewportSize({ width: 390, height: 440 });
  await page.waitForFunction(() => document.querySelector("dialog").offsetHeight === 440);
  assert((await editor.locator("header").boundingBox()).height <= 48);
  assert((await editor.locator(".monaco-editor").first().boundingBox()).width >= 388);
  await editor.locator(".monaco-editor .view-lines").first().click();
  await page.keyboard.press("Control+End");
  await page.keyboard.insertText("\n# rotation_test");
  await page.setViewportSize({ width: 900, height: 600 });
  await button("Delete method").waitFor();
  await page.setViewportSize({ width: 390, height: 440 });
  await editor.locator(".view-lines").getByText("# rotation_test", { exact: true }).waitFor({ timeout: 5000 });
  await button("Editor options").click();
  page.once("dialog", (dialog) => dialog.accept());
  await page.getByRole("menuitem", { name: "Delete method" }).click();
  assert.equal(
    await page.evaluate(() => Object.keys(localStorage).filter((k) => k.startsWith("mrapp:method:local_")).length),
    0,
  );
  console.log("Python diagnostics, completion, local edits, reconstruction and viewers passed");
} catch (e) {
  console.error((await page.locator("body").innerText()).slice(-900));
  throw e;
} finally {
  await browser.close();
}
