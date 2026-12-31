/** Exercise the production bundle under a GitHub Pages project path. */
import assert from "node:assert/strict";
import { browser, pageFor } from "./browser.mjs";
const page = await pageFor("dist");
const requests = [];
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
  await page.getByLabel("Output name").fill("Test reconstruction");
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
  assert.equal(await page.getByLabel("Output name").inputValue(), "Test reconstruction");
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
  page.once("dialog", (dialog) => dialog.accept());
  await button("Delete method").click();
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
