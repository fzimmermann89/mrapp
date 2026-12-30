/** Exercise the production bundle under a GitHub Pages project path. */
import assert from "node:assert/strict";
import { browser, pageFor } from "./browser.mjs";
const page = await pageFor("dist");
const button = (name) => page.getByRole("button", { name, exact: true });
try {
  await page.goto("https://localhost/mrapp/");
  await page.getByText(/Load demo data/).click();
  await button("Edit Python").click();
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
  await page.getByText("Edited method", { exact: true }).first().waitFor();
  assert(await page.evaluate(() => localStorage.getItem("mrapp:method:direct")?.includes("Edited method")));
  await button("Run reconstruction").click();
  await page.locator("[data-status=finished]").waitFor();
  await page.getByLabel("YX image").first().waitFor();
  await button("K-space").click();
  await page.getByLabel("Raw K-space").waitFor();
  assert.equal(await page.getByLabel("K-space layout").count(), 0);
  await page.reload();
  await page.getByText("Edited method", { exact: true }).first().waitFor({ timeout: 10000 });
  console.log("Python diagnostics, completion, local edits, reconstruction and viewers passed");
} catch (e) {
  console.error((await page.locator("body").innerText()).slice(-900));
  throw e;
} finally {
  await browser.close();
}
