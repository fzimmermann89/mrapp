// Exercise the bundled worker in Chromium using local assets and Python test scripts.
import { chromium } from "playwright-core";
const browser = await chromium.launch({
  executablePath: process.env.CHROME,
  args: [
    "--enable-unsafe-webgpu",
    "--enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan",
    "--use-vulkan=native",
    "--use-angle=vulkan",
    "--ignore-gpu-blocklist",
    "--disable-vulkan-surface",
  ],
});
export { browser };
export async function pageFor(dir) {
  const page = await browser.newPage();
  page.setDefaultTimeout(180000);
  page.on("pageerror", console.error);
  page.on("console", (m) => {
    if (m.type() === "error") console.error(m.text().slice(-300));
  });
  await page.context().route("https://localhost/mrapp/**", async (route) => {
    const name = new URL(route.request().url()).pathname.slice(7) || "index.html";
    try {
      await route.fulfill({ path: dir + "/" + name });
    } catch {
      await route.fulfill({ status: 404 });
    }
  });
  return page;
}
