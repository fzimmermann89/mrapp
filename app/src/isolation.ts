/**
 * Make the page cross-origin isolated on hosts that do not send the headers for it: register the service worker
 * that adds them and reload once, so that the page comes through it. The threads of the CPU backend need the
 * isolation. Where the headers are sent, or the service worker cannot be had, nothing happens.
 */
export async function isolate(): Promise<void> {
  // the next page without isolation, e.g. after a reload that bypasses the service worker, reloads again
  if (crossOriginIsolated) sessionStorage.removeItem("isolation");
  if (crossOriginIsolated || !navigator.serviceWorker) return;
  try {
    await navigator.serviceWorker.register(new URL("isolation.js", document.baseURI));
    await navigator.serviceWorker.ready;
  } catch {
    return;
  }
  // a page that stays without isolation after its reload goes on without it
  if (sessionStorage.getItem("isolation")) return;
  sessionStorage.setItem("isolation", "reloaded");
  location.reload();
  await new Promise(() => {});
}
