// Service worker for hosts that cannot send the headers of cross-origin isolation, such as GitHub Pages: it adds
// them to the responses of the app, which `src/isolation.ts` registers it for. Responses that have them pass unchanged.
// It keeps a copy of what the app fetched from its own site and answers with it when the network fails, so that the
// app starts without a connection. The networks of the denoiser have a cache of their own.
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));
/** Keep a copy of a response. The page of a new deployment drops the copies of the last one, whose files have other names. */
async function keep(request, response) {
  const last = request.mode === "navigate" && (await caches.match(request));
  if (last && last.headers.get("ETag") !== response.headers.get("ETag")) await caches.delete("mrapp");
  await (await caches.open("mrapp")).put(request, response);
}
self.addEventListener("fetch", (event) => {
  const { request } = event;
  // such requests of other origins cannot be fetched from here
  if (request.cache === "only-if-cached" && request.mode !== "same-origin") return;
  const kept = request.method === "GET" && request.url.startsWith(self.registration.scope) && !request.url.includes("/models/");
  event.respondWith(
    fetch(request).then(
      (response) => {
        if (response.status === 0 || response.headers.has("Cross-Origin-Embedder-Policy")) return response;
        const headers = new Headers(response.headers);
        headers.set("Cross-Origin-Opener-Policy", "same-origin");
        headers.set("Cross-Origin-Embedder-Policy", "require-corp");
        const isolated = new Response(response.body, { status: response.status, statusText: response.statusText, headers });
        if (!kept || response.status !== 200) return isolated;
        const copy = isolated.clone();
        event.waitUntil(keep(request, copy));
        return isolated;
      },
      async (error) => (kept && (await caches.match(request))) || Promise.reject(error),
    ),
  );
});
