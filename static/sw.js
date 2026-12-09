const CACHE_NAME = "synapse-ai-shell-v37";
const SHELL_ASSETS = [
  "/static/vendor/katex/katex.min.css",
  "/static/vendor/katex/katex.min.js",
  "/static/vendor/katex/auto-render.min.js",
  "/static/css/styles.css",
  "/static/js/api.js",
  "/static/js/memory_game.js",
  "/static/js/app.js",
  "/static/manifest.json",
  "/static/icons/icon.svg"
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(SHELL_ASSETS)).catch(() => {})
  );
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    )
  );
  self.clients.claim();
});

self.addEventListener("fetch", (event) => {
  if (event.request.method !== "GET") return;
  const url = new URL(event.request.url);

  // Network-first strictly for static shell assets; never cache authenticated API or user data
  if (url.pathname.startsWith("/static/")) {
    event.respondWith(
      fetch(event.request)
        .then((resp) => {
          if (resp && resp.ok) {
            const copy = resp.clone();
            caches.open(CACHE_NAME).then((c) => c.put(event.request, copy));
          }
          return resp;
        })
        .catch(() => caches.match(event.request))
    );
  }
});
