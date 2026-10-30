// Caches the app shell so IMPERIAL opens offline. The model itself is cached by WebLLM.
const CACHE = "imperial-v161";
// Where the page keeps the notification service's address, so a push can fetch its words.
const PUSH = "imperial-push";
// Libraries the app loads from jsDelivr. Their addresses carry a version, so a saved copy never goes stale,
// and keeping them is what lets IMPERIAL start with no signal.
const LIBS = "imperial-libs";
const SHELL = ["./", "index.html", "style.css", "app.js", "mind.js", "persona.js", "tools.js", "files.js", "python.js", "wake.js", "manifest.webmanifest",
  "icons/icon-192.png", "icons/icon-512.png", "icons/apple-touch-icon.png", "fonts/JosefinSans.woff2"];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL)));
  self.skipWaiting();
});

self.addEventListener("activate", (e) => {
  // Only old copies of the app go. Everything else stays, above all the on-phone brain WebLLM keeps
  // (about 1 GB), which every update used to delete and download again.
  e.waitUntil(caches.keys().then((keys) =>
    Promise.all(keys.filter((k) => k.startsWith("imperial-v") && k !== CACHE).map((k) => caches.delete(k)))));
  self.clients.claim();
});

self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  if (url.hostname === "cdn.jsdelivr.net" && e.request.method === "GET") {
    e.respondWith(caches.open(LIBS).then(async (c) => {
      const saved = await c.match(e.request);
      if (saved) return saved;
      const res = await fetch(e.request);
      if (res.ok) c.put(e.request, res.clone());
      return res;
    }));
    return;
  }
  if (url.origin !== location.origin || e.request.method !== "GET") return;
  // A page opened from a notification carries a query (?go=…), and offline the saved page still opens for it.
  const saved = () => caches.match(e.request, e.request.mode === "navigate" ? { ignoreSearch: true } : undefined);
  e.respondWith(
    // Skip the browser's HTTP cache so updates arrive straight away. Only good replies are kept, so a server
    // hiccup (a 404 or 500 mid-update) can't replace a working file, and the saved copy answers instead.
    fetch(e.request, { cache: "no-cache" })
      .then(async (res) => {
        if (res.ok) {
          const copy = res.clone();
          caches.open(CACHE).then((c) => c.put(e.request, copy)).catch(() => {});
          return res;
        }
        return (await saved()) ?? res;
      })
      .catch(async (err) => (await saved()) ?? Promise.reject(err))
  );
});

// A push from the notification service carries no words (that would need encrypting),
// so fetch what's waiting from the service and show it. iPhones require every push to show something.
self.addEventListener("push", (e) => {
  e.waitUntil((async () => {
    let notes = [];
    try {
      const config = await (await caches.open(PUSH)).match("config");
      const { url, token } = await config.json();
      notes = await (await fetch(`${url}/pending?token=${encodeURIComponent(token)}`)).json();
    } catch {}
    if (!notes.length) notes = [{ title: "Opal", body: "I've got something for you.", url: "./" }];
    for (const n of notes.slice(-4)) {
      await self.registration.showNotification(n.title || "Opal", { body: n.body, tag: n.id, icon: "icons/icon-192.png", data: { url: n.url || "./" } });
    }
  })());
});

// Tapping a notification opens IMPERIAL where it points, or tells the open app to go there.
self.addEventListener("notificationclick", (e) => {
  e.notification.close();
  const url = new URL(e.notification.data?.url || "./", self.registration.scope).href;
  e.waitUntil((async () => {
    const open = await self.clients.matchAll({ type: "window", includeUncontrolled: true });
    if (open.length) {
      await open[0].focus();
      open[0].postMessage({ go: url });
      return;
    }
    await self.clients.openWindow(url);
  })());
});
