/* PerpPulse v5.3 Safe Same-Origin Pass-Through Service Worker */
const SW_VERSION = 'perppulse-v5.3';

self.addEventListener('install', () => {
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') return;
  if (req.headers.has('range')) return;

  let url;
  try {
    url = new URL(req.url);
  } catch (_err) {
    return;
  }
  // Never intercept cross-origin CDNs/fonts (unpkg, Google Fonts) or WebSocket upgrades
  if (url.origin !== self.location.origin || url.pathname === '/ws') return;

  event.respondWith(
    fetch(req).catch(() =>
      new Response(JSON.stringify({ offline: true, error: 'Network unavailable' }), {
        status: 503,
        headers: { 'Content-Type': 'application/json' },
      })
    )
  );
});
