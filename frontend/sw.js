/* PerpPulse v3.7 Minimal Network-First Service Worker (Enables Android/iOS PWA Install without caching stale market data) */
const SW_VERSION = 'perppulse-v3.7';

self.addEventListener('install', (event) => {
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener('fetch', (event) => {
  // Strictly pass through all requests to live network so prices, signals, and WebSockets are never stale.
  if (event.request.method !== 'GET') return;
  event.respondWith(fetch(event.request));
});
