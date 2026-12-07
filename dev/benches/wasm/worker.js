// Runs a filter from one of the builds in `pkg/` or `pkg-relaxed/` for
// `index.html`, as `js/worker.js` does for `js/index.js`.
const { relaxed } = await new Promise((resolve) => {
  self.addEventListener('message', ({ data }) => resolve(data), { once: true });
});
const filter = relaxed
  ? await import('../../../pkg-relaxed/median_filter.js')
  : await import('../../../pkg/median_filter.js');

await filter.default();
await filter.initThreadPool(navigator.hardwareConcurrency);

self.onmessage = ({ data: { name, image, radius } }) => {
  try {
    filter[name](image, radius, 0.5);
    self.postMessage({});
  } catch (error) {
    self.postMessage({ error });
  }
};
self.postMessage({ threads: navigator.hardwareConcurrency });
