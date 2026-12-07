// Runs the filter off the page's main thread, where Rayon's threads can
// block while they wait for each other, which a main thread may not.
//
// The first message says whether the engine has relaxed SIMD. Not every
// engine does, and one that doesn't rejects a module that uses it, so the
// filter is built both with and without it; see `package.json`.
const { relaxed } = await new Promise((resolve) => {
  self.addEventListener('message', ({ data }) => resolve(data), { once: true });
});
const filter = relaxed
  ? await import('../pkg-relaxed/median_filter.js')
  : await import('../pkg/median_filter.js');

await filter.default();
await filter.initThreadPool(navigator.hardwareConcurrency);

self.onmessage = ({ data: { id, imageData, radius, percentile } }) => {
  try {
    const output = filter.percentileFilter(imageData, radius, percentile);
    self.postMessage({ id, output }, [output.data.buffer]);
  } catch (error) {
    self.postMessage({ id, error });
  }
};
self.postMessage({ maxRadius: filter.maxRadius(), relaxed });
