// Runs the filter off the page's main thread, where Rayon's threads can
// block while they wait for each other, which a main thread may not.
import init, * as filter from '../pkg/median_filter.js';

await init();
await filter.initThreadPool(navigator.hardwareConcurrency);

self.onmessage = ({ data: { id, image, radius } }) => {
  try {
    const output = filter.medianFilter(image, radius);
    self.postMessage({ id, output }, [output.data.buffer]);
  } catch (error) {
    self.postMessage({ id, error });
  }
};
self.postMessage('ready');
