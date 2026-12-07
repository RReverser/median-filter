// A circular-window percentile filter, the median by default, for
// `ImageData`, run on a Web Worker. The page must be
// cross-origin isolated, as the filter's threads share memory.
import * as detect from 'wasm-feature-detect';

const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
const started = Promise.withResolvers();
worker.addEventListener('message', ({ data }) => started.resolve(data), { once: true });
worker.addEventListener('error', started.reject, { once: true });
// Detected here rather than in the worker, which can't use the page's import
// map to find `wasm-feature-detect`.
detect.relaxedSimd().then((relaxed) => worker.postMessage({ relaxed }), started.reject);
const ready = await started.promise;

/** The largest radius `percentileFilter` accepts. */
export const { maxRadius } = ready;
/** Whether the build in use has relaxed SIMD, which this engine supports. */
export const { relaxed: relaxedSimd } = ready;

const pending = new Map();
let nextId = 0;
worker.onmessage = ({ data: { id, output, error } }) => {
  const { resolve, reject } = pending.get(id);
  pending.delete(id);
  if (error === undefined) resolve(output);
  else reject(error);
};

/**
 * Replaces the red, green and blue of each pixel of `imageData`, each on its
 * own, with the value at `percentile` of that channel's values in the circle
 * of `radius` around it, with zeros beyond the edges: 0 for the smallest, 0.5
 * for the median and 1 for the largest. Keeps alpha. Resolves to a new
 * `ImageData`; `imageData` is left as it was.
 *
 * @param {ImageData} imageData
 * @param {number} radius
 * @param {number} [percentile]
 * @returns {Promise<ImageData>}
 */
export default function percentileFilter(imageData, radius, percentile = 0.5) {
  const id = nextId++;
  const result = Promise.withResolvers();
  pending.set(id, result);
  worker.postMessage({ id, imageData, radius, percentile });
  return result.promise;
}
