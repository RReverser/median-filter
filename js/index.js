// A median filter for `ImageData`, run on a Web Worker. Builds with threads
// need the page to be cross-origin isolated.
const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
await new Promise((resolve, reject) => {
  worker.addEventListener('message', resolve, { once: true });
  worker.addEventListener('error', reject, { once: true });
});

const pending = new Map();
let nextId = 0;
worker.onmessage = ({ data: { id, output, error } }) => {
  const { resolve, reject } = pending.get(id);
  pending.delete(id);
  if (error === undefined) resolve(output);
  else reject(error);
};

/**
 * Applies a circular-window median filter of `radius` to the red, green and
 * blue of `image`, each on its own with zeros beyond the edges, and keeps its
 * alpha. Resolves to a new `ImageData`; `image` is left as it was.
 *
 * @param {ImageData} image
 * @param {number} radius
 * @returns {Promise<ImageData>}
 */
export function medianFilter(image, radius) {
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    worker.postMessage({ id, image, radius });
  });
}
