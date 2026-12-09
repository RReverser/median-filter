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
 * Filters the red, green and blue of `image`, each channel on its own: each
 * pixel's value becomes the value at `percentile` among that channel's values
 * in the circle of `radius` around it, within the image. 0 picks the
 * smallest, 0.5 the median and 1 the largest. Alpha is kept, and `image`
 * itself is left unchanged.
 *
 * Resolves to a new `ImageData` for an `ImageData`, and to a new
 * `ImageBitmap` for anything else `createImageBitmap` takes, such as an
 * `ImageBitmap`, a canvas, an `<img>` or a `Blob`. Those are faster, and need
 * about half the memory: the worker reads them from a canvas a strip of rows
 * at a time, and writes the rows it filters back, rather than copy the whole
 * image in and out.
 *
 * @overload
 * @param {ImageData} image
 * @param {number} radius
 * @param {number} [percentile]
 * @returns {Promise<ImageData>}
 *
 * @overload
 * @param {ImageBitmapSource} image
 * @param {number} radius
 * @param {number} [percentile]
 * @returns {Promise<ImageBitmap>}
 *
 * @param {ImageData | ImageBitmapSource} image
 * @param {number} radius
 * @param {number} [percentile]
 * @returns {Promise<ImageData | ImageBitmap>}
 */
export default async function percentileFilter(
  image,
  radius,
  percentile = 0.5,
  { webgl = false, decoder = false } = {},
) {
  // An `ImageData` is copied to the worker, and anything else copied to a
  // bitmap the worker takes, which leaves `image` to the caller. TEMPORARY:
  // `webgl` has the worker read and write bitmaps through WebGL, and
  // `decoder` decode a `Blob` with `ImageDecoder`, to compare.
  const [message, transfer] =
    image instanceof ImageData
      ? [{ imageData: image }, []]
      : decoder && image instanceof Blob
        ? [{ blob: image, webgl }, []]
        : // Not premultiplied, as WebGL takes its colours as they are.
          await createImageBitmap(image, { premultiplyAlpha: 'none' }).then((bitmap) => [
            { bitmap, webgl },
            [bitmap],
          ]);
  const id = nextId++;
  const result = Promise.withResolvers();
  pending.set(id, result);
  worker.postMessage({ id, radius, percentile, ...message }, transfer);
  return result.promise;
}
