// A circular-window percentile filter, the median by default, for images,
// run on a Web Worker. The page must be cross-origin isolated, as the
// filter's threads share memory.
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
// The worker asks for a strip to `read`, gives back rows to `write`, or ends
// a call with its output or error.
worker.onmessage = ({ data: { id, read, write, output, error } }) => {
  const call = pending.get(id);
  if (read) {
    call.read(...read);
    worker.postMessage({ id, read: true });
  } else if (write) {
    call.write(...write);
  } else {
    pending.delete(id);
    if (error === undefined) call.resolve(output);
    else call.reject(error);
  }
};

// Has the worker filter `image` its `method`'s way, taking `transfer`, and
// resolves to the output. `strips` handles the strips the worker asks for
// and the rows it gives back, if it does.
const call = (method, image, radius, percentile, transfer = [], strips = {}) => {
  const id = nextId++;
  const result = Promise.withResolvers();
  pending.set(id, { ...result, ...strips });
  worker.postMessage({ id, method, image, radius, percentile }, transfer);
  return result.promise;
};

// Has the worker filter a bitmap of `image`, which it takes, leaving `image`
// to the caller, its `method`'s way. Not premultiplied, as WebGL takes its
// colours as they are.
const callWithBitmap = async (method, image, radius, percentile) => {
  const bitmap = await createImageBitmap(image, { premultiplyAlpha: 'none' });
  return call(method, bitmap, radius, percentile, [bitmap]);
};

/**
 * `percentileFilter` of an `ImageData`, a strip of rows at a time: the worker
 * asks for each strip, which is copied straight into its memory, and gives
 * back the rows each finishes, which are copied into the new `ImageData`.
 *
 * @param {ImageData} imageData
 * @param {number} radius
 * @param {number} [percentile]
 * @returns {Promise<ImageData>}
 */
export const percentileFilterImageData = async ({ width, height, data, colorSpace }, radius, percentile = 0.5) => {
  const rowLen = width * 4;
  const output = new Uint8ClampedArray(data.length);
  await call('imageData', { width, height }, radius, percentile, [], {
    read: (y, rows, view) => view.set(data.subarray(y * rowLen, (y + rows) * rowLen)),
    write: (y, rows) => output.set(rows, y * rowLen),
  });
  return new ImageData(output, width, height, { colorSpace });
};

/**
 * `percentileFilter` of anything `createImageBitmap` takes, which the worker
 * draws into a canvas and reads a strip of rows at a time.
 *
 * @param {ImageBitmapSource} image
 * @param {number} radius
 * @param {number} [percentile]
 * @returns {Promise<ImageBitmap>}
 */
export const percentileFilterCanvas = (image, radius, percentile = 0.5) =>
  callWithBitmap('canvas', image, radius, percentile);

/**
 * `percentileFilter` of anything `createImageBitmap` takes, which the worker
 * uploads to a WebGL texture and reads a strip of rows at a time, or
 * `undefined` if WebGL 2 is unavailable or draws in software.
 *
 * @type {((image: ImageBitmapSource, radius: number, percentile?: number) => Promise<ImageBitmap>) | undefined}
 */
export const percentileFilterWebGl = ready.webgl
  ? (image, radius, percentile = 0.5) => callWithBitmap('webgl', image, radius, percentile)
  : undefined;

/**
 * `percentileFilter` of an encoded image, which the worker decodes with
 * `ImageDecoder` and reads a strip of rows at a time, or `undefined` if
 * `ImageDecoder` is unavailable. Rejects if it can't decode `blob`'s type.
 *
 * @type {((blob: Blob, radius: number, percentile?: number) => Promise<ImageBitmap>) | undefined}
 */
export const percentileFilterDecoder = ready.decoder
  ? (blob, radius, percentile = 0.5) => call('decoder', blob, radius, percentile)
  : undefined;

// The fastest ways this browser has to filter a bitmap and an encoded image,
// chosen once. Whether `ImageDecoder` decodes a type is asked the first time
// it's met.
const filterBitmap = percentileFilterWebGl ?? percentileFilterCanvas;
const decodable = new Map();
const filterBlob = percentileFilterDecoder
  ? async (blob, radius, percentile) => {
      if (!decodable.has(blob.type)) decodable.set(blob.type, ImageDecoder.isTypeSupported(blob.type));
      return (await decodable.get(blob.type))
        ? percentileFilterDecoder(blob, radius, percentile)
        : filterBitmap(blob, radius, percentile);
    }
  : filterBitmap;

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
 * about half the memory: the worker reads them a strip of rows at a time,
 * and writes the rows it filters back, rather than copy the whole image in
 * and out. It reads them through WebGL where that draws in hardware, or else
 * from a canvas, and decodes a `Blob` with `ImageDecoder` where it can.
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
export default function percentileFilter(image, radius, percentile = 0.5) {
  if (image instanceof ImageData) return percentileFilterImageData(image, radius, percentile);
  if (image instanceof Blob) return filterBlob(image, radius, percentile);
  return filterBitmap(image, radius, percentile);
}
