// A circular-window percentile filter for images, the median by default.
// It runs on a thread pool, which this module starts, and never blocks the
// thread that calls it: it awaits the pool's work instead. The pool's
// threads share memory, so the page must be cross-origin isolated.
//
// Not every engine has relaxed SIMD, and one that doesn't rejects a module
// that uses it, so the filter is built both with and without it; see
// `package.json`.
import * as detect from 'wasm-feature-detect';

const relaxed = await detect.relaxedSimd();
const filter = relaxed
  ? await import('../pkg-relaxed/median_filter.js')
  : await import('../pkg/median_filter.js');
await filter.default();
await filter.initThreadPool(navigator.hardwareConcurrency);

/** The largest radius `percentileFilter` accepts. */
export const maxRadius = filter.maxRadius();
/** Whether the build in use has relaxed SIMD, which this engine supports. */
export const relaxedSimd = relaxed;

// Filters a bitmap of `image` with `filterBitmap`, then closes it. Not
// premultiplied, as WebGL takes its colours as they are.
const withBitmap = (filterBitmap) => async (image, radius, percentile = 0.5) => {
  const bitmap = await createImageBitmap(image, { premultiplyAlpha: 'none' });
  try {
    return await filterBitmap(bitmap, radius, percentile);
  } finally {
    bitmap.close();
  }
};

/**
 * `percentileFilter` of an `ImageData`, a strip of rows at a time: each strip
 * is copied straight into the filter's memory, and the rows it finishes
 * straight out of it into the new `ImageData`.
 *
 * @param {ImageData} imageData
 * @param {number} radius
 * @param {number} [percentile]
 * @returns {Promise<ImageData>}
 */
export const percentileFilterImageData = async ({ width, height, data, colorSpace }, radius, percentile = 0.5) => {
  const rowLen = width * 4;
  const output = new Uint8ClampedArray(data.length);
  await filter.percentileFilterStrips(
    width,
    height,
    radius,
    percentile,
    (y, rows, view) => view.set(data.subarray(y * rowLen, (y + rows) * rowLen)),
    (y, rows, view) => output.set(view, y * rowLen),
  );
  return new ImageData(output, width, height, { colorSpace });
};

/**
 * `percentileFilter` of anything `createImageBitmap` takes, drawn into a
 * canvas that's read a strip of rows at a time.
 *
 * @param {ImageBitmapSource} image
 * @param {number} radius
 * @param {number} [percentile]
 * @returns {Promise<ImageBitmap>}
 */
export const percentileFilterCanvas = withBitmap(async (bitmap, radius, percentile) => {
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  canvas.getContext('2d', { willReadFrequently: true }).drawImage(bitmap, 0, 0);
  await filter.percentileFilterCanvas(canvas, radius, percentile);
  return canvas.transferToImageBitmap();
});

// A WebGL context that draws in hardware, if there is one, made once, and
// the last call through it, which the next waits for, as they share its
// state.
let webGl = filter.WebGl.create();
let webGlCall = Promise.resolve();
const filterWebGl = withBitmap((bitmap, radius, percentile) => webGl.filter(bitmap, radius, percentile));

/**
 * `percentileFilter` of anything `createImageBitmap` takes, uploaded to a
 * WebGL texture that's read a strip of rows at a time, or `undefined` if
 * WebGL 2 is unavailable or draws in software. Once the context is lost, it
 * reads from a canvas, as `percentileFilterCanvas` does.
 *
 * @type {((image: ImageBitmapSource, radius: number, percentile?: number) => Promise<ImageBitmap>) | undefined}
 */
export const percentileFilterWebGl = webGl
  ? (image, radius, percentile = 0.5) => {
      const call = webGlCall.then(async () => {
        const output = webGl && (await filterWebGl(image, radius, percentile));
        if (output) return output;
        webGl?.free();
        webGl = undefined;
        return percentileFilterCanvas(image, radius, percentile);
      });
      webGlCall = call.catch(() => {});
      return call;
    }
  : undefined;

/**
 * `percentileFilter` of an encoded image, decoded with `ImageDecoder` without
 * premultiplying its colours, and read a strip of rows at a time, or
 * `undefined` if `ImageDecoder` is unavailable. Rejects if it can't decode
 * `blob`'s type.
 *
 * @type {((blob: Blob, radius: number, percentile?: number) => Promise<ImageBitmap>) | undefined}
 */
export const percentileFilterDecoder = globalThis.ImageDecoder
  ? async (blob, radius, percentile = 0.5) => {
      const decoder = new ImageDecoder({ data: blob.stream(), type: blob.type, premultiplyAlpha: 'none' });
      try {
        const { image } = await decoder.decode();
        try {
          return await filter.percentileFilterFrame(image, radius, percentile);
        } finally {
          image.close();
        }
      } finally {
        decoder.close();
      }
    }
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
 * `ImageBitmap`, a canvas, an `<img>` or a `Blob`. Either way, the filter
 * reads the image a strip of rows at a time and writes back the rows it
 * filters, rather than copy the whole image in and out. It reads a bitmap
 * through WebGL where that draws in hardware, or else from a canvas, and
 * decodes a `Blob` with `ImageDecoder` where it can.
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
