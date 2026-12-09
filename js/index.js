// A circular-window percentile filter for images, the median by default.
// It runs on a thread pool, which this module starts, and never blocks the
// thread that calls it: it awaits the pool's work instead. The pool's
// threads share memory, so the page must be cross-origin isolated.
//
// Engines without relaxed SIMD reject a module that uses it, so the filter
// is built both with and without it; see `package.json`.
//
// The default export reads each image into the filter the fastest way this
// browser has. Each way is also exported on its own, for tests and
// benchmarks, with the same signature.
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

// Filters an image of `width` by `height`. `read(y, rows, view)` must copy
// `rows` rows of it, from row `y`, into `view`, or return a promise that
// does. Calls `onRows` with an `ImageData` of each run of finished rows, and
// stops, rejecting with its reason, once `signal` aborts.
const filterStrips = (width, height, radius, percentile, read, onRows, signal) =>
  filter.percentileFilterStrips(
    width,
    height,
    radius,
    percentile,
    read,
    (view) =>
      // Copied out of the module's memory: `ImageData` can't view shared
      // memory.
      onRows(new ImageData(new Uint8ClampedArray(view), width)),
    signal,
  );

// What a way stops with once the loop over its rows ends early.
const stop = new Error('stopped');

// Turns `way(image, radius, percentile, onRows, signal)` into the async
// generator `percentileFilter` describes. `way` must filter `image`, call
// `onRows(rows)` with each run of finished rows, and stop once `signal`
// aborts, with its reason.
const rowsOf = (way) =>
  async function* (image, radius, percentile = 0.5, { signal } = {}) {
    signal?.throwIfAborted();
    // Runs of rows not yet yielded, and a promise resolved when more arrive,
    // the filter ends or `signal` aborts.
    const runs = [];
    let more = Promise.withResolvers();
    let ended = false;
    const wake = () => more.resolve();
    signal?.addEventListener('abort', wake);
    // Aborted when the loop ends, early or not, or when `signal` aborts.
    const stopping = new AbortController();
    const filtered = way(
      image,
      radius,
      percentile,
      (rows) => {
        runs.push(rows);
        more.resolve();
      },
      signal ? AbortSignal.any([signal, stopping.signal]) : stopping.signal,
    );
    filtered
      .finally(() => {
        ended = true;
        more.resolve();
      })
      .catch(() => {});
    try {
      for (;;) {
        await more.promise;
        signal?.throwIfAborted();
        more = Promise.withResolvers();
        while (runs.length) {
          yield runs.shift();
          signal?.throwIfAborted();
        }
        if (ended) return await filtered;
      }
    } finally {
      signal?.removeEventListener('abort', wake);
      stopping.abort(stop);
      await filtered.catch((error) => {
        if (error !== stop && !(signal?.aborted && error === signal.reason)) throw error;
      });
    }
  };

// Makes a bitmap of `image`, filters it with `way`, then closes it. Its
// colours aren't premultiplied by alpha, as WebGL uploads them as they are.
const withBitmap = (way) => async (image, radius, percentile, onRows, signal) => {
  const bitmap = await createImageBitmap(image, { premultiplyAlpha: 'none' });
  try {
    return await way(bitmap, radius, percentile, onRows, signal);
  } finally {
    bitmap.close();
  }
};

// Copies each strip of an `ImageData` straight into the filter's memory.
const filterImageData = ({ width, height, data }, radius, percentile, onRows, signal) => {
  const rowLen = width * 4;
  return filterStrips(
    width,
    height,
    radius,
    percentile,
    (y, rows, view) => view.set(data.subarray(y * rowLen, (y + rows) * rowLen)),
    onRows,
    signal,
  );
};

// Draws a bitmap into a canvas, and reads that a strip of rows at a time.
const filterCanvas = withBitmap((bitmap, radius, percentile, onRows, signal) => {
  const { width, height } = bitmap;
  const context = new OffscreenCanvas(width, height).getContext('2d', { willReadFrequently: true });
  context.drawImage(bitmap, 0, 0);
  return filterStrips(
    width,
    height,
    radius,
    percentile,
    (y, rows, view) => view.set(context.getImageData(0, y, width, rows).data),
    onRows,
    signal,
  );
});

// A WebGL 2 context, made once, with a texture attached to its read
// framebuffer. Bitmaps are uploaded to the texture, and read from it a strip
// of rows at a time straight into the filter's memory. `undefined` if WebGL 2
// is unavailable, or renders in software, which is slower than a canvas.
const gl = (() => {
  const gl = new OffscreenCanvas(1, 1).getContext('webgl2', {
    antialias: false,
    depth: false,
    stencil: false,
    // Refuses software rendering, where the browser knows of it.
    failIfMajorPerformanceCaveat: true,
  });
  if (!gl) return;
  // Software rasterizers the browser doesn't flag, such as Chrome's
  // SwiftShader. Firefox deprecates the extension, and names the renderer
  // in `RENDERER` instead.
  const info = gl.getExtension('WEBGL_debug_renderer_info');
  const renderer = gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER);
  if (/SwiftShader|llvmpipe|softpipe|Microsoft Basic Render Driver/.test(renderer)) return;
  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.bindFramebuffer(gl.READ_FRAMEBUFFER, gl.createFramebuffer());
  gl.framebufferTexture2D(gl.READ_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
  return gl;
})();

// Uploads a bitmap to `gl`'s texture, and reads that a strip of rows at a
// time: the texture's row `y` is the bitmap's row `y`. Calls share the
// texture, so each waits for the previous one to finish. Once the context is
// lost, it reads from a canvas instead.
let webGlCall = Promise.resolve();
const filterWebGl = (image, radius, percentile, onRows, signal) => {
  const call = webGlCall.then(() =>
    (gl.isContextLost()
      ? filterCanvas
      : withBitmap(async (bitmap) => {
          const { width, height } = bitmap;
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, bitmap);
          try {
            await filterStrips(
              width,
              height,
              radius,
              percentile,
              (y, rows, view) => gl.readPixels(0, y, width, rows, gl.RGBA, gl.UNSIGNED_BYTE, view),
              onRows,
              signal,
            );
          } finally {
            // Frees the texture's memory.
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
          }
        }))(image, radius, percentile, onRows, signal),
  );
  webGlCall = call.catch(() => {});
  return call;
};

// Decodes an encoded image with `ImageDecoder`, without premultiplying its
// colours, and converts it to RGBA a strip of rows at a time, straight into
// the filter's memory.
const filterDecoder = async (blob, radius, percentile, onRows, signal) => {
  const decoder = new ImageDecoder({ data: blob.stream(), type: blob.type, premultiplyAlpha: 'none' });
  try {
    const { image } = await decoder.decode();
    try {
      const { x, y: top, width, height } = image.visibleRect;
      // Rows of the image's width, without padding.
      const layout = [{ offset: 0, stride: width * 4 }];
      await filterStrips(
        width,
        height,
        radius,
        percentile,
        (y, rows, view) =>
          image.copyTo(view, { rect: { x, y: top + y, width, height: rows }, layout, format: 'RGBA' }),
        onRows,
        signal,
      );
    } finally {
      image.close();
    }
  } finally {
    decoder.close();
  }
};

// The fastest ways this browser has to filter a bitmap and an encoded image,
// chosen once. Whether `ImageDecoder` supports a type is asked the first
// time that type comes up, and remembered.
const filterBitmap = gl ? filterWebGl : filterCanvas;
const decodable = new Map();
const filterBlob = globalThis.ImageDecoder
  ? async (blob, ...args) => {
      if (!decodable.has(blob.type)) decodable.set(blob.type, ImageDecoder.isTypeSupported(blob.type));
      return (await decodable.get(blob.type)) ? filterDecoder(blob, ...args) : filterBitmap(blob, ...args);
    }
  : filterBitmap;

/**
 * Filters the red, green and blue of `image`, each channel on its own: each
 * pixel's value becomes the value at `percentile` among that channel's values
 * in the circle of `radius` around it, within the image. 0 picks the
 * smallest, 0.5 the median and 1 the largest. Alpha is kept, and `image`
 * itself is left unchanged.
 *
 * `image` is an `ImageData`, or anything else `createImageBitmap` takes, such
 * as an `ImageBitmap`, a canvas, an `<img>` or a `Blob`. The filter reads it
 * a strip of rows at a time: it decodes a `Blob` with `ImageDecoder` where it
 * can, reads other bitmaps through WebGL where that renders in hardware, and
 * otherwise reads them from a canvas.
 *
 * Yields the output's rows, top to bottom, as soon as they're final: each run
 * of rows is an `ImageData` of its own, to put into a canvas, say. The whole
 * output is never held in memory, except wherever the caller puts it.
 * Breaking out of the loop stops the filter, and waits until it has
 * stopped.
 *
 * Once `signal` aborts, the loop throws its reason, as soon as the filter
 * has stopped: at once, or after reading the strip it's reading.
 *
 * @type {(image: ImageData | ImageBitmapSource, radius: number, percentile?: number, options?: { signal?: AbortSignal }) => AsyncGenerator<ImageData, void, void>}
 */
export default rowsOf((image, ...args) =>
  (image instanceof ImageData ? filterImageData : image instanceof Blob ? filterBlob : filterBitmap)(image, ...args),
);

/** `percentileFilter` of an `ImageData`, whose strips are copied straight into the filter's memory. */
export const percentileFilterImageData = rowsOf(filterImageData);
/** `percentileFilter` of a bitmap, drawn into a canvas that's read a strip of rows at a time. */
export const percentileFilterCanvas = rowsOf(filterCanvas);
/** `percentileFilter` of a bitmap through WebGL, or `undefined` if WebGL 2 is unavailable or draws in software. */
export const percentileFilterWebGl = gl ? rowsOf(filterWebGl) : undefined;
/** `percentileFilter` of a `Blob` decoded with `ImageDecoder`, or `undefined` if it's unavailable. */
export const percentileFilterDecoder = globalThis.ImageDecoder ? rowsOf(filterDecoder) : undefined;
