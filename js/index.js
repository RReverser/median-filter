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
  ? await import('./pkg-relaxed/median_filter_js.js')
  : await import('./pkg/median_filter_js.js');
await filter.default();
await filter.initThreadPool(navigator.hardwareConcurrency);

/** The largest radius `percentileFilter` accepts. */
export const maxRadius = filter.maxRadius();
/** Whether the build in use has relaxed SIMD, which this engine supports. */
export const relaxedSimd = relaxed;

// Sizes `canvas` to the image. Setting a canvas's size clears it even when
// the size is the same, so one already of the size is left as it is, and
// keeps what it shows until the new rows are drawn over it.
const resize = (canvas, width, height) => {
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
};

// A program, made once for each WebGL 2 context, that draws a triangle
// covering the canvas, each pixel of it the texel of the run's texture at its
// column, and at its row from the top less `top`, the run's first row.
// Drawing with it, rather than copying the texture with `blitFramebuffer`,
// works into a drawing buffer of any kind, including the multisampled one of
// a context with `antialias`, which a copy can't go into.
const programs = new WeakMap();
const programOf = (gl) => {
  let program = programs.get(gl);
  if (program) return program;
  program = gl.createProgram();
  const shader = (type, source) => {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
    gl.deleteShader(shader);
  };
  shader(
    gl.VERTEX_SHADER,
    `#version 300 es
    void main() {
      gl_Position = vec4(float(gl_VertexID & 1) * 4.0 - 1.0, float(gl_VertexID >> 1) * 4.0 - 1.0, 0, 1);
    }`,
  );
  shader(
    gl.FRAGMENT_SHADER,
    `#version 300 es
    precision highp float;
    uniform highp sampler2D rows;
    // The canvas's height, less one, less the run's first row.
    uniform int top;
    out vec4 color;
    void main() {
      ivec2 at = ivec2(gl_FragCoord.xy);
      color = texelFetch(rows, ivec2(at.x, top - at.y), 0);
    }`,
  );
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
  programs.set(gl, program);
  return program;
};

// Draws runs of finished rows into a WebGL 2 context's canvas. WebGL can't
// upload pixels into the canvas's drawing buffer itself, so each run is
// uploaded straight from a view of the module's memory into a texture that
// holds the most rows a run can have, then drawn into the run's rows of the
// canvas, whose drawing buffer keeps the rows drawn before. WebGL's rows go
// bottom to top, so the drawing flips them. The context may be the caller's,
// so each run sets the state it uses, other than what it binds to its own
// vertex array, which it leaves as it was.
const webGlOutput = (canvas, gl) => (width, height, maxRows) => {
  resize(canvas, width, height);
  const program = programOf(gl);
  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, width, maxRows);
  // No attributes: the vertex shader places the triangle by its vertices'
  // indices.
  const vertices = gl.createVertexArray();
  const top = gl.getUniformLocation(program, 'top');
  let y = 0;
  return {
    write(view) {
      const rows = view.length / (width * 4);
      gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
      gl.pixelStorei(gl.UNPACK_ROW_LENGTH, 0);
      gl.pixelStorei(gl.UNPACK_SKIP_ROWS, 0);
      gl.pixelStorei(gl.UNPACK_SKIP_PIXELS, 0);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, rows, gl.RGBA, gl.UNSIGNED_BYTE, view);
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
      gl.useProgram(program);
      gl.uniform1i(top, height - 1 - y);
      gl.bindVertexArray(vertices);
      gl.viewport(0, 0, width, height);
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(0, height - y - rows, width, rows);
      gl.disable(gl.BLEND);
      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.STENCIL_TEST);
      gl.disable(gl.RASTERIZER_DISCARD);
      gl.disable(gl.SAMPLE_ALPHA_TO_COVERAGE);
      gl.disable(gl.SAMPLE_COVERAGE);
      gl.colorMask(true, true, true, true);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      y += rows;
    },
    close() {
      gl.deleteVertexArray(vertices);
      gl.deleteTexture(texture);
    },
  };
};

// Puts runs of finished rows into a 2D context's canvas, through `ImageData`,
// which can't view shared memory, so each run is copied out of the module's
// memory first.
const output2d = (canvas, context) => (width, height) => {
  resize(canvas, width, height);
  let y = 0;
  return {
    write(view) {
      const rows = new ImageData(new Uint8ClampedArray(view), width);
      const at = y;
      // Put once the filter has gone on to its next strip, so that it reads
      // that, and the threads filter it, meanwhile.
      queueMicrotask(() => context.putImageData(rows, 0, at));
      y += rows.height;
    },
    close() {},
  };
};

// Where the output of a filter of `canvas` goes: a function of the image's
// size, and the most rows a run can have, that sizes the canvas and returns a
// `write(view)` of each run of finished rows, and `close()`. A canvas without
// a context yet gets WebGL 2 where it renders in hardware, and 2D otherwise.
// A canvas with a context is drawn into through that.
const outputOf = (canvas) => {
  const webGl = () => {
    const context = canvas.getContext('webgl2', {
      antialias: false,
      depth: false,
      stencil: false,
      // The filter's colours aren't premultiplied by alpha.
      premultipliedAlpha: false,
      // Keeps the rows drawn before each run's.
      preserveDrawingBuffer: true,
    });
    return context && webGlOutput(canvas, context);
  };
  const flat = () => {
    const context = canvas.getContext('2d');
    return context && output2d(canvas, context);
  };
  const output = fastWebGl ? webGl() ?? flat() : flat() ?? webGl();
  if (!output) throw new TypeError('the canvas has a context other than WebGL 2 or 2D');
  return output;
};

// Filters an image of `width` by `height`. `read(y, rows, view)` must copy
// `rows` rows of it, from row `y`, into `view`, or return a promise that
// does. Writes each run of finished rows to `output`, and stops, rejecting
// with its reason, once `signal` aborts.
const filterStrips = async (width, height, radius, percentile, read, output, signal) => {
  // An image without pixels has nothing to write, and WebGL can't make an
  // empty texture.
  if (!width || !height) return;
  let target;
  try {
    await filter.percentileFilterStrips(
      width,
      height,
      radius,
      percentile,
      read,
      (maxRows) => {
        target = output(width, height, maxRows);
        return (view) => target.write(view);
      },
      signal,
    );
  } finally {
    target?.close();
  }
};

// Turns `way(image, radius, percentile, output, signal)` into the function
// `percentileFilter` describes.
const into = (way) =>
  async (image, canvas, radius, { percentile = 0.5, signal } = {}) => {
    signal?.throwIfAborted();
    return way(image, radius, percentile, outputOf(canvas), signal);
  };

// Makes a bitmap of `image`, filters it with `way`, then closes it.
const withBitmap = (way) => async (image, radius, percentile, output, signal) => {
  const bitmap = await createImageBitmap(image);
  try {
    return await way(bitmap, radius, percentile, output, signal);
  } finally {
    bitmap.close();
  }
};

// Copies each strip of an `ImageData` straight into the filter's memory.
const filterImageData = ({ width, height, data }, radius, percentile, output, signal) => {
  const rowLen = width * 4;
  return filterStrips(
    width,
    height,
    radius,
    percentile,
    (y, rows, view) => view.set(data.subarray(y * rowLen, (y + rows) * rowLen)),
    output,
    signal,
  );
};

// The size `drawImage` draws `image` at, for an image it can draw now, or
// `undefined` for anything else: a `Blob`, which has to be decoded, an SVG
// `<image>`, whose size depends on its own, or an `<img>` or `<video>` that
// has no picture yet, for `createImageBitmap` to reject as it does.
const drawnSize = (image) => {
  if (image instanceof ImageBitmap || image instanceof OffscreenCanvas) return image;
  if (globalThis.HTMLCanvasElement && image instanceof HTMLCanvasElement) return image;
  if (globalThis.HTMLImageElement && image instanceof HTMLImageElement)
    return image.complete && image.naturalWidth ? { width: image.naturalWidth, height: image.naturalHeight } : undefined;
  if (globalThis.HTMLVideoElement && image instanceof HTMLVideoElement)
    return image.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA
      ? { width: image.videoWidth, height: image.videoHeight }
      : undefined;
  if (globalThis.VideoFrame && image instanceof VideoFrame) return { width: image.displayWidth, height: image.displayHeight };
};

// A canvas, made once, that each strip of every image is drawn into and read
// back from in turn. It grows to the widest image and the tallest strip, and
// never shrinks. Each read draws and reads within one call, so filters running
// at once never see each other's strips.
const strip = new OffscreenCanvas(1, 1).getContext('2d', { willReadFrequently: true });

// Draws `image`, of `width` by `height`, a strip of rows at a time into
// `strip`, and reads each strip back: the filter starts on the first strip
// without waiting for the whole image to be drawn, and no canvas of the
// whole image is made. Reading through WebGL instead is slower even where
// WebGL renders in hardware: in Chrome, `readPixels` blocks the thread longer
// than `getImageData` does, and the filter waits for each strip.
const filterDrawn = (image, { width, height }, radius, percentile, output, signal) =>
  filterStrips(
    width,
    height,
    radius,
    percentile,
    (y, rows, view) => {
      const { canvas } = strip;
      if (canvas.width < width) canvas.width = width;
      if (canvas.height < rows) canvas.height = rows;
      // Replaces what the canvas held, rather than blending over it, as
      // translucent pixels would. Resizing the canvas resets the setting.
      strip.globalCompositeOperation = 'copy';
      strip.drawImage(image, 0, y, width, rows, 0, 0, width, rows);
      view.set(strip.getImageData(0, 0, width, rows).data);
    },
    output,
    signal,
  );

// Draws an image into a canvas straight, or through a bitmap of it where it
// can't be drawn as it is, and reads the canvas.
const filterCanvas = (image, radius, percentile, output, signal) => {
  const size = drawnSize(image);
  if (size) return filterDrawn(image, size, radius, percentile, output, signal);
  return withBitmap((bitmap, ...args) => filterDrawn(bitmap, bitmap, ...args))(image, radius, percentile, output, signal);
};

// Whether WebGL 2 renders in hardware here, which makes it the faster way to
// draw the output, checked once with a context of its own. In software, a 2D
// context is faster.
const fastWebGl = (() => {
  const gl = new OffscreenCanvas(1, 1).getContext('webgl2', {
    // Refuses software rendering, where the browser knows of it.
    failIfMajorPerformanceCaveat: true,
  });
  if (!gl) return false;
  // Software rasterizers the browser doesn't flag, such as Chrome's
  // SwiftShader. Firefox deprecates the extension, and names the renderer
  // in `RENDERER` instead.
  const info = gl.getExtension('WEBGL_debug_renderer_info');
  const renderer = gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER);
  gl.getExtension('WEBGL_lose_context')?.loseContext();
  return !/SwiftShader|llvmpipe|softpipe|Microsoft Basic Render Driver/.test(renderer);
})();

// Converts a `VideoFrame` to RGBA a strip of rows at a time, straight into
// the filter's memory. The caller closes the frame.
const filterFrame = (frame, radius, percentile, output, signal) => {
  const { x, y: top, width, height } = frame.visibleRect;
  // Rows of the image's width, without padding.
  const layout = [{ offset: 0, stride: width * 4 }];
  return filterStrips(
    width,
    height,
    radius,
    percentile,
    (y, rows, view) => frame.copyTo(view, { rect: { x, y: top + y, width, height: rows }, layout, format: 'RGBA' }),
    output,
    signal,
  );
};

// Decodes an encoded image with `ImageDecoder`, without premultiplying its
// colours, and reads the decoded frame.
const filterDecoder = async (blob, radius, percentile, output, signal) => {
  const decoder = new ImageDecoder({ data: blob.stream(), type: blob.type, premultiplyAlpha: 'none' });
  try {
    const { image } = await decoder.decode();
    try {
      await filterFrame(image, radius, percentile, output, signal);
    } finally {
      image.close();
    }
  } finally {
    decoder.close();
  }
};

// Makes a `VideoFrame` straight of an image, which can be anything a canvas
// draws, and reads that, without making a bitmap of it or drawing it into a
// canvas first. The frame is the filter's own, even of a `VideoFrame`, so it
// closes it.
const filterVideoFrame = async (image, radius, percentile, output, signal) => {
  // A frame needs a timestamp, which nothing here reads.
  const frame = new VideoFrame(image, { timestamp: 0 });
  try {
    await filterFrame(frame, radius, percentile, output, signal);
  } finally {
    frame.close();
  }
};

// The fastest way this browser has to filter an encoded image, chosen once.
// Whether `ImageDecoder` supports a type is asked the first time that type
// comes up, and remembered.
const decodable = new Map();
const filterBlob = globalThis.ImageDecoder
  ? async (blob, ...args) => {
      if (!decodable.has(blob.type)) decodable.set(blob.type, ImageDecoder.isTypeSupported(blob.type));
      return (await decodable.get(blob.type)) ? filterDecoder(blob, ...args) : filterCanvas(blob, ...args);
    }
  : filterCanvas;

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
 * can, and reads other bitmaps from a canvas.
 *
 * Draws the output into `canvas`, an `HTMLCanvasElement` or
 * `OffscreenCanvas`, which it resizes to the image's size, top to bottom as
 * the rows become final. Through WebGL 2, it uploads each run of rows straight
 * from the filter's memory, so give it a canvas without a context, or with a
 * WebGL 2 one that preserves its drawing buffer; a canvas with a 2D context
 * gets each run through `ImageData`. Resolves once all of it is drawn.
 *
 * Once `signal` aborts, it rejects with its reason, as soon as the filter
 * has stopped: at once, or after reading the strip it's reading.
 *
 * @type {(image: ImageData | ImageBitmapSource, canvas: HTMLCanvasElement | OffscreenCanvas, radius: number, options?: { percentile?: number, signal?: AbortSignal }) => Promise<void>}
 */
export default into((image, ...args) =>
  (image instanceof ImageData ? filterImageData : image instanceof Blob ? filterBlob : filterCanvas)(image, ...args),
);

/** `percentileFilter` of an `ImageData`, whose strips are copied straight into the filter's memory. */
export const percentileFilterImageData = into(filterImageData);
/** `percentileFilter` of a bitmap, drawn into a canvas that's read a strip of rows at a time. */
export const percentileFilterCanvas = into(filterCanvas);
/** `percentileFilter` of anything a canvas draws, read through a `VideoFrame`, or `undefined` if `VideoFrame` is unavailable. */
export const percentileFilterVideoFrame = globalThis.VideoFrame ? into(filterVideoFrame) : undefined;
/** `percentileFilter` of a `Blob` decoded with `ImageDecoder`, or `undefined` if it's unavailable. */
export const percentileFilterDecoder = globalThis.ImageDecoder ? into(filterDecoder) : undefined;
