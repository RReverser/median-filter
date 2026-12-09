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
// a context yet gets the one the filter reads bitmaps with: WebGL 2 where it
// renders in hardware, and 2D otherwise. A canvas with a context is drawn
// into through that.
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
  const output = gl ? webGl() ?? flat() : flat() ?? webGl();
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
  async (image, canvas, radius, percentile = 0.5, { signal } = {}) => {
    signal?.throwIfAborted();
    return way(image, radius, percentile, outputOf(canvas), signal);
  };

// Makes a bitmap of `image`, filters it with `way`, then closes it. Its
// colours aren't premultiplied by alpha, as WebGL uploads them as they are.
const withBitmap = (way) => async (image, radius, percentile, output, signal) => {
  const bitmap = await createImageBitmap(image, { premultiplyAlpha: 'none' });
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

// Draws a bitmap into a canvas, and reads that a strip of rows at a time.
const filterCanvas = withBitmap((bitmap, radius, percentile, output, signal) => {
  const { width, height } = bitmap;
  const context = new OffscreenCanvas(width, height).getContext('2d', { willReadFrequently: true });
  context.drawImage(bitmap, 0, 0);
  return filterStrips(
    width,
    height,
    radius,
    percentile,
    (y, rows, view) => view.set(context.getImageData(0, y, width, rows).data),
    output,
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
const filterWebGl = (image, radius, percentile, output, signal) => {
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
              output,
              signal,
            );
          } finally {
            // Frees the texture's memory.
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
          }
        }))(image, radius, percentile, output, signal),
  );
  webGlCall = call.catch(() => {});
  return call;
};

// Decodes an encoded image with `ImageDecoder`, without premultiplying its
// colours, and converts it to RGBA a strip of rows at a time, straight into
// the filter's memory.
const filterDecoder = async (blob, radius, percentile, output, signal) => {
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
        output,
        signal,
      );
    } finally {
      image.close();
    }
  } finally {
    decoder.close();
  }
};

// The GPU filter's device, requested the first time it's needed, or
// `undefined` where the build has no WebGPU filter or the browser no WebGPU.
let gpuDevice;
const webGpu = filter.webGpuDevice && navigator.gpu;
const deviceOf = () => (gpuDevice ??= filter.webGpuDevice());

// The texture the GPU filter reads each image from, made for the first image
// of each size and kept for the next. Each call copies into it and submits
// the filter before it awaits anything, so calls never share it in flight.
let gpuSource;
const sourceOf = (device, width, height) => {
  if (gpuSource?.width !== width || gpuSource?.height !== height) {
    gpuSource?.destroy();
    gpuSource = device.createTexture({
      size: [width, height],
      format: 'rgba8unorm',
      // `RENDER_ATTACHMENT` too, as `copyExternalImageToTexture` needs.
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
  }
  return gpuSource;
};

// Each canvas's WebGPU context, configured once for the device, in the
// browser's preferred format, with colours premultiplied by alpha, as the
// filter draws them.
const gpuContexts = new WeakMap();
const gpuContextOf = (canvas, device) => {
  let context = gpuContexts.get(canvas);
  if (!context) {
    const webGpuContext = canvas.getContext('webgpu');
    if (!webGpuContext) throw new TypeError('the canvas has a context other than WebGPU');
    const format = navigator.gpu.getPreferredCanvasFormat();
    webGpuContext.configure({ device, format, alphaMode: 'premultiplied' });
    context = { context: webGpuContext, bgra: format === 'bgra8unorm' };
    gpuContexts.set(canvas, context);
  }
  return context;
};

// What `copyExternalImageToTexture` takes as it is; anything else, such as a
// `Blob`, is made a bitmap first.
const copyable = [
  'ImageBitmap',
  'ImageData',
  'HTMLImageElement',
  'HTMLVideoElement',
  'VideoFrame',
  'HTMLCanvasElement',
  'OffscreenCanvas',
].flatMap((name) => globalThis[name] ?? []);
const sizeOf = (image) =>
  image instanceof globalThis.VideoFrame
    ? [image.displayWidth, image.displayHeight]
    : image instanceof globalThis.HTMLVideoElement
      ? [image.videoWidth, image.videoHeight]
      : image instanceof globalThis.HTMLImageElement
        ? [image.naturalWidth, image.naturalHeight]
        : [image.width, image.height];

// Copies `image` into a texture, filters that on the GPU, and draws the
// result into `canvas`'s WebGPU context: the image never comes back to the
// CPU. Resolves once the GPU has drawn it.
const filterWebGpu = async (image, canvas, radius, percentile = 0.5, { signal } = {}) => {
  signal?.throwIfAborted();
  const device = await deviceOf();
  const bitmap = copyable.some((type) => image instanceof type)
    ? undefined
    : await createImageBitmap(image, { premultiplyAlpha: 'none' });
  try {
    signal?.throwIfAborted();
    const source = bitmap ?? image;
    const [width, height] = sizeOf(source);
    // An image without pixels has nothing to draw, and WebGPU can't make an
    // empty texture.
    if (!width || !height) return;
    resize(canvas, width, height);
    const { context, bgra } = gpuContextOf(canvas, device);
    const texture = sourceOf(device, width, height);
    device.queue.copyExternalImageToTexture({ source }, { texture, premultipliedAlpha: false }, [width, height]);
    filter.percentileFilterWebGpu(texture, context.getCurrentTexture(), bgra, radius, percentile);
  } finally {
    bitmap?.close();
  }
  await device.queue.onSubmittedWorkDone();
  signal?.throwIfAborted();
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
 * @type {(image: ImageData | ImageBitmapSource, canvas: HTMLCanvasElement | OffscreenCanvas, radius: number, percentile?: number, options?: { signal?: AbortSignal }) => Promise<void>}
 */
export default into((image, ...args) =>
  (image instanceof ImageData ? filterImageData : image instanceof Blob ? filterBlob : filterBitmap)(image, ...args),
);

/** `percentileFilter` of an `ImageData`, whose strips are copied straight into the filter's memory. */
export const percentileFilterImageData = into(filterImageData);
/** `percentileFilter` of a bitmap, drawn into a canvas that's read a strip of rows at a time. */
export const percentileFilterCanvas = into(filterCanvas);
/** `percentileFilter` of a bitmap through WebGL, or `undefined` if WebGL 2 is unavailable or draws in software. */
export const percentileFilterWebGl = gl ? into(filterWebGl) : undefined;
/** `percentileFilter` of a `Blob` decoded with `ImageDecoder`, or `undefined` if it's unavailable. */
export const percentileFilterDecoder = globalThis.ImageDecoder ? into(filterDecoder) : undefined;
/**
 * `percentileFilter` on the GPU through WebGPU, or `undefined` if WebGPU is
 * unavailable: the image is copied into a texture, filtered there and drawn
 * into `canvas`, which gets a WebGPU context, without coming back to the
 * CPU. Rejects if the browser has WebGPU but no adapter.
 */
export const percentileFilterWebGpu = webGpu ? filterWebGpu : undefined;
