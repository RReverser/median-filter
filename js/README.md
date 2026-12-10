# median-filter

A fast median filter with a circular window, for images in the browser. It
runs as WebAssembly with SIMD on all cores. It never blocks the thread that
calls it, so it can run on the page's main thread.

This is the JavaScript build of the Rust crate
[`median-filter`](https://crates.io/crates/median-filter), which implements
Ben Weiss's
[Fast Isotropic Median Filtering](https://doi.org/10.1145/3721238.3730763)
(SIGGRAPH 2025). The [repository](https://github.com/RReverser/median-filter)
explains what the filter does and how it works.

Try it in the [demo](https://median.rreverser.com), on your own images too.

## Usage

```bash
npm install median-filter
```

```js
import percentileFilter from 'median-filter';

await percentileFilter(image, canvas, 25);
```

The default export is
`percentileFilter(image, canvas, radius, { percentile = 0.5, signal } = {})`.
It filters the red, green and blue channels of `image` separately. Each
pixel's value becomes the value at `percentile` among the values of the same
channel within `radius` of it, inside the image: 0 picks the smallest, 0.5
the median and 1 the largest. Alpha stays as it is, and `image` itself
doesn't change. The radius can be up to `maxRadius` (126).

`image` can be an `ImageData`, an `ImageBitmap`, a canvas, an `<img>`, a
`Blob`, or anything else `createImageBitmap` takes.

The filter draws the output into `canvas`, an `HTMLCanvasElement` or
`OffscreenCanvas`, and resizes the canvas to the image. It draws the rows
from top to bottom as soon as they're final, so a canvas on the page shows
the output while the filter runs. The promise resolves once the whole output
is drawn.

To stop the filter, for example when the user changes the settings, pass an
`AbortSignal`. When the signal aborts, the promise rejects with its reason as
soon as the filter stops.

### Requirements

The filter's threads share memory, so the page must be
[cross-origin isolated](https://web.dev/articles/coop-coep), which means it's
served with these headers:

```http
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

Importing the module starts a thread pool with top-level `await`. The pool
has one thread per logical processor, as `navigator.hardwareConcurrency`
counts them.

The module imports
[`wasm-feature-detect`](https://www.npmjs.com/package/wasm-feature-detect) by
its bare name, which bundlers resolve. Without a bundler, the page maps the
name with an import map:

```html
<script type="importmap">
  { "imports": { "wasm-feature-detect": "https://unpkg.com/wasm-feature-detect@1.10.1/dist/esm/index.js" } }
</script>
```

## Backends

The package has two builds of the filter. One uses
[relaxed SIMD](https://github.com/WebAssembly/relaxed-simd). The other uses
only fixed-width SIMD, because engines without relaxed SIMD refuse to load a
module that uses it. The package loads the first build if the engine supports
relaxed SIMD, and the second otherwise. `relaxedSimd` tells which one it
loaded.

### Reading the image

The filter reads the image in strips of rows, each copied straight into its
own memory, in the fastest way the browser supports:

- **`ImageData`:** the filter copies each strip from the image's data.
- **`Blob`:** the filter decodes it with `ImageDecoder` and converts each
  strip to RGBA, if the browser has `ImageDecoder` and supports the image's
  type.
- **Any other image, or a `Blob` that `ImageDecoder` can't decode:** the
  filter makes an `ImageBitmap` of it. If the browser renders WebGL 2 in
  hardware, the filter uploads the bitmap to a WebGL 2 texture and reads each
  strip back from it. Otherwise, as on a machine without a GPU, it draws the
  bitmap into a canvas and reads each strip from that canvas, which is faster
  than WebGL in software.

### Drawing the output

If the canvas has no context yet, the filter creates one: WebGL 2 if the
browser renders it in hardware, and 2D otherwise.

- **WebGL 2:** the filter uploads each run of finished rows from its memory
  straight into a texture, and draws the texture.
- **2D:** the filter copies each run of rows out of its memory and puts it in
  as `ImageData`, because `ImageData` can't use shared memory.

If the canvas already has a WebGL 2 or 2D context, the filter draws through
it. With any other context, the promise rejects. A WebGL 2 context needs
`preserveDrawingBuffer: true`, or the canvas may show only the last rows.

The filter doesn't resize a canvas that already has the image's size, so the
canvas keeps showing its old content until the new rows replace it.

### Choosing a backend

The package also exports each way of reading the image as a function of its
own, with the same signature as the default export:

- `percentileFilterImageData` takes an `ImageData` and copies its strips.
- `percentileFilterCanvas` takes any image and reads it through a canvas.
- `percentileFilterWebGl` takes any image and reads it through WebGL. It's
  `undefined` if the browser has no WebGL 2 or renders it in software.
- `percentileFilterDecoder` takes a `Blob` and decodes it with
  `ImageDecoder`. It's `undefined` if the browser has no `ImageDecoder`.

## Performance

These times come from the Rust crate's benchmarks, built for WebAssembly with
relaxed SIMD and threads. They ran in headless Chrome 158 on a 4-core
2.10 GHz Intel Xeon with AVX-512, on `rincon.png` (2240×2240). The paper's
[C++ code](https://github.com/google/fast-isotropic-median-filter) takes
radii up to 100. It's built with [Emscripten](https://emscripten.org), which
translates its AVX2 intrinsics to WebAssembly SIMD.

```mermaid
---
config:
  themeCSS: '.line-plot-2 path, .line-plot-3 path, .legend .markers path:nth-child(n+3) { stroke-dasharray: 4 3 }'
  themeVariables:
    xyChart:
      plotColorPalette: '#257de0, #f47230, #257de0, #f47230'
---
xychart
  x-axis "Radius" ["1", "2", "3", "4", "5", "6", "8", "10", "13", "16", "20", "25", "32", "40", "50", "63", "79", "100", "126"]
  y-axis "Time (ms)" 0 --> 300
  line "median-filter, 8-bit" [63.0, 50.9, 49.3, 48.1, 52.4, 50.2, 52.6, 52.3, 55.5, 57.6, 61.3, 63.6, 71.8, 83.0, 89.1, 102, 114, 155, 187]
  line "C++, 8-bit" [79.0, 60.1, 59.3, 58.5, 55.9, 63.2, 61.0, 64.7, 62.2, 64.8, 70.0, 71.4, 76.9, 119, 119, 121, 141, 187]
  line "median-filter, 16-bit" [81.1, 65.7, 64.0, 59.1, 60.6, 66.2, 61.8, 59.5, 61.2, 62.5, 64.7, 71.8, 76.9, 83.1, 86.8, 110, 113, 160, 215]
  line "C++, 16-bit" [98.5, 79.5, 77.7, 72.5, 76.2, 80.5, 72.3, 83.9, 77.5, 74.6, 76.7, 79.1, 88.0, 125, 128, 138, 153, 260]
```

## License

Copyright 2025–2026 Ingvar Stepanyan, and 2025 Google LLC, for the reference
implementation this is derived from. Licensed under the
[Apache License, Version 2.0](https://github.com/RReverser/median-filter/blob/main/LICENSE).
