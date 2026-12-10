# median-filter

A fast median filter with a circular window, for images in the browser. It
runs as WebAssembly with SIMD on all cores, and never blocks the thread that
calls it, so it can run on the page's main thread.

It's the JavaScript build of the Rust crate
[`median-filter`](https://crates.io/crates/median-filter), which implements
Ben Weiss's
[Fast Isotropic Median Filtering](https://doi.org/10.1145/3721238.3730763)
(SIGGRAPH 2025). See the
[repository](https://github.com/RReverser/median-filter) for what the filter
does and how it works.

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
It filters the red, green and blue of `image`, each channel on its own: each
pixel's value becomes the value at `percentile` among that channel's values
in the circle of `radius` around it, within the image. 0 picks the smallest,
0.5 the median and 1 the largest. Alpha is kept, and `image` itself is left
unchanged. The radius can be up to `maxRadius` (126).

`image` can be an `ImageData`, an `ImageBitmap`, a canvas, an `<img>`, a
`Blob`, or anything else `createImageBitmap` takes.

The output is drawn into `canvas`, an `HTMLCanvasElement` or
`OffscreenCanvas`, which is resized to the image. Each run of rows is drawn,
top to bottom, as soon as it's final, so a canvas on the page shows the
output as it's filtered. The promise resolves once all of it is drawn.

To stop the filter, such as when the settings change, pass an
`AbortSignal`: the promise then rejects with its reason as soon as the
filter has stopped.

### Requirements

The filter's threads share memory, so the page has to be
[cross-origin isolated](https://web.dev/articles/coop-coep), meaning served
with

```http
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

The module starts its thread pool with top-level `await` when it's imported,
with a thread for each of `navigator.hardwareConcurrency`.

It imports [`wasm-feature-detect`](https://www.npmjs.com/package/wasm-feature-detect)
by its bare name, which bundlers resolve. A page that loads the module
without a bundler maps the name with an import map:

```html
<script type="importmap">
  { "imports": { "wasm-feature-detect": "https://unpkg.com/wasm-feature-detect@1.10.1/dist/esm/index.js" } }
</script>
```

## Backends

The package holds two builds of the filter: one with
[relaxed SIMD](https://github.com/WebAssembly/relaxed-simd), and one with
fixed-width SIMD alone, for engines without relaxed SIMD, which reject a
module that uses it. It loads whichever the engine supports.
`relaxedSimd` says which one it loaded.

The filter reads the image a strip of rows at a time, straight into its own
memory, the fastest way this browser has:

- An `ImageData` is copied a strip at a time.
- A `Blob` is decoded with `ImageDecoder`, where the browser has it and
  supports the image's type, and converted to RGBA a strip at a time.
- Any other image, and a `Blob` that `ImageDecoder` can't decode, becomes an
  `ImageBitmap`. That is uploaded to a WebGL 2 texture and read back a strip
  at a time, where WebGL 2 renders in hardware. In software, as on a machine
  without a GPU, a canvas is faster: the bitmap is drawn into one, which is
  read a strip at a time.

It draws the rows into a canvas without a context yet the way it reads
bitmaps. Through WebGL 2, it uploads each run of rows straight from its
memory into a texture, and draws that. Through a 2D context, it puts each run
in as `ImageData`, which can't view shared memory, so the run is copied out
first. A canvas that already has one of those contexts is drawn into through
it, and one with any other context is rejected. A WebGL 2 context the canvas
already has is used as it is, so it should keep its drawing buffer
(`preserveDrawingBuffer: true`), or it may show only the last rows. A canvas
already of the image's size keeps what it shows until the new rows are drawn
over it.

Each way of reading is also exported on its own, with the same signature as
the default export:

- `percentileFilterImageData`: an `ImageData`, copied a strip at a time.
- `percentileFilterCanvas`: any image, drawn into a canvas that's read a
  strip at a time.
- `percentileFilterWebGl`: any image, read through WebGL, or `undefined`
  where WebGL 2 is unavailable or renders in software.
- `percentileFilterDecoder`: a `Blob`, decoded with `ImageDecoder`, or
  `undefined` where the browser doesn't have it.

## Performance

The Rust crate's benchmarks, built for WebAssembly with relaxed SIMD and
threads, and run in headless Chrome 158 on a 4-core 2.10 GHz Intel Xeon with
AVX-512, on `rincon.png` (2240×2240). The paper's
[C++ code](https://github.com/google/fast-isotropic-median-filter), which
takes radii up to 100, is built with [Emscripten](https://emscripten.org),
which translates its AVX2 intrinsics to WebAssembly SIMD:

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
