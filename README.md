# median-filter

A fast median filter with a circular window, for 8- and 16-bit images. It's
written in Rust, uses SIMD on x86-64, AArch64 and WebAssembly, and runs on
all cores, in the browser too.

A median filter replaces each pixel with the median of the pixels around it.
That smooths an image but keeps edges sharp, removes specks of noise, and
doesn't care about monotonic changes like gamma. Most fast median filters use
a square window, which leaves streaky, cross-hatched artifacts. A circular
window doesn't, but it used to be much slower.

The difference between the two types of filters can be seen in the paper example:

<img width="2038" height="738" alt="image" src="https://github.com/user-attachments/assets/0d76d602-c9a0-4e59-ac6f-5a7a925f6f72" />

This crate implements Ben Weiss's
[Fast Isotropic Median Filtering](https://doi.org/10.1145/3721238.3730763)
(SIGGRAPH 2025), which makes circular windows fast at any radius and bit
depth. Its output matches the paper's
[C++ implementation](https://github.com/google/fast-isotropic-median-filter)
pixel for pixel, and it's faster.

Many thanks to Ben Weiss, the paper's author, for helping me out and
answering my questions about the paper and implementation details.

## Usage

```rust
use median_filter::median_filter;

let mut image = image::open("photo.png")?.to_rgb8(); // or `to_luma16`, ...
median_filter(&mut image, 25)?;
image.save("filtered.png")?;
```

`median_filter` works on any [`image`](https://crates.io/crates/image)
`ImageBuffer` with 8- or 16-bit channels, such as `Luma<u8>` or `Rgba<u16>`,
with a radius of up to `MAX_RADIUS` (124). It overwrites the image, but every
window still sees the original pixels, so clone the image first if you need
it. Each channel is filtered separately, alpha is left alone, and pixels
beyond the edges count as zero. It runs on Rayon's thread pool.

`percentile_filter` also takes a percentile and picks that value of each
window instead of the median: 0.0 for the smallest, 1.0 for the largest.

SIMD code is chosen at compile time, so build with `-C target-cpu=native` or
another target CPU to use its instructions. The only check at run time is for
processors with slow `pdep`.

### Performance

Times for `dev/examples/rincon.png` (2240×2240) on a 4-core 2.30 GHz Intel
Xeon with AVX-512, on all cores and on one, compared with the paper's C++
code, built with clang for the same CPU:

```mermaid
---
config:
  themeCSS: '.line-plot-2 path, .line-plot-3 path, .legend .markers path:nth-child(n+3) { stroke-dasharray: 4 3 }'
  themeVariables:
    xyChart:
      plotColorPalette: '#257de0, #f47230, #257de0, #f47230'
---
xychart-beta
  title "All threads"
  x-axis "Radius" ["3", "5", "10", "25", "50", "100"]
  y-axis "Time (ms)" 0 --> 250
  line "median-filter, 8-bit" [31.2, 29.1, 34.7, 39.3, 55.3, 142.3]
  line "C++, 8-bit" [50.9, 47.6, 47.8, 60.4, 85.0, 187.4]
  line "median-filter, 16-bit" [36.7, 32.2, 33.4, 43.8, 62.8, 152.1]
  line "C++, 16-bit" [62.2, 53.8, 56.7, 67.1, 94.9, 226.0]
```

```mermaid
---
config:
  themeCSS: '.line-plot-2 path, .line-plot-3 path, .legend .markers path:nth-child(n+3) { stroke-dasharray: 4 3 }'
  themeVariables:
    xyChart:
      plotColorPalette: '#257de0, #f47230, #257de0, #f47230'
---
xychart-beta
  title "One thread"
  x-axis "Radius" ["3", "5", "10", "25", "50", "100"]
  y-axis "Time (ms)" 0 --> 1000
  line "median-filter, 8-bit" [114.3, 112.7, 147.2, 147.3, 197.3, 532.8]
  line "C++, 8-bit" [180.0, 158.3, 184.4, 240.5, 277.4, 660.0]
  line "median-filter, 16-bit" [145.2, 118.5, 135.2, 188.6, 218.0, 562.4]
  line "C++, 16-bit" [204.4, 201.8, 199.8, 254.9, 278.9, 898.9]
```

[ITK](https://itk.org)'s `RankImageFilter` (5.3, as Ubuntu ships it) is one
of few popular libraries that accept the same circular window. It updates a
histogram as the window moves, so it slows down as the radius grows, and it
keeps 16-bit histograms in a map. On the same machine, it takes:

| Radius |  8-bit | 16-bit | 8-bit, one thread | 16-bit, one thread |
| -----: | -----: | -----: | ----------------: | -----------------: |
|      3 | 174 ms | 2.72 s |            408 ms |             9.00 s |
|      5 | 207 ms | 3.82 s |            482 ms |             14.4 s |
|     10 | 303 ms | 7.61 s |            871 ms |             26.4 s |
|     25 | 563 ms | 20.1 s |            1.57 s |             64.7 s |
|     50 | 858 ms | 40.0 s |            3.30 s |              136 s |
|    100 | 1.82 s | 77.8 s |            5.46 s |              269 s |

### JavaScript / Wasm

Try it in the [demo](https://median.rreverser.com), on your own images too.

`js/index.js` exports `percentileFilter(imageData, radius, percentile = 0.5)`
as its default. It filters the red, green and blue of an `ImageData` on a Web
Worker with a thread pool, and keeps alpha. The threads share memory, so the
page has to be [cross-origin isolated](https://web.dev/articles/coop-coep),
meaning served with

```http
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

### Performance

The same benchmarks, built for WebAssembly with SIMD and threads and run
under Node 22 on the same machine. The C++ code is built with
[Emscripten](https://emscripten.org), which translates its AVX2 intrinsics
to WebAssembly SIMD:

```mermaid
---
config:
  themeCSS: '.line-plot-2 path, .line-plot-3 path, .legend .markers path:nth-child(n+3) { stroke-dasharray: 4 3 }'
  themeVariables:
    xyChart:
      plotColorPalette: '#257de0, #f47230, #257de0, #f47230'
---
xychart-beta
  title "All threads"
  x-axis "Radius" ["3", "5", "10", "25", "50", "100"]
  y-axis "Time (ms)" 0 --> 300
  line "median-filter, 8-bit" [55.1, 53.1, 65.4, 69.5, 94.6, 167.0]
  line "C++, 8-bit" [65.3, 60.1, 63.9, 72.8, 119.9, 213.7]
  line "median-filter, 16-bit" [62.5, 58.6, 62.3, 77.4, 97.0, 181.7]
  line "C++, 16-bit" [78.3, 86.7, 70.6, 88.7, 127.1, 279.0]
```

```mermaid
---
config:
  themeCSS: '.line-plot-2 path, .line-plot-3 path, .legend .markers path:nth-child(n+3) { stroke-dasharray: 4 3 }'
  themeVariables:
    xyChart:
      plotColorPalette: '#257de0, #f47230, #257de0, #f47230'
---
xychart-beta
  title "One thread"
  x-axis "Radius" ["3", "5", "10", "25", "50", "100"]
  y-axis "Time (ms)" 0 --> 1100
  line "median-filter, 8-bit" [211.3, 207.7, 222.8, 271.5, 424.7, 1053.1]
  line "C++, 8-bit" [206.2, 203.1, 218.1, 293.2, 403.9, 770.5]
  line "median-filter, 16-bit" [247.2, 248.0, 260.6, 286.1, 395.2, 873.9]
  line "C++, 16-bit" [260.5, 305.6, 282.5, 312.4, 486.1, 961.7]
```

## How it works

[DEVELOPMENT.md](DEVELOPMENT.md) covers the algorithm, what this crate does
differently from the C++ code, and how to test and benchmark it.

## License

Copyright 2025–2026 Ingvar Stepanyan, and 2025 Google LLC, for the reference
implementation this is derived from. Licensed under the
[Apache License, Version 2.0](LICENSE).
