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
with a radius of up to `MAX_RADIUS` (126). It overwrites the image, but every
window still sees the original pixels, so clone the image first if you need
it. Each channel is filtered separately, alpha is left alone, and pixels
beyond the edges count as zero. It runs on Rayon's thread pool.

`MedianFilter` does the rest. It can pick another percentile of each window
instead of the median, from 0.0 for the smallest to 1.0 for the largest, and
with `Edges::Clip`, each window holds only the image's own pixels instead of
zeros beyond its edges:

```rust
use median_filter::{Edges, MedianFilter};

let filter = MedianFilter::new(25)?.percentile(0.25)?.edges(Edges::Clip);
filter.apply(&mut image);
```

`MedianFilter::strips` filters an image that arrives a strip of rows at a
time, such as from a decoder, and hands back each row as soon as it's final.
The whole image is never in memory: the filter holds only about twice the
radius plus a few strips of rows. Each strip to fill, and each run of
finished rows, is an `ImageBuffer` over the filter's own memory, so a decoder
can write straight into it. The output is the same as `MedianFilter::apply`'s,
and it's about as fast.

SIMD code is chosen at compile time, so build with `-C target-cpu=native` or
another target CPU to use its instructions. The only check at run time is for
processors with slow `pdep`.

### Performance

Times for `dev/examples/rincon.png` (2240×2240) on a 4-core 2.10 GHz Intel
Xeon with AVX-512, on all cores, compared with the paper's C++ code, built
with clang for the same CPU, which takes radii up to 100:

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
  y-axis "Time (ms)" 0 --> 250
  line "median-filter, 8-bit" [35.5, 31.0, 30.8, 28.9, 31.1, 28.4, 31.5, 32.6, 33.9, 35.4, 33.7, 41.0, 38.5, 44.6, 49.5, 55.9, 62.9, 95.4, 109]
  line "C++, 8-bit" [55.8, 44.8, 41.5, 39.2, 38.3, 37.2, 38.5, 43.5, 41.8, 44.3, 47.8, 51.0, 59.9, 63.4, 72.5, 79.2, 97.6, 162]
  line "median-filter, 16-bit" [46.2, 36.1, 37.2, 33.8, 33.1, 31.9, 31.1, 31.3, 34.0, 34.6, 35.6, 43.5, 42.3, 45.8, 52.2, 58.6, 71.1, 102, 121]
  line "C++, 16-bit" [65.8, 53.0, 49.6, 45.8, 47.1, 43.8, 45.0, 44.4, 45.6, 47.5, 49.0, 53.6, 63.8, 64.3, 73.2, 86.8, 102, 205]
```

[ITK](https://itk.org)'s `RankImageFilter` (5.3, as Ubuntu ships it) is one
of few popular libraries that accept the same circular window. It updates a
histogram as the window moves, so it slows down as the radius grows, and it
keeps 16-bit histograms in a map. On a 4-core 2.30 GHz Intel Xeon with
AVX-512, it takes:

| Radius |  8-bit | 16-bit |
| -----: | -----: | -----: |
|      3 | 174 ms | 2.72 s |
|      5 | 207 ms | 3.82 s |
|     10 | 303 ms | 7.61 s |
|     25 | 563 ms | 20.1 s |
|     50 | 858 ms | 40.0 s |
|    100 | 1.82 s | 77.8 s |

### JavaScript / Wasm

Try it in the [demo](https://median.rreverser.com), on your own images too.

The filter is on npm as
[`median-filter`](https://www.npmjs.com/package/median-filter), for the
browser, running on all cores. [js/README.md](js/README.md) describes its
API, how it reads and draws images, and its performance.

## How it works

[DEVELOPMENT.md](DEVELOPMENT.md) covers the algorithm, what this crate does
differently from the C++ code, and how to test and benchmark it.

## License

Copyright 2025–2026 Ingvar Stepanyan, and 2025 Google LLC, for the reference
implementation this is derived from. Licensed under the
[Apache License, Version 2.0](LICENSE).
