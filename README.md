# median-filter

A fast median filter with a circular window, for 8- and 16-bit images. It's
written in Rust, uses SIMD on x86-64, AArch64 and WebAssembly, and runs on
all cores, in the browser too.

A median filter replaces each pixel with the median of the pixels around it.
That smooths an image but keeps edges sharp, removes specks of noise, and
doesn't care about monotonic changes like gamma. Most fast median filters use
a square window, which leaves streaky, cross-hatched artifacts. A circular
window doesn't, but it used to be much slower.

Compare [an example input](examples/rincon.png) filtered with a radius of 50
by `examples/rincon.rs`, [with `imageproc`'s square window](examples/rincon.ref.png)
and [with this crate's circular one](examples/rincon.out.png), or check out
the paper examples:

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

### JavaScript / Wasm

Try it in the [demo](https://median.rreverser.com), on your own images too.

`js/index.js` exports `percentileFilter(imageData, radius, percentile = 0.5)`
as its default. It filters the red, green and blue of an `ImageData` on a Web
Worker with a thread pool, and keeps alpha. The threads share memory, so the
page has to be cross-origin isolated, served with
`Cross-Origin-Opener-Policy: same-origin` and
`Cross-Origin-Embedder-Policy: require-corp`.

`npm run build` builds the module twice, with and without relaxed SIMD, and
`js/index.js` loads whichever the browser supports. It needs nightly Rust with
`rust-src` and the `wasm32-unknown-unknown` target, plus the `wasm-bindgen`
CLI at the version in `Cargo.lock`.

## Performance

Times for `examples/rincon.png` (2240×2240) on a 4-core 2.30 GHz Intel Xeon
with AVX-512, on all cores and on one. They're compared with the paper's C++
code, built with clang for the same CPU, and with [ITK](https://itk.org)'s
`RankImageFilter` (5.3, as Ubuntu ships it) given the same circular window,
which matches this crate's output away from the edges. ITK updates a
histogram as the window moves, so it slows down as the radius grows, and it
keeps 16-bit histograms in a map. Its slowest runs were timed once each.

![Median filter times on all threads](benches/all-threads.svg)

![Median filter times on one thread](benches/one-thread.svg)

From JavaScript, in Chromium on the same machine, filtering an RGBA
`ImageData` with and without relaxed SIMD:

![Median filter times from JavaScript](benches/wasm.svg)

## How it works

[DEVELOPMENT.md](DEVELOPMENT.md) covers the algorithm, what this crate does
differently from the C++ code, and how to test and benchmark it.

## License

Copyright 2025–2026 Ingvar Stepanyan, and 2025 Google LLC, for the reference
implementation this is derived from. Licensed under the
[Apache License, Version 2.0](LICENSE).
