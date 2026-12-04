# median-filter

A fast circular-window median filter for 8- and 16-bit grayscale images, in
Rust, with SIMD on x86-64, AArch64 and WebAssembly and threads everywhere,
the web included.

A median filter replaces each pixel with the median of the pixels around it.
It smooths an image while keeping edges sharp, is unaffected by monotonic
changes such as gamma, and ignores outliers such as specks of noise. Most
fast median filters use a square window, which leaves streaky cross-hatched
artifacts; a circular one doesn't, but has been much slower to compute.

This crate implements Ben Weiss's
[Fast Isotropic Median Filtering](https://doi.org/10.1145/3721238.3730763)
(SIGGRAPH 2025), which makes circular windows fast at every radius and bit
depth. It started as a port of the simpler of the two filters in the
paper's [reference implementation](https://github.com/google/fast-isotropic-median-filter)
in C++, and is tested against the faster one, pixel for pixel.

Many thanks to Ben Weiss, the paper's author, for helping me out and
answering my questions about the paper and implementation details.

## Usage

```rust
use median_filter::median_filter;

let image = image::open("photo.png")?.to_luma8(); // or `to_luma16`
let filtered = median_filter(&image, 25)?;
filtered.save("filtered.png")?;
```

`median_filter` takes an [`image`](https://crates.io/crates/image)
`ImageBuffer` of `Luma<u8>` or `Luma<u16>` pixels and a radius up to
`MAX_RADIUS` (124), treats the image as surrounded by zeros, and returns an
image of the same size. It runs on Rayon's thread pool.

`percentile_filter` takes a percentile too, and selects that value of each
window instead of the median: 0.0 for the smallest, 1.0 for the largest.

Build with `-C target-cpu=native` (as `.cargo/config.toml` does) or another
target CPU to use its SIMD instructions; the only check at run time is for
processors with slow `pdep`.

### JavaScript

The `wasm32` build exports `medianFilter(imageData, radius)` for
`ImageData`, through `js/index.js`, which runs it on a Web Worker with a
thread pool. It filters red, green and blue separately and keeps alpha.
Threads share memory, so the page must be cross-origin isolated: serve it
with `Cross-Origin-Opener-Policy: same-origin` and
`Cross-Origin-Embedder-Policy: require-corp`.

`npm run build` builds the module twice, with fixed-width SIMD and with
relaxed SIMD, and `js/index.js` loads whichever the engine supports. It needs
nightly Rust with `rust-src` and the `wasm32-unknown-unknown` target, and the
`wasm-bindgen` CLI at the version in `Cargo.lock`. Then `npm run demo` serves
the demo locally, and `npm test` checks the module in Chromium.

## Performance

Median filter times on `examples/rincon.png` (2240×2240), in milliseconds,
from `cargo bench --bench median_bench -- "rust|cpp"`. The C++ reference is
built with clang for the same target CPU. These were run on a 4-core Intel
Xeon at 2.30 GHz with AVX-512, built once for that CPU (`native`) and once
for AVX2 (`x86-64-v3`):

| Radius | C++ 8-bit | Rust 8-bit | C++ 16-bit | Rust 16-bit |
| -----: | --------: | ---------: | ---------: | ----------: |
| **AVX-512** |       |            |            |             |
|      1 |      40.8 |       29.1 |       50.0 |        39.8 |
|      2 |      33.1 |       23.3 |       39.1 |        30.9 |
|      4 |      29.9 |       21.8 |       37.2 |        27.5 |
|      8 |      31.6 |       24.1 |       37.3 |        26.9 |
|     16 |      36.3 |       29.3 |       36.1 |        30.2 |
|     25 |      38.8 |       30.8 |       40.1 |        33.6 |
|     50 |      53.8 |       43.5 |       56.3 |        44.4 |
|    100 |     127.4 |      103.5 |      143.3 |       109.1 |
| **AVX2** |          |            |            |             |
|      1 |      39.7 |       31.1 |       51.0 |        43.9 |
|      2 |      33.0 |       27.2 |       40.9 |        36.1 |
|      4 |      30.0 |       23.4 |       35.9 |        30.4 |
|      8 |      30.4 |       25.4 |       37.2 |        30.1 |
|     16 |      35.0 |       31.1 |       39.8 |        35.2 |
|     25 |      39.9 |       34.5 |       40.6 |        40.4 |
|     50 |      65.8 |       51.0 |       66.5 |        48.7 |
|    100 |     133.7 |      104.9 |      150.6 |       117.9 |

## What's different from the reference implementation

The algorithm is the paper's: tiles of the image are sorted into an
"ordinal" space where every value is unique, each window's histogram is
then a bitmask over a sorted list of coordinates, and the median is tracked
from pixel to pixel by counting how many of those coordinates fall inside
the window. Most of the speed-ups are in how that work is laid out:

- **Tile size from a cost model.** Output tiles are squares with a side of
  about 8·r^(2/3), the optimum of a count of the work involved (pixels
  sorted, tiles, blocks searched) rather than of timings on one machine.
- **16-bit tiles sorted over their own values.** A tile's pixels are
  counted in a table indexed by plain value, restricted to the range of
  values the tile contains, found in a pass of its own, and kept zero
  between tiles by clearing only that range. The reference allocates and
  clears its whole 65,536-entry table for every tile, and indexes it with
  the low byte's halves swapped, which makes its prefix sum cheaper per
  entry but costs every pixel an extra instruction to count and to place.
  The reference comes out ahead only on tiles that span most of the 16-bit
  range at the smallest radii.
- **Ordinals stored ready to compare.** The sort writes each ordinal with
  its top bit flipped, so count updates compare it signed in one
  instruction; the reference flips them for AVX2 in a separate scalar pass.
- **8-bit tiles sorted in bands.** Runs of equal pixels make each table
  update wait on the previous one; sorting four bands of rows with their
  own tables overlaps those waits.
- **16-bit ordinals for 16-bit pixels at every radius.** The reference
  quantizes them to 8 bits up to radius 32.
- **No padded copy of the image.** The image is read in place, with the
  zeros around it described rather than stored, and every tile writes
  straight into its part of the output, so neither the input nor unaligned
  blocks are copied.
- **Count updates in whole vectors.** Only the counts are padded to a
  multiple of the vector width: the pixels past each row are the next
  row's, or spare ones after the last, so tiles of any width are updated
  without copies, shorter vectors or a scalar tail.
- **Masked count updates on AVX-512.** Its comparisons give masks, which
  masked adds take directly, 64 byte or 32 16-bit columns at a time, where
  adding a comparison's result takes another instruction to make a vector
  of the mask.
- **One instruction per window test step.** On x86, each pair of byte
  coordinate differences is squared and summed by a single `pmaddubsw`, and
  with relaxed WebAssembly SIMD by its dot product, where the reference
  widens to 16 bits and multiplies each. The sum is then tested against the
  radius with a single signed compare, as both sides fit 15 bits, where
  the reference's AVX2 code saturates, subtracts and compares with zero.
- **Signed coordinates for window tests.** The search blocks store
  coordinates with their top bits flipped, so that they order as signed
  bytes: the smaller of two saturating differences, as unsigned bytes, is
  then each distance, already clamped for the multiply, in three
  instructions where unsigned bytes take four. AVX-512, which compares
  unsigned 16-bit lanes in one instruction, takes the absolute value of one
  difference instead, in two, and doesn't clamp.
- **Vector work where the reference loops.** Solutions forwarded from the
  tile above, and an 8-bit tile's first pixel, are resolved with one test
  of a block's items and a popcount or select, where the reference walks
  the omnigram an item at a time or runs a full search.
- **Cheaper bit selects.** The nth set bit of a mask is found with `pdep`
  where it is fast, and otherwise with Vigna's branch-free broadword select,
  with each byte's population from NEON's or WebAssembly's byte popcount,
  instead of halving with popcounts and a table lookup.
- **One portable code base.** Most hot loops are written for the
  autovectorizer or with [`wide`](https://crates.io/crates/wide). What a
  processor does better with its own instructions is in one trait, whose
  default methods are the plain code, overridden per set of target
  features, with intrinsics only where `wide` has no equivalent or LLVM
  compiles it poorly: `pmaddubsw` and relaxed SIMD's dot product for
  squaring coordinates, NEON's block bitmasks, NEON's and WebAssembly's
  byte popcounts, `pdep`, and the AVX2 and NEON transposes of the first
  rows.
- **Threads over bands and blocks.** The output is split into bands of
  rows and each band into blocks of tiles, both in parallel with Rayon, each
  thread with scratch memory reused from block to block, where the
  reference allocates its buffers for every block and tile.

## Testing

`cargo test --release` builds the C++ reference from the `tests/cpp`
submodule and checks that both give the same output, with property tests on
random 8- and 16-bit images at radii up to 100 and with regression cases.
The reference's NEON code needs clang rather than GCC on AArch64 (set
`CC=clang CXX=clang++`). `cargo bench` runs the benchmarks.

## License

Copyright 2025–2026 Ingvar Stepanyan, and 2025 Google LLC, for the reference
implementation this is derived from. Licensed under the
[Apache License, Version 2.0](LICENSE).
