# Development

## How it works

This crate implements Ben Weiss's
[Fast Isotropic Median Filtering](https://doi.org/10.1145/3721238.3730763)
(SIGGRAPH 2025). It started as a port of the simpler of the two filters in
the paper's
[C++ reference implementation](https://github.com/google/fast-isotropic-median-filter),
and is tested against the faster one, pixel for pixel.

The image is split into tiles. Each tile is sorted into an "ordinal" space,
where every value is unique, so a window's histogram becomes a bitmask over a
sorted list of coordinates. The median is then tracked from pixel to pixel by
counting how many of those coordinates fall inside the window.

### Differences from the reference implementation

The algorithm is the paper's. Most of the speed-ups come from how the work is
laid out:

- **Tile size from a cost model.** Output tiles are squares with a side of
  about 8·r^(2/3). That's the optimum of a count of the work involved
  (pixels sorted, tiles, blocks searched), not of timings on one machine.
  With 16-bit ordinals, the side is rounded to a whole number of the
  32-column vectors that count updates use, so no columns are padded. The
  reference looks the side up in a table tuned by radius, pixel type and
  architecture (`GetTargetOutputTileSize`).
- **16-bit tiles sorted over their own values.** A tile's pixels are counted
  in a table indexed by value, limited to the range of values the tile
  actually has. That range is found in a separate pass, and only it is
  cleared between tiles. The reference allocates and clears its whole
  65,536-entry table for every tile, and indexes it with the low byte's
  halves swapped. That makes its prefix sum cheaper per entry, but costs
  every pixel an extra instruction to count and to place. The reference only
  wins on tiles that span most of the 16-bit range at the smallest radii.
- **Ordinals stored ready to compare.** The sort writes each ordinal with its
  top bit flipped, so count updates can compare it as signed in one
  instruction. The reference flips them for AVX2 in a separate scalar pass.
- **8-bit tiles sorted in bands.** Runs of equal pixels make each table
  update wait for the previous one. Sorting four bands of rows, each with its
  own table, overlaps those waits.
- **16-bit ordinals for 16-bit pixels at every radius.** The reference
  quantizes them to 8 bits up to radius 32.
- **No padded copy of the image.** The image is read in place, with the
  zeros around it described rather than stored, and every tile writes
  straight into its part of the output, so neither the input nor unaligned
  blocks are copied.
- **Count updates in whole vectors.** Only the counts are padded to a
  multiple of the vector width. The pixels past each row are the next row's,
  or spare ones after the last row, so tiles of any width are updated without
  copies, shorter vectors or a scalar tail.
- **Masked count updates on AVX-512.** Its comparisons produce masks, which
  masked adds take directly, 64 byte columns or 32 16-bit columns at a time.
  Adding a comparison's result would take another instruction to turn the
  mask into a vector.
- **One instruction per window test step.** On x86, a single `pmaddubsw`
  squares and sums each pair of byte coordinate differences, and relaxed
  WebAssembly SIMD's dot product does the same. The reference widens to 16
  bits and multiplies each. Both sides of the radius test fit in 15 bits, so
  the test is a single signed compare, where the reference's AVX2 code
  saturates, subtracts and compares with zero.
- **Signed coordinates for window tests.** The search blocks store
  coordinates with their top bits flipped, so they order as signed bytes.
  The smaller of the two saturating differences, read as unsigned, is then
  the distance, already clamped for the multiply: three instructions instead
  of four for unsigned bytes. AVX-512 compares unsigned 16-bit lanes in one
  instruction, so it takes the absolute value of one difference instead, in
  two, with no clamping.
- **Vector work where the reference loops.** Results forwarded from the tile
  above, and an 8-bit tile's first pixel, are found with one test of a
  block's items and a popcount or select. The reference walks the omnigram
  an item at a time or runs a full search.
- **Cheaper bit selects.** The nth set bit of a mask is found with `pdep`
  where it's fast, and otherwise with Vigna's branch-free broadword select,
  using NEON's or WebAssembly's byte popcount for each byte's count. The
  reference halves the mask with popcounts and then uses a table lookup.
- **One portable code base.** Most hot loops are written for the
  autovectorizer or with [`wide`](https://crates.io/crates/wide). Whatever a
  processor does better with its own instructions lives in one trait: its
  default methods are the plain code, and each set of target features
  overrides them. Intrinsics are used only where `wide` has no equivalent or
  LLVM compiles it poorly: `pmaddubsw` and relaxed SIMD's dot product for
  squaring coordinates, NEON's block bitmasks, NEON's and WebAssembly's byte
  popcounts, `pdep`, and the AVX2 and NEON transposes of the first rows.
- **Threads over bands and blocks.** The output is split into bands of
  rows and each band into blocks of tiles, both in parallel with Rayon, each
  thread with scratch memory reused from block to block, where the
  reference allocates its buffers for every block and tile.
- **Channels a tile at a time.** Each channel of an image of several is
  filtered on its own, but the channels of a tile are handled together:
  one pass over the tile's interleaved input pixels splits all of them into
  tile-sized planes, each plane is solved, with each channel's forwarded
  row kept apart, and one pass writes all of them back into the output
  pixels, with alpha taken from the input in the same pass. So the input
  and output are each read or written once per tile, not once per channel.
  The planes keep the rows a tile shares with the one above, rather than
  splitting them again. Reading a channel in place from the interleaved
  pixels instead, in the sort, was slower at small radii, and writing the
  solutions in place slower still: the copies cost less than reading and
  writing the image a channel at a time. The copies are separate functions, so that LLVM
  knows the pixels apart from the planes and vectorizes them; 4-channel
  bytes are handled as words, which vectorize without shuffles. The
  image's channels are never split out whole, and a grayscale image is
  read in place.

## Code layout

Whatever a processor does better with its own instructions is in `src/arch/`.
The `Arch` trait's default methods are the portable code, and each file
overrides them for a set of target features: SSSE3, BMI2, AVX2, AVX-512,
AVX-512 VBMI, NEON, WebAssembly SIMD and relaxed SIMD. `src/wasm.rs` and
`js/` are the JavaScript bindings.

## Testing

The C++ reference and its dependency are git submodules:

```bash
git submodule update --init
```

`cargo test --release` builds the reference and checks that both give the
same output, with property tests on random 8- and 16-bit images at radii up
to 100, plus regression cases. `tests/channels.rs` checks that multi-channel
images, both `image`'s pixel types and a custom one with any number of
channels, filter as if each channel were filtered alone, and keep their
alpha. On AArch64, the reference's NEON code needs clang rather than GCC:

```bash
CC=clang CXX=clang++ cargo test --release
```

`.cargo/config.toml` builds for the host CPU. To test the code for another
set of target features, override it, for example for AVX2 or plain SSE2:

```bash
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo test --release
```

```bash
RUSTFLAGS="-C target-cpu=x86-64" cargo test --release
```
The WebAssembly build needs nightly Rust with `rust-src` and the
`wasm32-unknown-unknown` target, plus the `wasm-bindgen` CLI at the version
in `Cargo.lock`. `npm test` runs the same cases in Chromium, with and without
relaxed SIMD:

```bash
npm run build
```

```bash
npm test
```

`npm run demo` serves the demo locally.

## Benchmarks

Times are only comparable within a single run, because a machine's speed can
drift between runs. Compare a change against a baseline timed in the same
run, alternating the two. Instruction counts help find where extra work comes
from, but they've both missed real slowdowns and exaggerated others. Make
sure a benchmark image is realistic, too: sorting costs depend on how many
distinct values it has, and a badly converted image still filters correctly.

`cargo bench` times this crate and the C++ reference, built with clang for
the same target CPU, on `examples/rincon.png` (2240×2240), on all threads
and on one (named with `_1t`). The C++ code runs on as many threads as the
Rayon pool it is called from. To compare just this crate and the reference:

```bash
cargo bench --bench median_bench -- "rust|cpp"
```

The `itk` feature adds [ITK](https://itk.org)'s `RankImageFilter` at the
median, given the same circular window. `benches/itk/` builds it into a
shared library with CMake, and the benchmark first checks that it matches
this crate's output away from the edges. It needs ITK's development files,
which CMake finds with `find_package(ITK)`, such as Ubuntu's
`libinsighttoolkit5-dev`. ITK takes minutes per run at large radii, so time
it in Criterion's quick mode, which runs anything slower than five seconds
only once:

```bash
cargo bench --bench median_bench --features itk -- --quick itk
```

`npm run bench` builds the JavaScript bindings, times them in Chromium on the
same image, as RGBA `ImageData`, with and without relaxed SIMD, and writes
the results to `target/wasm-bench.json`.
