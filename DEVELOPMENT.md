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
  32-column vectors that count updates use, so no columns are padded. Only
  columns of tiles run in parallel, so where an image has fewer columns than
  the thread pool has threads, the side is the one of least work over the
  columns that run at once. The reference looks the side up in a table
  tuned by radius, pixel type and architecture (`GetTargetOutputTileSize`).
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
- **Wide tiles at large radii.** A tile with byte coordinates is at most 256
  pixels a side, which leaves a window of radius 124 output tiles 8 pixels a
  side, each sorting its whole input tile. Where the tile side's cost model
  counts less work for them, about radius 90, tiles take 16-bit coordinates
  and name each pivot by its block of 64 ordinals, which fits 16 bits as
  pivots are block-aligned, so they can be up to 512 pixels a side. Their
  searches scan twice the bytes per block, which the model weighs against
  the larger tiles' smaller share of sorting.
- **No padded copy of the image.** The image is read where it is, and the
  zeros around it are described rather than stored.
- **Filtered in place.** The image is overwritten, without allocating an
  output image. A tile reads original pixels up to a radius beyond its
  output, so its results wait in a ring of a few rows of tiles, per filtered
  channel, until every tile that reads the pixels they replace is done. Then
  they're copied over those pixels. Alpha is never written. The ring holds
  `ceil(r / (side − 1)) + 2` rows of tiles, about `r + 2·side` rows of the
  image, instead of a whole image.
- **Filtered as it arrives.** `StripFilter` keeps the image in a ring of
  about `2r + 4·side` rows, filtered in place the same way. The ring holds
  the rows that tiles still read, plus the strip being filled: one row of
  tiles' rows, or fewer where the ring wraps around.
  - A row of tiles starts on Rayon's pool as soon as the last row it reads
    arrives, while the caller fills the next strip.
  - A commit is a future that completes once the rows the next strip
    overwrites are final. The task that finishes them wakes it. Waiting on
    it from a thread of the pool runs the pool's tasks instead of blocking.
  - A grayscale image's first rows in the ring are repeated after its end,
    so a tile that wraps around still reads its rows in place.

  The reference needs the whole image.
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
- **Threads over tiles, without barriers.** Each column of tiles goes down
  the image one tile at a time, and columns run in parallel on Rayon. A tile
  waits only for its slot in the ring. A copy back waits only for the nearby
  tiles that read the pixels it replaces. Each tile and copy counts its
  waits, and whichever task ends the last wait starts it, so no thread ever
  waits for a whole row of tiles. A copy back is too short to be worth its
  own task, so it runs right away on the same thread; a tile becomes a new
  task. A thread keeps going down its column while the next tile is ready,
  each tile starting from the row of solutions the one above forwards it.
  As it starts a tile it offers the next one to the pool: a thread that
  finds nothing else to do in the pool takes it, unless the tile above is
  done by then, solves its first row itself, which costs a few percent
  more, and goes down the column from there. So a column splits
  only where threads would otherwise wait, and slow or busy cores take less
  of the work without the filter knowing which they are. The reference
  forwards rows or not by a compile-time switch (`feed_forward`). A
  column's next tile picks up the buffers that hold its rows, so tiles keep
  the rows they share with the one above. Scratch memory is pooled and reused between
  tiles, where the reference allocates buffers for every block and tile.
  Channels are never split between threads: a tile's channels share one pass
  over its interleaved pixels, which separate threads would each have to
  read again, and tiles already give far more parallelism than channels.
- **Channels a tile at a time.** Each channel is filtered on its own, but a
  tile handles all its channels together. One pass over the tile's
  interleaved pixels splits them into tile-sized planes, each plane is
  solved, with each channel forwarding its own row, and one pass copies them
  all back over the image, leaving alpha alone. That way the image is read
  and written once per tile, not once per channel. The planes keep the rows
  a tile shares with the one above instead of splitting them again. Reading
  a channel straight from the interleaved pixels during the sort was slower
  at small radii, and writing results in place was slower still: the copies
  cost less than going over the image once per channel. The copies are
  separate functions, so LLVM can tell the pixels and planes apart and
  vectorize them, and 4-channel bytes are copied as whole words, which
  vectorize without shuffles. Grayscale images are read in place.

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
to 100, plus regression cases. `dev/tests/channels.rs` checks that
multi-channel images, both `image`'s pixel types and a custom one with any
number of channels, filter as if each channel were filtered alone, and keep
their alpha. On Linux, `dev/build.rs` builds the reference with clang unless
`CXX` names another compiler, and on AArch64 Linux links the tests with lld,
so those need installing.

Without flags, that only tests the code for the target's baseline features,
such as plain SSE2. Set a target CPU to test other paths, for example the
host's own or AVX2:

```bash
RUSTFLAGS="-C target-cpu=native" cargo test --release
```

```bash
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo test --release
```

`pnpm build` builds the WebAssembly module twice, with and without
relaxed SIMD, and `js/index.js` loads whichever the browser supports. It
needs nightly Rust with `rust-src` and the `wasm32-unknown-unknown` target,
plus the `wasm-bindgen` CLI at the version in `Cargo.lock`. `pnpm test`
filters `dev/examples/rincon.png` through `js/index.js` in Chromium, with
both builds, and compares the result with `rincon.out.png`, which
`dev/examples/rincon.rs` writes natively:

```bash
pnpm build
```

```bash
pnpm test
```

The tests also run as WebAssembly in headless Chrome, against the C++
reference built with [Emscripten](https://emscripten.org), which translates
its AVX2 code to Wasm SIMD. Both use relaxed SIMD, as the build of the
JavaScript bindings that Chrome loads does. That needs nightly Rust with `rust-src` and the
`wasm32-unknown-emscripten` target, Emscripten 6.0.10 or newer, with its
tools on `PATH`, the `wasm-bindgen` CLI as above, which Emscripten runs on
the output, and Chrome. Emscripten's `emrun` opens each test binary in
Chrome through `dev/emrun.html`, prints its output and exits with its exit
code; see `dev/emrun.mjs`. It serves the whole filesystem to this
machine, on port 6931, while it runs, and Chrome keeps a profile in
`dev/target/chrome`. emrun closes the Chrome it started by its
process ID. If that process has already exited, as when Chrome hands the
page to another one running with the same profile, emrun looks with
[psutil](https://pypi.org/project/psutil/) for the processes of the
browser it ran that started since. That needs psutil installed into the
Python that runs emrun, such as with `pip install psutil`, or Ubuntu's
`python3-psutil`. Without psutil, or if it finds none, emrun ends every
process named `chrome`, including any other Chrome:

```bash
cargo +nightly test --release --target wasm32-unknown-emscripten -p median-filter-dev
```

The `webgpu` feature adds `webgpu::GpuFilter`, a prototype port of the
reference's CUDA filter to WebGPU through [wgpu](https://wgpu.rs);
`src/webgpu.rs` lists how it differs. The `webgpu` feature of
`median-filter-dev` tests it against this crate's output on whatever adapter
wgpu finds. Without a GPU, Mesa's software Vulkan driver, lavapipe (Ubuntu's
`mesa-vulkan-drivers`), runs it:

```bash
cargo test --release -p median-filter-dev --features webgpu --test webgpu
```

`pnpm demo` serves the demo locally, the same way CI deploys it from
`main`; see `demo/wrangler.jsonc`. Deploying needs a Cloudflare API token
with Workers Scripts Edit, stored as the repository secret
`CLOUDFLARE_API_TOKEN`.

## Benchmarks

Times are only comparable within a single run, because a machine's speed can
drift between runs. Compare a change against a baseline timed in the same
run, alternating the two. Instruction counts help find where extra work comes
from, but they've both missed real slowdowns and exaggerated others. Make
sure a benchmark image is realistic, too: sorting costs depend on how many
distinct values it has, and a badly converted image still filters correctly.

`cargo bench` times this crate and the C++ reference, built with clang for
the same target CPU, on `dev/examples/rincon.png` (2240×2240). The C++ code
uses as many threads as the Rayon pool it's called from. Benchmark for the
host CPU, as the crate's users would build it. To compare just this crate and
the reference:

```bash
RUSTFLAGS="-C target-cpu=native" cargo bench --bench median_bench -- "rust|cpp"
```

The `itk` feature of `median-filter-dev` adds [ITK](https://itk.org)'s
`RankImageFilter` at the median, given the same circular window.
`dev/benches/itk/` builds it into a shared library with CMake, and the
benchmark first checks that it matches this crate's output away from the
edges. It needs ITK's development files, which CMake finds with
`find_package(ITK)`, such as Ubuntu's `libinsighttoolkit5-dev`. ITK takes
minutes per run at large radii, so time it in Criterion's quick mode, which
runs anything slower than five seconds only once:

```bash
RUSTFLAGS="-C target-cpu=native" cargo bench --bench median_bench --features median-filter-dev/itk -- --quick itk
```

The same feature times the WebGPU filter, readback included. Lavapipe's times
only show how much work the shader does on the CPU, not how a GPU runs it:

```bash
cargo bench -p median-filter-dev --features webgpu --bench median_bench -- --quick webgpu
```

`pnpm bench:native` times this crate alone at several revisions, in ABBA
order, at the thread counts given, which shows how a change scales with
cores. It checks each revision out under `target/compare` and builds it
into a small program that filters the same image, so any revision can be
timed, and prints and saves every run as it ends. Each case runs once to
warm up before it is timed, so that what a revision does only on first use,
such as a browser compiling its code or growing memory for its buffers,
counts against no case. Thread counts above the cores the system keeps
running time threads waiting for a parked core: Windows parks low-power
cores under its balanced plans, which the `Parking Status` counters of
`Processor Information` show. A kind such as
`rgba8/strips` filters through `MedianFilter::strips` instead, filling each
strip the filter asks for with the image's next rows, as a decoder would,
and reading every finished row, as an encoder would; `rgba16` is the 16-bit
RGBA kind. `--chrome` builds each revision for Emscripten and runs it in
headless Chrome through emrun instead, as the Emscripten tests do, after
loading Emscripten's environment. A kind such as
`rgba8@300` filters the image's left 300 columns, which leave fewer columns
of tiles than most machines have threads:

```bash
pnpm bench:native --revs main,HEAD --threads 4,20 --kinds rgba8/strips,gray16/strips,rgba8@300 --native
```

The benchmarks run in headless Chrome as well, with the C++ reference built
by Emscripten, as for the tests. Criterion saves its results in the
browser's origin private file system, in Chrome's profile in `dev/target`, and
compares each run with the one before, until that profile is deleted.
emrun passes the arguments in the page's address, so they can't contain
`&`, `#` or `%`:

```bash
cargo +nightly bench --target wasm32-unknown-emscripten -p median-filter-dev --bench median_bench -- "rust|cpp"
```

`pnpm bench` times the JavaScript bindings in Chromium, after `pnpm build`.
It runs `percentileFilter` from `js/index.js` on the same image, read from
one canvas as RGBA `ImageData` and drawn into another, as a page would, and
reads a pixel back after each run, so that drawing the browser defers is
timed too. It prints the median time at each radius, and the peak memory of
the page's renderer process from a memory dump of Chrome's, which leaves out
what WebGL holds in the GPU process.

To compare builds, give it another checkout, after its own `pnpm build`. The
two are timed in ABBA order, each in a browser of its own, and it checks
that both give the same output:

```bash
git worktree add ../median-filter-main main
```

```bash
pnpm bench --baseline ../median-filter-main
```

`--sources` instead times this build given the image in each way listed,
against the first:

- `imagedata`: the default export given `ImageData`.
- `bitmap`: an `ImageBitmap` given to `percentileFilterCanvas`, which reads
  it a strip at a time from a canvas.
- `webgl`: the bitmap given to `percentileFilterWebGl`, which reads it
  through WebGL. A browser that renders WebGL in software, as on a machine
  without a GPU, doesn't have it.
- `blob`: the encoded file given to `percentileFilterCanvas`, so the time
  includes decoding it.
- `decoder`: the file given to `percentileFilterDecoder`, which decodes it
  with `ImageDecoder`.
- `webgpu`: the bitmap given to `percentileFilterWebGpu`, which copies it
  into a texture, filters it on the GPU and draws it through WebGPU.

`--format jpeg` encodes the image as a JPEG first:

```bash
pnpm bench --sources blob,decoder --format jpeg
```

Each page times 5 runs at each radius after a warm-up, in one round of ABBA.
`--runs`, `--rounds` and `--radii` (`3,5,10,25,50,100`) change that.
