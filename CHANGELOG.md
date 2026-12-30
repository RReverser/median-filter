# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.1.3](https://github.com/RReverser/median-filter/compare/median-filter-v1.1.2...median-filter-v1.1.3) - 2026-12-30

### Other

- Select bits with the pdep crate
- Write the AVX2 transposes with wide's functions

## [1.1.2](https://github.com/RReverser/median-filter/compare/median-filter-v1.1.1...median-filter-v1.1.2) - 2026-12-10

### Other

- Draw each strip into one strip-sized canvas
- Draw images into the canvas without a bitmap first
- Read bitmaps through a canvas, not WebGL

## [1.1.1](https://github.com/RReverser/median-filter/compare/median-filter-v1.1.0...median-filter-v1.1.1) - 2026-12-10

### Other

- Rewrite the JavaScript docs in plain sentences
- Detect changed files with dorny/paths-filter
- Skip the tests for changes to release-plz.toml alone
- Bump the npm version in release-plz's own commit
- Read the release PR's branch only when its step runs
- Publish the npm package with each release
- Take the percentile in percentileFilter's options
- Package the JavaScript bindings for npm
- Chart times over the whole radius range on a log scale
- Benchmark radii over the whole range, evenly on a log scale
- Build the C++ reference for AVX-512 CPUs on Linux

## [1.1.0](https://github.com/RReverser/median-filter/compare/median-filter-v1.0.2...median-filter-v1.1.0) - 2026-12-10

### Other

- Update GitHub Actions to their latest majors
- Install rust-src for release-plz's semver checks
- Derive byte storage from type sizes
- Let idle threads take tiles off a column
- Narrow tiles where columns run short of threads
- Choose wide tiles by the cost model
- Raise the largest radius to 126
- Filter large radii in wide tiles
- Compare revisions across thread counts
- Skip the tests for changes to other workflows
- Release with release-plz
- Document the canvas API
- Benchmark the canvas API
- Draw the demo's output through the canvas API
- Test the canvas API in the browser
- Draw the JavaScript output into a canvas the caller gives
- Tell how many rows a strip or run of finished rows can have
- Say in the crate docs that strips come as ImageBuffers
- Describe percentileFilter's AbortSignal in the README
- Tell the loop's own stop from a failure by the signal's reason
- Lend strips and return finished rows as ImageBuffers
- Keep a strip filter's rows from being final before they arrive
- Drop the image crate's png and rayon features, which nothing uses
- Abort the demo's old run and start the new one at once
- Pass an AbortSignal through percentileFilter
- Stop percentileFilterStrips when an AbortSignal aborts
- Rename Tasks to Detached, for the state a filter shares with its detached tasks
- Stop a dropped filter's tasks after their current tile
- Free a dropped strip filter from its last task, rather than wait for them
- Take a group's planes as an array, and channels from each pixel's chunk
- Zip the pivots' counts with their values, and destructure halves
- Transpose the first rows by iterating, not by index arithmetic
- Sort rows of the same shape side by side from slices split up front
- Derive the layout's counts rather than store copies of them
- Lend strips as plain slices, in parts, and keep the strip state in the driver
- Stream a radius of zero and empty images like any other
- Yield the filter's rows as they're finished
- Filter on the page's main thread, without a worker
- Make a strip's commit a future
- Feed ImageData to the filter a strip at a time
- Export each way of filtering images, and choose the default's once
- Choose the worker's ways of reading images once
- Try decoding Blobs with ImageDecoder
- Try reading bitmaps through WebGL
- Filter bitmaps a strip at a time through a canvas
- Measure the JS benchmark's memory from a memory dump of Chrome's
- Decode PNG and JPEG in the strips ABBA benchmark
- Let the strip filter pick each strip's rows
- Make MedianFilter the API for everything beyond median_filter
- Describe StripFilter in the README and how it works
- Add a benchmark of the JavaScript bindings in Chrome
- Serve the Wasm tests' files with sirv in a module of their own
- Copy ImageData through a StripFilter in the JS bindings
- Filter strips on Rayon's pool while the next strip arrives
- Compare StripFilter with the whole-image filter in ABBA order
- Add StripFilter, for images that arrive a strip at a time
- Test the AVX-512 paths on CI under Intel's emulator
- Test explicit CPU levels on CI rather than the runner's own
- Clip the JavaScript bindings' windows to the image
- Count the pixels a window loses past one edge from a table
- Leave out clipping for tiles whose windows are all in the image
- Add Edges::Clip, windows of in-image pixels only
- Order Vec2s along both axes
- Add Vec2 scalar arithmetic and widening from bytes
- Deploy the demo from the Wasm job
- Choose the C++ reference's compiler and linker in dev/build.rs
- Benchmark the WebAssembly build in the Benchmarks workflow
- Time the WebAssembly benchmarks with relaxed SIMD
- Use relaxed SIMD in the Emscripten tests and benchmarks
- Run the Emscripten tests in CI
- Time the WebAssembly benchmarks in Chrome
- Keep Criterion's results between runs in Chrome
- Run the Emscripten tests and benchmarks in headless Chrome
- Remove the demo's scroll snapping
- Let the demo scroll back up from the controls
- Rename 'xychart-beta' to 'xychart' in README
- Skip the tests in CI for changes to the demo alone
- Fit the demo to phones
- Skip CI for changes to Markdown alone
- Keep the demo's sliders from resizing as their values change
- Show the demo's percentile as a percentage
- Drop the single-thread benchmarks
- Dash the 16-bit lines in the README charts, in the 8-bit colours
- Remove the JavaScript benchmark
- Chart the Emscripten benchmarks in place of the JavaScript ones
- Chart the native benchmarks with Mermaid, and list ITK's times
- Replace wasm_cases with a check of rincon.png through the JS API
- Build the C++ reference with thin LTO under clang
- Ignore criterion's results from Wasm runs
- Turn off criterion's plots
- Skip criterion's plots on Wasm, where plotters needs a DOM
- Say why criterion goes without Rayon
- Run the tests and benchmarks on wasm32-unknown-emscripten too
- Turn off criterion'\''s Rayon feature, which it refuses on Wasm
- Depend on wasm-bindgen-rayon only for wasm32-unknown-unknown
- Move build-std into the Cargo config
- Build the C++ reference with -pthread, where the compiler takes it
- Tweak rustdoc links
- Change radius input min value from 2 to 1
