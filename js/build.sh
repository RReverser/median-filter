#!/bin/sh
# Builds the filter for `js/index.js` twice, into `pkg/` and `pkg-relaxed/`:
# with fixed-width SIMD alone, which every engine with Wasm threads has, and
# with relaxed SIMD too, which is faster but which not every engine has.
#
# Needs nightly Rust with `rust-src` and the `wasm32-unknown-unknown` target,
# for the threads' rebuilt `std`, and the `wasm-bindgen` CLI at the version
# in `Cargo.lock`. Run from the repository root. Arguments go to Cargo.
set -eu

build() {
  out=$1
  shift
  cargo +nightly build --release --lib --target wasm32-unknown-unknown \
    -Z build-std=panic_abort,std --target-dir "target/$out" "$@"
  wasm-bindgen --target web --out-dir "$out" \
    "target/$out/wasm32-unknown-unknown/release/median_filter.wasm"
}

build pkg "$@"
# `--config` adds to the target's flags in `.cargo/config.toml`.
build pkg-relaxed \
  --config 'target.wasm32-unknown-unknown.rustflags=["-C", "target-feature=+relaxed-simd"]' "$@"
