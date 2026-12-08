// What `block_on` in `median_bench.rs` waits with under Emscripten, linked
// with JSPI by `dev/build.rs`. `median_bench_wait` suspends the Wasm until
// `median_bench_wake` runs, so the browser's event loop can deliver WebGPU's
// results meanwhile; a wake that comes first makes the next wait return at
// once.
addToLibrary({
  $medianBenchWaker: { woken: false, resolve: null },
  median_bench_wait__deps: ['$medianBenchWaker'],
  median_bench_wait__async: true,
  median_bench_wait: () => {
    if (medianBenchWaker.woken) {
      medianBenchWaker.woken = false;
      return;
    }
    return new Promise((resolve) => (medianBenchWaker.resolve = resolve));
  },
  median_bench_wake__deps: ['$medianBenchWaker'],
  median_bench_wake: () => {
    const { resolve } = medianBenchWaker;
    if (resolve) {
      medianBenchWaker.resolve = null;
      resolve();
    } else {
      medianBenchWaker.woken = true;
    }
  },
});
