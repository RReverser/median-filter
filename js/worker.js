// Runs the filter off the page's main thread, where Rayon's threads can
// block while they wait for each other, which a main thread may not.
//
// The first message says whether the engine has relaxed SIMD. Not every
// engine does, and one that doesn't rejects a module that uses it, so the
// filter is built both with and without it; see `package.json`.
const { relaxed } = await new Promise((resolve) => {
  self.addEventListener('message', ({ data }) => resolve(data), { once: true });
});
const filter = relaxed
  ? await import('../pkg-relaxed/median_filter.js')
  : await import('../pkg/median_filter.js');

await filter.default();
await filter.initThreadPool(navigator.hardwareConcurrency);

// Filters a bitmap, and closes it: draws it into a canvas whose pixels stay
// in memory, for the filter to read and write a strip at a time.
const filterCanvas = async (bitmap, radius, percentile) => {
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  canvas.getContext('2d', { willReadFrequently: true }).drawImage(bitmap, 0, 0);
  bitmap.close();
  await filter.percentileFilterCanvas(canvas, radius, percentile);
  const output = canvas.transferToImageBitmap();
  return [output, [output]];
};

// The ways to filter an image, by the name the page asks for, each giving
// the output and what to transfer with it. WebGL's is there only if it draws
// in hardware, and `ImageDecoder`'s only if the engine has it: chosen once.
const webGl = filter.WebGl.create();
// What resolves each call's strip the page is filling, by the call's id.
const reads = new Map();
// The last call through `webGl`, which the next waits for, as they share
// its state.
let webGlCall = Promise.resolve();
const ways = {
  // Asks the page for each strip of an image of `width` by `height`, which
  // it copies straight into the module's memory through the view it's sent,
  // and gives back the rows each finishes.
  async imageData({ width, height }, radius, percentile, id) {
    await filter.percentileFilterStrips(
      width,
      height,
      radius,
      percentile,
      (y, rows, view) => {
        const read = Promise.withResolvers();
        reads.set(id, read.resolve);
        self.postMessage({ id, read: [y, rows, view] });
        return read.promise;
      },
      (y, rows, array) => self.postMessage({ id, write: [y, array] }, [array.buffer]),
    );
    reads.delete(id);
    return [undefined, []];
  },
  canvas: filterCanvas,
  ...(webGl && {
    async webgl(bitmap, radius, percentile) {
      const call = webGlCall.then(() => webGl.filter(bitmap, radius, percentile));
      webGlCall = call.catch(() => {});
      const output = await call;
      if (!output) {
        // The context was lost: a canvas from now on.
        webGl.free();
        ways.webgl = filterCanvas;
        return filterCanvas(bitmap, radius, percentile);
      }
      bitmap.close();
      return [output, [output]];
    },
  }),
  ...(self.ImageDecoder && {
    // Decodes the blob's first image without premultiplying its colours, and
    // filters it a strip at a time.
    async decoder(blob, radius, percentile) {
      const decoder = new ImageDecoder({ data: blob.stream(), type: blob.type, premultiplyAlpha: 'none' });
      try {
        const { image } = await decoder.decode();
        try {
          const output = await filter.percentileFilterFrame(image, radius, percentile);
          return [output, [output]];
        } finally {
          image.close();
        }
      } finally {
        decoder.close();
      }
    },
  }),
};

// The page asks to filter an image, or says it has filled a strip.
self.onmessage = async ({ data: { id, method, image, radius, percentile, read } }) => {
  if (read) {
    reads.get(id)();
    return;
  }
  try {
    const [output, transfer] = await ways[method](image, radius, percentile, id);
    self.postMessage({ id, output }, transfer);
  } catch (error) {
    self.postMessage({ id, error });
  }
};
self.postMessage({ maxRadius: filter.maxRadius(), relaxed, webgl: 'webgl' in ways, decoder: 'decoder' in ways });
