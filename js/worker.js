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

self.onmessage = async ({ data: { id, imageData, bitmap, webgl, blob, radius, percentile } }) => {
  try {
    if (blob) {
      const output = await filterBlob(blob, radius, percentile);
      self.postMessage({ id, output }, [output]);
      return;
    }
    if (bitmap) {
      const output = filterBitmap(bitmap, webgl, radius, percentile);
      self.postMessage({ id, output }, [output]);
      return;
    }
    const output = filter.percentileFilter(imageData, radius, percentile);
    self.postMessage({ id, output }, [output.data.buffer]);
  } catch (error) {
    self.postMessage({ id, error });
  }
};
self.postMessage({ maxRadius: filter.maxRadius(), relaxed });

// Decodes `blob`'s first image with `ImageDecoder`, without premultiplying
// its colours, and filters it a strip at a time.
async function filterBlob(blob, radius, percentile) {
  const decoder = new ImageDecoder({ data: blob.stream(), type: blob.type, premultiplyAlpha: 'none' });
  try {
    const { image } = await decoder.decode();
    try {
      return await filter.percentileFilterFrame(image, radius, percentile);
    } finally {
      image.close();
    }
  } finally {
    decoder.close();
  }
}

// Filters `bitmap`, and closes it, through WebGL, unless it draws in
// software, or else through a canvas.
function filterBitmap(bitmap, webgl, radius, percentile) {
  const output = webgl && filter.percentileFilterWebGl(bitmap, radius, percentile);
  if (output) {
    bitmap.close();
    return output;
  }
  // Drawn into a canvas whose pixels stay in memory, for the filter to read
  // and write a strip at a time.
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  canvas.getContext('2d', { willReadFrequently: true }).drawImage(bitmap, 0, 0);
  bitmap.close();
  filter.percentileFilterCanvas(canvas, radius, percentile);
  return canvas.transferToImageBitmap();
}
