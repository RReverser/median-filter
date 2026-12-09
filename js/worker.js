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

// Chosen once: a WebGL context that draws in hardware, if there is one, and
// whether `ImageDecoder` decodes each type, asked the first time it's met.
let webGl = filter.WebGl.create();
const decodable = new Map();
const canDecode = (type) => {
  if (!decodable.has(type)) {
    decodable.set(type, self.ImageDecoder ? ImageDecoder.isTypeSupported(type) : Promise.resolve(false));
  }
  return decodable.get(type);
};

self.onmessage = async ({ data: { id, imageData, bitmap, webgl, blob, radius, percentile } }) => {
  try {
    if (blob) {
      const output = await filterBlob(blob, webgl, radius, percentile);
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
// its colours, and filters it a strip at a time, or if `ImageDecoder` can't
// decode it, as a bitmap.
async function filterBlob(blob, webgl, radius, percentile) {
  if (!(await canDecode(blob.type))) {
    const bitmap = await createImageBitmap(blob, { premultiplyAlpha: 'none' });
    return filterBitmap(bitmap, webgl, radius, percentile);
  }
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

// Filters `bitmap`, and closes it, through WebGL if there's a context, or
// else through a canvas.
function filterBitmap(bitmap, webgl, radius, percentile) {
  if (webgl && webGl) {
    const output = webGl.filter(bitmap, radius, percentile);
    if (output) {
      bitmap.close();
      return output;
    }
    // The context was lost.
    webGl.free();
    webGl = undefined;
  }
  // Drawn into a canvas whose pixels stay in memory, for the filter to read
  // and write a strip at a time.
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  canvas.getContext('2d', { willReadFrequently: true }).drawImage(bitmap, 0, 0);
  bitmap.close();
  filter.percentileFilterCanvas(canvas, radius, percentile);
  return canvas.transferToImageBitmap();
}
