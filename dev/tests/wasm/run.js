// Checks the JavaScript bindings in Chromium against a native result.
//
// Usage: node dev/tests/wasm/run.js [--no-relaxed-simd], from the
// repository root, after `pnpm build`. Chromium has relaxed SIMD, so
// `--no-relaxed-simd` makes the feature detection say it hasn't, to test the
// build without it. Needs the packages in `package.json` and
// `js/package.json`, and Google Chrome.
import path from 'node:path';
import { chromium } from 'playwright';
import { serve } from './serve.js';

const root = path.resolve(import.meta.dirname, '../../..');
const relaxed = !process.argv.includes('--no-relaxed-simd');
const detect = '/js/node_modules/wasm-feature-detect/dist/esm/index.js';

const server = await serve({ '/': root });
const browser = await chromium.launch({ channel: 'chrome' });
const page = await browser.newPage();
page.on('pageerror', (error) => console.log('page error:', error.message));
if (!relaxed) {
  await page.route(`**${detect}`, (route) =>
    route.fulfill({
      contentType: 'text/javascript',
      body: `export * from '${detect}?real'; export const relaxedSimd = async () => false;`,
    }),
  );
}
// Which build the page loads, to check the detection's choice.
const builds = new Set();
page.context().on('request', (request) => {
  const build = new URL(request.url()).pathname.match(/^\/js\/(pkg|pkg-relaxed)\/median_filter_js\.js$/);
  if (build) builds.add(build[1]);
});
await page.goto(`${server.origin}/dev/tests/wasm/index.html`);
const result = await page
  .waitForFunction(() => window.results, null, { timeout: 10 * 60 * 1000 })
  .then((handle) => handle.jsonValue());
await browser.close();
server.close();

if (result.error) throw new Error(result.error);
const expected = relaxed ? 'pkg-relaxed' : 'pkg';
console.log(`cross-origin isolated: ${result.isolated}, ${result.threads} threads, loaded ${[...builds]}, drew through ${result.usedWebGl ? "WebGL 2" : "2D"}`);
if (builds.size !== 1 || !builds.has(expected)) throw new Error(`expected only ${expected} to load`);
if (result.differing) throw new Error(`${result.differing} samples differ from rincon.out.png`);
if (result.differing2d) throw new Error(`${result.differing2d} samples differ between a 2D canvas and a new one`);
if (result.differingWebGl === null) console.log("WebGL 2 is unavailable");
else if (result.differingWebGl) throw new Error(`${result.differingWebGl} samples differ between a WebGL 2 canvas and a new one`);
if (result.differingBitmap) throw new Error(`${result.differingBitmap} samples differ between the ImageBitmap and ImageData outputs`);
if (!result.bitmapOpen) throw new Error("the ImageBitmap given was closed");
if (result.differingBlob) throw new Error(`${result.differingBlob} samples differ between the Blob and ImageData outputs`);
if (result.differingImg) throw new Error(`${result.differingImg} samples differ between the <img> and ImageData outputs`);
if (!result.sizeFits) throw new Error("a canvas wasn't resized to the image");
if (result.abortedBefore !== "rejected") throw new Error(`a signal aborted before the filter started: ${result.abortedBefore}`);
if (result.abortedWhile !== "rejected") throw new Error(`a signal aborted while filtering: ${result.abortedWhile}`);
console.log(`stopped ${result.stopMs.toFixed(1)} ms after an abort, where a whole run takes ${result.runMs.toFixed(0)} ms`);
if (result.differingAgain) throw new Error(`${result.differingAgain} samples differ after the aborted runs`);
if (result.differingVideoFrame === null) console.log('VideoFrame is unavailable');
else {
  if (result.differingVideoFrame) throw new Error(`${result.differingVideoFrame} samples differ between the VideoFrame and ImageData outputs`);
  if (result.abortedVideoFrame !== 'rejected') throw new Error(`a VideoFrame filter aborted while filtering: ${result.abortedVideoFrame}`);
}
if (result.openFrames) throw new Error(`${result.openFrames} VideoFrames were left open`);
console.log("ok");
