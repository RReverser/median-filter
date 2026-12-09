// Times the JavaScript bindings in Chromium, alone or against a baseline.
//
// Usage, from the repository root, after `pnpm build`:
//
//   node dev/benches/wasm/run.js [--baseline <dir>] [--sources <source,...>] [--format png|jpeg] [--context 2d] [--rounds <n>] [--runs <n>] [--radii <r,...>]
//
// Times `percentileFilter` from `js/index.js` on `dev/examples/rincon.png`,
// as RGBA `ImageData` read from a canvas, drawn into another, and prints the
// median time at each radius, and the most memory the page's renderer process
// held: its peak resident set, from a memory dump of Chrome's, or on Windows,
// where that's always 0, its peak working set, from Windows, with the
// page's own memory and its workers', their JavaScript, Wasm and 2D canvases,
// but not what WebGL holds in the GPU process. Each visit to
// the page runs in a browser of its own, so that the peak is the page's
// alone, and times `--runs` runs at each radius, after one to warm up. With
// `--baseline`, a checkout of another revision, after its own `pnpm build`,
// is timed the same way in ABBA order, `--rounds` times, and the ratio of the
// two printed, with whether their outputs match. With `--sources`, each build
// is timed giving `percentileFilter` each of the sources `index.html` lists
// in turn, the same way, and each compared with the first. With
// `--format jpeg`, the image is encoded as a JPEG first, and all of them
// given that. With `--context 2d`, a filter that draws into a canvas is given
// one with a 2D context, rather than the context it would pick.
//
// Each build is timed in a browser of its own, opened and closed in turn, so
// that the builds' thread pools never share the processor. Needs the
// packages in `package.json`, and Google Chrome.
import { execFileSync } from 'node:child_process';
import path from 'node:path';
import { parseArgs } from 'node:util';
import { chromium } from 'playwright';
import { serve } from '../../tests/wasm/serve.js';

const root = path.resolve(import.meta.dirname, '../../..');
const { values: options } = parseArgs({
  options: {
    baseline: { type: 'string' },
    sources: { type: 'string' },
    rounds: { type: 'string', default: '1' },
    runs: { type: 'string', default: '5' },
    radii: { type: 'string', default: '3,5,10,25,50,100' },
    format: { type: 'string', default: 'png' },
    context: { type: 'string', default: '' },
  },
});
const rounds = Number(options.rounds);

// Each source in each build, the baseline's first.
const sources = (options.sources ?? 'imagedata').split(',');
const checkouts = [
  ...(options.baseline ? [{ name: 'baseline', root: '/baseline/' }] : []),
  { name: 'current', root: '/' },
];
const builds = checkouts.flatMap((checkout) =>
  sources.map((source) => ({
    name: [checkouts.length > 1 && checkout.name, sources.length > 1 && source].filter(Boolean).join(' ') || 'current',
    root: checkout.root,
    source,
  })),
);
const mounts = { '/': root };
if (options.baseline) mounts['/baseline/'] = path.resolve(options.baseline);
const server = await serve(mounts);

// The largest peak resident set, in bytes, of `browser`'s renderer
// processes, from a memory dump of Chrome's, which it takes on any system.
const rendererPeak = async (browser) => {
  const cdp = await browser.newBrowserCDPSession();
  const events = [];
  cdp.on('Tracing.dataCollected', ({ value }) => events.push(...value));
  const complete = new Promise((resolve) => cdp.once('Tracing.tracingComplete', resolve));
  await cdp.send('Tracing.start', {
    traceConfig: {
      includedCategories: ['disabled-by-default-memory-infra'],
      excludedCategories: ['*'],
      memoryDumpConfig: { triggers: [] },
    },
  });
  // Reports failure, after waiting 15 s for the thread pool's workers, which
  // block waiting for work and so can't add their part, even once
  // terminated. The processes' totals are there.
  await cdp.send('Tracing.requestMemoryDump', { levelOfDetail: 'background' });
  await cdp.send('Tracing.end');
  await complete;
  const renderers = new Set(
    events.filter(({ name, args }) => name === 'process_name' && args.name === 'Renderer').map(({ pid }) => pid),
  );
  // Chrome on Windows reports every peak as 0, and Windows keeps it as the
  // process's peak working set instead.
  if (process.platform === 'win32') {
    const command = `(Get-Process -Id ${[...renderers].join(',')}).PeakWorkingSet64`;
    const peaks = execFileSync('powershell.exe', ['-NoProfile', '-Command', command], { encoding: 'utf8' })
      .trim()
      .split(/\s+/)
      .map(Number);
    if (!peaks.length || !peaks.every((peak) => peak > 0)) {
      throw new Error(`Windows gave the renderers' peak working sets as ${peaks}`);
    }
    return Math.max(...peaks);
  }
  const peaks = events
    .filter(({ pid, args }) => renderers.has(pid) && args?.dumps?.process_totals?.peak_resident_set_size)
    .map(({ args }) => parseInt(args.dumps.process_totals.peak_resident_set_size, 16));
  if (!peaks.length || !peaks.every((peak) => peak > 0)) {
    throw new Error(`Chrome's memory dump gave the renderers' peak resident sets as ${peaks}`);
  }
  return Math.max(...peaks);
};

// Times a build's runs at each radius in a new browser.
const visit = async (build) => {
  const browser = await chromium.launch({ channel: 'chrome' });
  const page = await browser.newPage();
  // An error the page can't catch, as in the thread pool, ends the visit, rather
  // than leave it waiting.
  page.on('pageerror', (error) => {
    console.log('page error:', error.message);
    browser.close();
  });
  const query = new URLSearchParams({
    root: build.root,
    source: build.source,
    format: options.format,
    context: options.context,
    radii: options.radii,
    runs: options.runs,
  });
  await page.goto(`${server.origin}/dev/benches/wasm/index.html?${query}`);
  const result = await page
    .waitForFunction(() => window.results, null, { timeout: 30 * 60 * 1000 })
    .then((handle) => handle.jsonValue());
  result.memory = await rendererPeak(browser);
  await browser.close();
  if (result.error) throw new Error(result.error);
  return result;
};

// ABBA, or ABCCBA: each build as often early as late in each round, so that
// none gains from its place or from a trend over the run.
const indices = builds.map((_, i) => i);
const order = builds.length > 1 ? [...indices, ...indices.toReversed()] : [0];
const results = builds.map(() => []);
for (let round = 0; round < rounds; round++) {
  for (const i of order) {
    const result = await visit(builds[i]);
    results[i].push(result);
    const times = result.lines.map(({ radius, times }) => `r=${radius} ${times.map((time) => time.toFixed(1)).join(', ')} ms`);
    console.log(`round ${round + 1}/${rounds}, ${builds[i].name}: ${times.join(' | ')}`);
  }
}
server.close();

const [first] = results[0];
const runs = results[0].length * Number(options.runs);
console.log(`${first.size.join('×')} RGBA, ${first.threads} threads, medians of ${runs} runs`);
const median = (values) => values.toSorted((a, b) => a - b)[values.length >> 1];
const ms = (time) => `${time.toFixed(1).padStart(7)} ms`;
let differ = false;
first.lines.forEach(({ radius }, line) => {
  const medians = results.map((visits) => median(visits.flatMap(({ lines }) => lines[line].times)));
  const columns = medians.map((time, i) => `${builds[i].name} ${ms(time)}`);
  for (let i = 1; i < builds.length; i++) {
    const same = results[0][0].lines[line].hash === results[i][0].lines[line].hash;
    differ ||= !same;
    columns.push(`${builds[i].name}/${builds[0].name} ${(medians[i] / medians[0]).toFixed(3)}${same ? '' : ' OUTPUT DIFFERS'}`);
  }
  console.log(`r=${String(radius).padEnd(3)} ${columns.join(' | ')}`);
});
const mib = (bytes) => `${(bytes / 2 ** 20).toFixed(1)} MiB`;
const memory = results.map((visits) => median(visits.map(({ memory }) => memory)));
console.log(`renderer's peak memory: ${memory.map((bytes, i) => `${builds[i].name} ${mib(bytes)}`).join(', ')}`);
if (differ) process.exitCode = 1;
