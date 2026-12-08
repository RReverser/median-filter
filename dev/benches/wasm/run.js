// Times the JavaScript bindings in Chromium, alone or against a baseline.
//
// Usage, from the repository root, after `pnpm build`:
//
//   node dev/benches/wasm/run.js [--baseline <dir>] [--rounds <n>] [--runs <n>] [--radii <r,...>]
//
// Times `percentileFilter` from `js/index.js` on `dev/examples/rincon.png`,
// as RGBA `ImageData`, and prints the median time at each radius and how much
// memory the filter's workers held. Each visit to the page times `--runs`
// runs at each radius, after one to warm up. With `--baseline`, a checkout of
// another revision, after its own `pnpm build`, is timed the same way in ABBA
// order, `--rounds` times, and the ratio of the two printed, with whether
// their outputs match.
//
// Each build is timed in a page of its own, opened and closed in turn, so
// that the builds' thread pools never share the processor. Needs the
// packages in `package.json`, and Google Chrome.
import path from 'node:path';
import { parseArgs } from 'node:util';
import { chromium } from 'playwright';
import { serve } from '../../tests/wasm/serve.js';

const root = path.resolve(import.meta.dirname, '../../..');
const { values: options } = parseArgs({
  options: {
    baseline: { type: 'string' },
    rounds: { type: 'string', default: '1' },
    runs: { type: 'string', default: '5' },
    radii: { type: 'string', default: '3,5,10,25,50,100' },
  },
});
const rounds = Number(options.rounds);

const builds = [{ name: 'current', root: '/' }];
const mounts = { '/': root };
if (options.baseline) {
  builds.unshift({ name: 'baseline', root: '/baseline/' });
  mounts['/baseline/'] = path.resolve(options.baseline);
}
const server = await serve(mounts);
// Measures memory right away, rather than at the next garbage collection.
const browser = await chromium.launch({
  channel: 'chrome',
  args: ['--enable-blink-features=ForceEagerMeasureMemory'],
});

// Times a build's runs at each radius in a new page.
const visit = async (build) => {
  const page = await browser.newPage();
  page.on('pageerror', (error) => console.log('page error:', error.message));
  const query = new URLSearchParams({ root: build.root, radii: options.radii, runs: options.runs });
  await page.goto(`${server.origin}/dev/benches/wasm/index.html?${query}`);
  const result = await page
    .waitForFunction(() => window.results, null, { timeout: 30 * 60 * 1000 })
    .then((handle) => handle.jsonValue());
  await page.close();
  if (result.error) throw new Error(result.error);
  return result;
};

// ABBA: the baseline first and last in each round, so that neither gains
// from going first or from a trend over the run.
const order = builds.length === 2 ? [0, 1, 1, 0] : [0];
const results = builds.map(() => []);
for (let round = 0; round < rounds; round++) {
  for (const i of order) {
    const result = await visit(builds[i]);
    results[i].push(result);
    const times = result.lines.map(({ radius, times }) => `r=${radius} ${times.map((time) => time.toFixed(1)).join(', ')} ms`);
    console.log(`round ${round + 1}/${rounds}, ${builds[i].name}: ${times.join(' | ')}`);
  }
}
await browser.close();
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
  if (builds.length === 2) {
    const same = results[0][0].lines[line].hash === results[1][0].lines[line].hash;
    differ ||= !same;
    columns.push(`current/baseline ${(medians[1] / medians[0]).toFixed(3)}`, same ? 'same output' : 'OUTPUT DIFFERS');
  }
  console.log(`r=${String(radius).padEnd(3)} ${columns.join(' | ')}`);
});
const mib = (bytes) => `${(bytes / 2 ** 20).toFixed(1)} MiB`;
const memory = results.map((visits) => median(visits.map(({ memory }) => memory)));
console.log(`workers' memory: ${memory.map((bytes, i) => `${builds[i].name} ${mib(bytes)}`).join(', ')}`);
if (differ) process.exitCode = 1;
