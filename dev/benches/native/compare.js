// Times `MedianFilter::apply` or a strip filter natively at several
// revisions of the crate, in ABBA order, at several thread counts.
//
// Usage, from the repository root:
//
//   node dev/benches/native/compare.js --revs <rev,...> [--threads <n,...>] [--radii <r,...>] [--kinds <kind,...>] [--rounds <n>] [--native] [--out <file>]
//
// Each revision is checked out in a worktree of its own under
// `target/compare`, and built into a small program there that filters
// `dev/examples/rincon.png`, so revisions from before the program existed
// can be timed too. Kinds are `rgba8`, `gray8`, `gray16` and `rgba16`, the
// whole image converted so, filtered whole, or through a strip filter with
// `/strips`, such as `rgba8/strips`, which fills each strip it asks for with
// the image's next rows, as a decoder would, and reads every row it finishes,
// as an encoder would; and any of them followed by `@<width>`, such as
// `rgba8@300`, for the image's left `<width>` columns, which leave fewer
// columns of tiles than a machine has threads. `--threads` sets `RAYON_NUM_THREADS` for each
// count in turn, the machine's own count by default. `--native` builds for
// this processor (`-C target-cpu=native`). `--chrome` builds for Emscripten
// instead, and runs each program in headless Chrome through emrun, as the
// Emscripten tests do, which needs Emscripten's environment loaded.
//
// Each kind and radius is timed after a run of its own to warm up, as
// `dev/benches/wasm/run.js` does.
//
// Each round times every revision in order and then in reverse, so that none
// gains from its place or from a trend over the run. Every run is printed and
// appended to `--out` (`target/compare/results.txt` by default) as it ends, as
// `threads revision kind radius milliseconds`, so a run can be stopped without
// losing what it collected. At the end it prints the median of each, and its
// ratio to the first revision's.
import { execFileSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { parseArgs } from 'node:util';

const root = path.resolve(import.meta.dirname, '../../..');
const { values: options } = parseArgs({
  options: {
    revs: { type: 'string' },
    threads: { type: 'string', default: String(os.availableParallelism()) },
    radii: { type: 'string', default: '10,25,50,100,124' },
    kinds: { type: 'string', default: 'rgba8,gray8,gray16' },
    rounds: { type: 'string', default: '4' },
    native: { type: 'boolean', default: false },
    chrome: { type: 'boolean', default: false },
    out: { type: 'string', default: path.join(root, 'target/compare/results.txt') },
  },
});
if (!options.revs) throw new Error('--revs is required, such as --revs main,HEAD');
const revs = options.revs.split(',');
const threads = options.threads.split(',');
const rounds = Number(options.rounds);
const compare = path.join(root, 'target/compare');
fs.mkdirSync(compare, { recursive: true });

const git = (...args) => execFileSync('git', args, { cwd: root, encoding: 'utf8' }).trim();

// The program each revision is built into.
const program = `use median_filter::MedianFilter;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // In a browser, which has no environment to set RAYON_NUM_THREADS in.
    if let Some(threads) = args.get(3) {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads.parse().expect("a thread count"))
            .build_global()
            .expect("the thread pool");
    }
    let image = image::open(&args[0]).expect("the example image");
    for radius in args[1].split(',').map(|r| r.parse::<u32>().expect("a radius")) {
        let filter = MedianFilter::new(radius).expect("a radius the filter takes");
        for kind in args[2].split(',') {
            let (name, width) = match kind.split_once('@') {
                Some((name, width)) => (name, width.parse().expect("a width")),
                None => (kind, image.width()),
            };
            let image = image.crop_imm(0, 0, width, image.height());
            // Times filtering the image, converted by the method given.
            macro_rules! time {
                ($convert:ident) => {{
                    let mut image = image.$convert();
                    let start = Instant::now();
                    filter.apply(&mut image);
                    std::hint::black_box(&image);
                    start.elapsed().as_secs_f64() * 1e3
                }};
            }
            // Times filtering the image, converted by the method given, through
            // a strip filter: each strip it asks for is filled with the image's
            // next rows, as a decoder would, and committed, and every finished
            // row is read, as an encoder would.
            macro_rules! strips {
                ($convert:ident, $pixel:ty) => {{
                    let source = image.$convert();
                    let row_len = source.as_raw().len() / source.height() as usize;
                    let start = Instant::now();
                    let mut strips = filter.strips::<$pixel>(source.width(), source.height());
                    let mut y = 0;
                    loop {
                        let mut strip = strips.next_strip();
                        let rows = strip.height() as usize;
                        if rows == 0 {
                            break;
                        }
                        strip.copy_from_slice(&source.as_raw()[y * row_len..(y + rows) * row_len]);
                        y += rows;
                        for rows in strips.commit().wait() {
                            std::hint::black_box(&*rows);
                        }
                    }
                    start.elapsed().as_secs_f64() * 1e3
                }};
            }
            let time = || match name {
                "rgba8" => time!(to_rgba8),
                "gray8" => time!(to_luma8),
                "gray16" => time!(to_luma16),
                "rgba16" => time!(to_rgba16),
                "rgba8/strips" => strips!(to_rgba8, image::Rgba<u8>),
                "gray8/strips" => strips!(to_luma8, image::Luma<u8>),
                "gray16/strips" => strips!(to_luma16, image::Luma<u16>),
                "rgba16/strips" => strips!(to_rgba16, image::Rgba<u16>),
                _ => panic!("unknown kind {name}"),
            };
            // A run to warm up first, which pays for what the filter does only
            // once: in a browser, compiling the code this kind and radius use,
            // and growing memory for their buffers.
            time();
            let ms = time();
            println!("{kind} {radius} {ms:.1}");
        }
    }
}
`;

// Checks out and builds each revision, and returns its program's path.
const build = (rev) => {
  const commit = git('rev-parse', '--short', `${rev}^{commit}`);
  const worktree = path.join(compare, commit);
  if (!fs.existsSync(worktree)) git('worktree', 'add', '--detach', worktree, commit);
  const crate = path.join(compare, `${commit}-program`);
  fs.mkdirSync(path.join(crate, 'src'), { recursive: true });
  fs.writeFileSync(
    path.join(crate, 'Cargo.toml'),
    `[package]
name = "compare"
version = "0.0.0"
edition = "2024"
publish = false

[dependencies]
median-filter = { path = ${JSON.stringify(worktree)} }
image = { version = "0.25", default-features = false, features = ["png"] }
rayon = "1"

[workspace]
`,
  );
  fs.writeFileSync(path.join(crate, 'src/main.rs'), program);
  const target = path.join(crate, 'target');
  const env = { ...process.env, CARGO_TARGET_DIR: target };
  const args = ['build', '--release'];
  if (options.chrome) {
    // The flags `.cargo/config.toml` gives the tests and benchmarks, but for
    // the image, which is embedded from where it is: cargo copies the
    // program's JavaScript and Wasm files out of its build directory, but not
    // a preloaded file's.
    args.push('--target', 'wasm32-unknown-emscripten');
    env.RUSTFLAGS = [
      '-C target-feature=+atomics,+bulk-memory,+simd128,+relaxed-simd',
      '-C link-arg=-sWASM_BINDGEN',
      '-C link-arg=-Wno-experimental',
      '-C link-arg=-pthread',
      '-C link-arg=-sPROXY_TO_PTHREAD',
      '-C link-arg=-sEXIT_RUNTIME',
      '-C link-arg=-sALLOW_MEMORY_GROWTH',
      '-C link-arg=-sMAXIMUM_MEMORY=4GB',
      '-C link-arg=-sWASMFS',
      `-C link-arg=--embed-file=${image.replaceAll('\\', '/')}@/examples/rincon.png`,
      '-C link-arg=-sSTACK_SIZE=8MB',
    ].join(' ');
  } else if (options.native) {
    env.RUSTFLAGS = `${env.RUSTFLAGS ?? ''} -C target-cpu=native`.trim();
  }
  console.log(`building ${rev} (${commit})`);
  const result = spawnSync('cargo', args, { cwd: crate, env, stdio: 'inherit' });
  if (result.status !== 0) throw new Error(`building ${rev} failed`);
  return options.chrome
    ? path.join(target, 'wasm32-unknown-emscripten', 'release', 'compare.js')
    : path.join(target, 'release', process.platform === 'win32' ? 'compare.exe' : 'compare');
};
const image = path.join(root, 'dev/examples/rincon.png');
const programs = revs.map(build);

// Runs `program` on `count` threads, natively, or in headless Chrome through
// emrun, which opens `dev/emrun.html` with the program and its arguments, as
// for the Emscripten tests.
const run = (program, count) => {
  if (!options.chrome) {
    return spawnSync(program, [image, options.radii, options.kinds], {
      env: { ...process.env, RAYON_NUM_THREADS: count },
      encoding: 'utf8',
    });
  }
  // Paths with forward slashes, which emrun keeps on Windows, where it drops
  // backslashes from the browser's arguments. The page loads the program by
  // its path from the root that emrun serves, as a URL.
  const slashes = (file) => file.replaceAll('\\', '/');
  const programUrl = `/${slashes(path.relative(path.parse(program).root, program))}`;
  const profile = slashes(path.join(os.tmpdir(), 'median-filter-compare-chrome'));
  // A command line rather than arguments: emrun is a batch file on Windows,
  // which only a shell runs.
  const command = [
    'emrun',
    '--browser=chrome',
    `"--browser-args=--headless --no-sandbox --log-level=3 --user-data-dir=${profile}"`,
    '--kill-exit',
    '--timeout=600',
    '--hostname=localhost',
    '--serve-root=/',
    `"${slashes(path.join(root, 'dev/emrun.html'))}"`,
    '--',
    `"${programUrl}"`,
    '/examples/rincon.png',
    options.radii,
    options.kinds,
    count,
  ].join(' ');
  return spawnSync(command, { shell: true, encoding: 'utf8' });
};

// ABBA, or ABCCBA: each revision as often early as late in each round.
const order = [...revs.keys(), ...[...revs.keys()].reverse()];
const results = [];
for (let round = 0; round < rounds; round++) {
  for (const count of threads) {
    for (const i of order) {
      const result = run(programs[i], count);
      if (result.status !== 0) throw new Error(`${revs[i]} failed: ${result.stdout}${result.stderr}`);
      // emrun prints lines of its own around the program's.
      const lines = result.stdout.split('\n').filter((line) => /^\S+ \d+ [\d.]+$/.test(line.trim()));
      if (lines.length !== options.kinds.split(',').length * options.radii.split(',').length) {
        throw new Error(`${revs[i]} printed ${lines.length} results: ${result.stdout}${result.stderr}`);
      }
      for (const line of lines) {
        const [kind, radius, ms] = line.trim().split(' ');
        results.push({ threads: count, rev: i, kind, radius, ms: Number(ms) });
        const record = `${count} ${revs[i]} ${kind} ${radius} ${ms}`;
        console.log(`round ${round + 1}/${rounds}: ${record}`);
        fs.appendFileSync(options.out, `${record}\n`);
      }
    }
  }
}

const median = (values) => values.toSorted((a, b) => a - b)[values.length >> 1];
console.log(`medians of ${2 * rounds} runs each, in ms, with each revision's ratio to ${revs[0]}'s`);
for (const count of threads) {
  for (const kind of options.kinds.split(',')) {
    for (const radius of options.radii.split(',')) {
      const medians = revs.map((_, i) =>
        median(
          results
            .filter((r) => r.threads === count && r.rev === i && r.kind === kind && r.radius === radius)
            .map((r) => r.ms),
        ),
      );
      const columns = medians.map((ms, i) => `${revs[i]} ${ms.toFixed(1)}${i ? ` (${(ms / medians[0]).toFixed(3)})` : ''}`);
      console.log(`threads ${count} ${kind} r=${radius}: ${columns.join(' | ')}`);
    }
  }
}
