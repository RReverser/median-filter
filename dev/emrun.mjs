// Runs a test or benchmark binary in Chrome through Emscripten's `emrun`,
// as cargo's runner for `wasm32-unknown-emscripten`; see `.cargo/config.toml`.
//
// emrun opens the binary through `emrun.html`, prints what the page sends
// back, exits with the page's exit code, and then closes Chrome. It serves
// the whole filesystem, since cargo passes the binary's JavaScript file by
// its absolute path, so only to this machine: emrun listens on every
// interface otherwise. It also sends the headers that threads need.
//
// Chrome runs without a window, and without its sandbox, which can't start
// as root, as on cloud machines and in containers. It logs only fatal errors,
// as it otherwise prints dozens among the output, and one more for each line.
// It keeps one profile in `target/chrome` rather than make a new one each
// run, which it can't delete when emrun closes it, and the benchmarks save
// Criterion's results in that profile's origin private file system for the
// next run to compare with. The path is absolute, because emrun starts Chrome
// from the root it serves, and has forward slashes, because emrun splits the
// browser's arguments as a POSIX shell does, where backslashes escape.
import { spawnSync } from 'node:child_process';
import { resolve } from 'node:path';

const profile = resolve('target/chrome').replaceAll('\\', '/');
const { status, error } = spawnSync(
  'emrun',
  [
    '--browser=chrome',
    `--browser-args=--headless --no-sandbox --log-level=3 --user-data-dir=${profile}`,
    '--kill-exit',
    '--hostname=localhost',
    '--serve-root=/',
    'emrun.html',
    '--',
    ...process.argv.slice(2),
  ],
  { stdio: 'inherit' },
);
if (error) throw error;
process.exit(status);
