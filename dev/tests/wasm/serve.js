// Serves directories over HTTP with cross-origin isolation, which the
// module's shared memory needs, for the scripts that run the JavaScript
// bindings in Chromium.
import http from 'node:http';
import sirv from 'sirv';

/**
 * Starts a server on a free local port that serves each directory of
 * `mounts` under its URL prefix, such as `{ '/': root }`, the longest
 * matching prefix first. Resolves to its address, such as
 * `http://127.0.0.1:1234`, and a function that stops it.
 *
 * @param {Record<string, string>} mounts
 * @returns {Promise<{ origin: string, close: () => void }>}
 */
export async function serve(mounts) {
  const handlers = Object.entries(mounts)
    .sort(([a], [b]) => b.length - a.length)
    .map(([prefix, dir]) => ({
      prefix,
      handler: sirv(dir, {
        dev: true,
        setHeaders(response) {
          response.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
          response.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
        },
      }),
    }));
  const server = http.createServer((request, response) => {
    const notFound = () => response.writeHead(404).end();
    const mount = handlers.find(({ prefix }) => request.url.startsWith(prefix));
    if (!mount) {
      notFound();
      return;
    }
    request.url = `/${request.url.slice(mount.prefix.length).replace(/^\//, '')}`;
    mount.handler(request, response, notFound);
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  return { origin: `http://127.0.0.1:${server.address().port}`, close: () => server.close() };
}
