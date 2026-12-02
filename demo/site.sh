#!/bin/sh
# Assembles the demo into `_site/`, which CI publishes on the `site` branch
# for Cloudflare Pages, after `js/build.sh`: the files the page loads, at the
# same paths as in the repository, with `_headers` for cross-origin isolation
# and `_redirects` from the root to the page. Run from the repository root.
set -eu

rm -rf _site
mkdir -p _site/demo _site/examples _site/js
cp demo/_headers demo/_redirects _site/
cp demo/index.html _site/demo/
cp js/index.js js/worker.js _site/js/
cp -r pkg pkg-relaxed _site/
cp examples/rincon.png _site/examples/
