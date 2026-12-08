// Copyright 2025-2026 Ingvar Stepanyan
// Copyright 2025 Google LLC
//
// Ported to WGSL from Google's CUDA implementation
// (`fast_isotropic_median_filter_cuda.cu`) and modified by Ingvar Stepanyan.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// One workgroup filters one channel of one output tile, from the input tile
// around it, a radius wider on each side. `src/webgpu.rs` describes how this
// differs from the CUDA code. The host replaces the `{{...}}` placeholders
// with constants, so that workgroup arrays get fixed sizes and loops fixed
// counts.

// Threads per workgroup: the most WebGPU promises.
const WORKGROUP: u32 = {{WORKGROUP}}u;
// Bits per sample: 8 or 16.
const SAMPLE_BITS: u32 = {{SAMPLE_BITS}}u;
const WORD_BITS: u32 = 32u;
const SAMPLES_PER_WORD: u32 = WORD_BITS / SAMPLE_BITS;
// Distinct sample values, the size of the counting sort's table.
const NUM_BINS: u32 = 1u << SAMPLE_BITS;
// Whether the sort finds the range of the tile's values first, to skip the
// table's other entries: worth a pass over the tile only where the table
// holds several entries per thread, as with 16-bit samples, not 8-bit.
const TRACK_RANGE: bool = NUM_BINS > WORKGROUP;
// Side of an output tile, a multiple of the seed grid's.
const OUT_TILE: u32 = {{OUT_TILE}}u;
// log2 of the pixels in an omnigram block, the unit a pivot steps by.
const SHIFT: u32 = {{SHIFT}}u;
const BLOCK: u32 = 1u << SHIFT;
// Words of a block's window bitmask.
const BLOCK_WORDS: u32 = BLOCK / WORD_BITS;
// Bits of each of an omnigram coordinate's halves, `y` above `x`. They're
// positions in an input tile, not samples, so they don't follow `SAMPLE_BITS`:
// the largest input tile needs more than 8, and as a coordinate takes a word
// either way, half a word each costs nothing more.
const COORD_BITS: u32 = WORD_BITS / 2u;
// Seed pixels, solved from scratch, on a grid, from which windows move left and
// right to fill in the seed rows, then up and down. As tiles grow, so do the
// gaps between seeds, and the seed rows are fewer.
const SEEDS: vec2<u32> = vec2<u32>({{SEED_COLUMNS}}u, {{SEED_ROWS}}u);
const NUM_SEEDS: u32 = SEEDS.x * SEEDS.y;
const SPACING: vec2<u32> = OUT_TILE / SEEDS;
const SEED_OFFSET: vec2<u32> = SPACING / 2u;

struct Dims {
    // The image's width and height, in pixels.
    image_size: vec2<u32>,
    // Samples per pixel, alpha included.
    channels: u32,
    // Side of an input tile: OUT_TILE + 2 * radius.
    in_tile: u32,
    // Pixels of an input tile that some window covers: the omnigram's length.
    elements: u32,
    // `elements` rounded up to whole blocks, a tile's stride in `values` and
    // `omnigram`.
    stride: u32,
    // Output tiles in a row of the image.
    tile_columns: u32,
    // The first tile of this dispatch: workgroup (i, c) filters channel c of
    // tile `tile_base + i`, with slot `c * num_workgroups.x + i` of the
    // scratch buffers.
    tile_base: u32,
    // Squared distance from a window's center to its farthest pixel.
    threshold: i32,
    // One-based rank of the result within a window.
    rank: u32,
    // Omnigram blocks, rounded up.
    num_blocks: u32,
    // A tile's stride in `scratch`.
    scratch_stride: u32,
}

@group(0) @binding(0) var<uniform> dims: Dims;
// Each window row's inset from the window's bounding square, top to bottom.
@group(0) @binding(1) var<storage, read> insets: array<i32>;
// The image's samples, packed into words.
@group(0) @binding(2) var<storage, read> input: array<u32>;
// The filtered samples, one per word, where the image's are.
@group(0) @binding(3) var<storage, read_write> output: array<u32>;
// Per tile: the counting sort's table, then the seed pixels' histograms.
@group(0) @binding(4) var<storage, read_write> scratch: array<atomic<u32>>;
// Per tile: the sorted values, the reverse map from ordinals to values.
@group(0) @binding(5) var<storage, read_write> values: array<u32>;
// Per tile: the sorted pixels' coordinates.
@group(0) @binding(6) var<storage, read_write> omnigram: array<u32>;
// Per tile: the ordinal block of each input tile pixel.
@group(0) @binding(7) var<storage, read_write> ordinal: array<u32>;

// The seed rows' pivots and counts.
var<workgroup> row_pivots: array<u32, SEEDS.y * OUT_TILE>;
var<workgroup> row_counts: array<u32, SEEDS.y * OUT_TILE>;
var<workgroup> partial_sums: array<u32, WORKGROUP>;
// The tile's lowest and highest values.
var<workgroup> lowest: atomic<u32>;
var<workgroup> highest: atomic<u32>;

// The sample of input tile pixel `pixel` in channel `channel`, or zero beyond
// the image's edges, which the image isn't padded with.
fn read_input(in_origin: vec2<i32>, pixel: vec2<u32>, channel: u32) -> u32 {
    let at = in_origin + vec2<i32>(pixel);
    if any(at < vec2<i32>(0)) || any(vec2<u32>(at) >= dims.image_size) {
        return 0u;
    }
    let index = (u32(at.y) * dims.image_size.x + u32(at.x)) * dims.channels + channel;
    return extractBits(input[index / SAMPLES_PER_WORD], index % SAMPLES_PER_WORD * SAMPLE_BITS, SAMPLE_BITS);
}

fn pack_coord(pixel: vec2<u32>) -> u32 {
    return insertBits(pixel.x, pixel.y, COORD_BITS, COORD_BITS);
}

fn unpack_coord(coord: u32) -> vec2<u32> {
    return vec2<u32>(extractBits(coord, 0u, COORD_BITS), extractBits(coord, COORD_BITS, COORD_BITS));
}

// Whether the omnigram coordinate `coord` is in the window centered on
// `center`.
fn in_circle(coord: u32, center: vec2<i32>) -> bool {
    let d = vec2<i32>(unpack_coord(coord)) - center;
    return dot(d, d) <= dims.threshold;
}

// Position of the `n`th set bit of `mask`, counting from 1.
// Narrows the search to the half of the remaining bits that holds it, as many
// times as halving a word takes, whatever `n`.
fn nth_set_bit(mask: u32, n: u32) -> u32 {
    var position = 0u;
    var k = n;
    for (var width = WORD_BITS / 2u; width > 0u; width >>= 1u) {
        let lower = countOneBits(extractBits(mask, position, width));
        let above = k > lower;
        position += select(0u, width, above);
        k -= select(0u, lower, above);
    }
    return position;
}

// Where window `center`'s pixels in omnigram block `block` are, as a bitmask.
fn block_bits(base: u32, block: u32, center: vec2<i32>) -> array<u32, BLOCK_WORDS> {
    var bits: array<u32, BLOCK_WORDS>;
    let start = base + (block << SHIFT);
    for (var w = 0u; w < BLOCK_WORDS; w++) {
        var mask = 0u;
        for (var b = 0u; b < WORD_BITS; b++) {
            mask |= u32(in_circle(omnigram[start + w * WORD_BITS + b], center)) << b;
        }
        bits[w] = mask;
    }
    return bits;
}

fn popcount_bits(bits: array<u32, BLOCK_WORDS>) -> u32 {
    var total = 0u;
    for (var w = 0u; w < BLOCK_WORDS; w++) {
        total += countOneBits(bits[w]);
    }
    return total;
}

// Position of the `n`th set bit of a block's bitmask, counting from 1.
fn nth_in_block(bits: array<u32, BLOCK_WORDS>, n: u32) -> u32 {
    var k = n;
    var word = 0u;
    for (; word < BLOCK_WORDS - 1u; word++) {
        let ones = countOneBits(bits[word]);
        if k <= ones {
            break;
        }
        k -= ones;
    }
    return word * WORD_BITS + nth_set_bit(bits[word], k);
}

// The crate's `search_up_down`: after a window moves and `count` holds how
// many of its pixels are in blocks below `pivot`, scans the omnigram's blocks
// from the pivot towards the one with the result, and returns the result's
// value. Leaves the pivot at that block and the count at the window's pixels
// below it, so the next window's search takes that block first if it goes
// up, and the one below if it goes down.
fn solve(base: u32, center: vec2<i32>, pivot: ptr<function, u32>, count: ptr<function, u32>) -> u32 {
    let rank = dims.rank;
    var bits: array<u32, BLOCK_WORDS>;
    if *count >= rank {
        loop {
            *pivot -= 1u;
            bits = block_bits(base, *pivot, center);
            *count -= popcount_bits(bits);
            if *count < rank {
                break;
            }
        }
    } else {
        loop {
            bits = block_bits(base, *pivot, center);
            let ones = popcount_bits(bits);
            if *count + ones >= rank {
                break;
            }
            *count += ones;
            *pivot += 1u;
        }
    }
    return values[base + (*pivot << SHIFT) + nth_in_block(bits, rank - *count)];
}

fn write_output(tile_origin: vec2<u32>, out: vec2<u32>, channel: u32, value: u32) {
    let at = tile_origin + out;
    if all(at < dims.image_size) {
        output[(at.y * dims.image_size.x + at.x) * dims.channels + channel] = value;
    }
}

fn seed_output(seed: u32) -> vec2<u32> {
    return SEED_OFFSET + vec2<u32>(seed % SEEDS.x, seed / SEEDS.x) * SPACING;
}

// Whether input tile pixel `pixel` is in some window: the tile's rows nearer
// its edges than the radius are inset as the window's are.
fn covered(pixel: vec2<u32>, radius: u32) -> bool {
    let edge = min(pixel, dims.in_tile - 1u - pixel);
    return edge.y >= radius || edge.x >= u32(insets[edge.y]);
}

// Moves a window one pixel, by `step`, from center `origin`, keeping `count` the
// number of its pixels with ordinals below `pivot`: adds those of the pixels
// it gains, past its leading edge, and subtracts those it loses.
fn update_count(ordinal_base: u32, origin: vec2<i32>, step: vec2<i32>, radius: i32, pivot: u32, count: ptr<function, u32>) {
    let across = abs(step.yx);
    let in_tile = i32(dims.in_tile);
    for (var k = 0; k <= 2 * radius; k++) {
        let half_chord = radius - insets[k];
        let line = origin + across * (k - radius);
        let leading = line + step * (half_chord + 1);
        let trailing = line - step * half_chord;
        let lead = ordinal[ordinal_base + u32(leading.y * in_tile + leading.x)];
        let trail = ordinal[ordinal_base + u32(trailing.y * in_tile + trailing.x)];
        *count += u32(lead < pivot);
        *count -= u32(trail < pivot);
    }
}

// Moves the window of output pixel `out`, with `pivot` and `count`, `steps`
// times by `step`, filtering each pixel it reaches. If `seed_row` isn't
// negative, records each pixel's pivot and count in that seed row.
fn sweep(
    base: u32, ordinal_base: u32, tile_origin: vec2<u32>, channel: u32, radius: u32,
    start: vec2<u32>, step: vec2<i32>, steps: u32, start_pivot: u32, start_count: u32,
    seed_row: i32,
) {
    var pivot = start_pivot;
    var count = start_count;
    var center = vec2<i32>(start + radius);
    for (var i = 0u; i < steps; i++) {
        update_count(ordinal_base, center, step, i32(radius), pivot, &count);
        center += step;
        let out = vec2<u32>(center) - radius;
        write_output(tile_origin, out, channel, solve(base, center, &pivot, &count));
        if seed_row >= 0 {
            row_pivots[u32(seed_row) * OUT_TILE + out.x] = pivot;
            row_counts[u32(seed_row) * OUT_TILE + out.x] = count;
        }
    }
}

@compute @workgroup_size(WORKGROUP)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(num_workgroups) workgroups: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let tile = dims.tile_base + workgroup.x;
    let channel = workgroup.y;
    let slot = channel * workgroups.x + workgroup.x;
    let in_tile = dims.in_tile;
    let radius = (in_tile - OUT_TILE) / 2u;
    // The output tile's top left in the image, and its input tile's.
    let tile_origin = vec2<u32>(tile % dims.tile_columns, tile / dims.tile_columns) * OUT_TILE;
    let in_origin = vec2<i32>(tile_origin) - i32(radius);
    let pixels = in_tile * in_tile;
    let scratch_base = slot * dims.scratch_stride;
    let base = slot * dims.stride;
    let ordinal_base = slot * pixels;
    let rank = dims.rank;

    // Sorts the tile's pixels by value, with their coordinates, which the CUDA
    // code packs and hands to CUB's segmented radix sort. A counting sort
    // doesn't keep equal values in order, but the result doesn't depend on
    // how ties are ordered: any order gives a window the same values. As in
    // the crate's `sort_in_one`, where the table is larger than a pass over it
    // costs, only its entries from the tile's lowest value to its highest are
    // used.
    if lid == 0u {
        atomicStore(&lowest, NUM_BINS - 1u);
        atomicStore(&highest, 0u);
    }
    workgroupBarrier();
    var thread_lowest = 0u;
    var thread_highest = NUM_BINS - 1u;
    if TRACK_RANGE {
        thread_lowest = NUM_BINS - 1u;
        thread_highest = 0u;
        for (var i = lid; i < pixels; i += WORKGROUP) {
            let pixel = vec2<u32>(i % in_tile, i / in_tile);
            if covered(pixel, radius) {
                let value = read_input(in_origin, pixel, channel);
                thread_lowest = min(thread_lowest, value);
                thread_highest = max(thread_highest, value);
            }
        }
    }
    atomicMin(&lowest, thread_lowest);
    atomicMax(&highest, thread_highest);
    workgroupBarrier();
    let first_bin = scratch_base + atomicLoad(&lowest);
    let bins = atomicLoad(&highest) + 1u - atomicLoad(&lowest);
    for (var i = lid; i < bins; i += WORKGROUP) {
        atomicStore(&scratch[first_bin + i], 0u);
    }
    storageBarrier();
    for (var i = lid; i < pixels; i += WORKGROUP) {
        let pixel = vec2<u32>(i % in_tile, i / in_tile);
        if covered(pixel, radius) {
            atomicAdd(&scratch[scratch_base + read_input(in_origin, pixel, channel)], 1u);
        }
    }
    storageBarrier();

    // Exclusive prefix sum of the counts: each thread sums a run of the table,
    // the threads' sums are scanned, and each thread then fills in its run.
    let per_thread = (bins + WORKGROUP - 1u) / WORKGROUP;
    let run_start = first_bin + min(lid * per_thread, bins);
    let run_len = min(per_thread, first_bin + bins - run_start);
    var run_sum = 0u;
    for (var i = 0u; i < run_len; i++) {
        run_sum += atomicLoad(&scratch[run_start + i]);
    }
    partial_sums[lid] = run_sum;
    workgroupBarrier();
    for (var step = 1u; step < WORKGROUP; step <<= 1u) {
        var addend = 0u;
        if lid >= step {
            addend = partial_sums[lid - step];
        }
        workgroupBarrier();
        partial_sums[lid] += addend;
        workgroupBarrier();
    }
    var position = partial_sums[lid] - run_sum;
    for (var i = 0u; i < run_len; i++) {
        let n = atomicLoad(&scratch[run_start + i]);
        atomicStore(&scratch[run_start + i], position);
        position += n;
    }
    storageBarrier();

    for (var i = lid; i < pixels; i += WORKGROUP) {
        let pixel = vec2<u32>(i % in_tile, i / in_tile);
        if covered(pixel, radius) {
            let value = read_input(in_origin, pixel, channel);
            let at = base + atomicAdd(&scratch[scratch_base + value], 1u);
            omnigram[at] = pack_coord(pixel);
            values[at] = value;
        }
    }
    // As in the crate, the last block is padded with the tile's corner, which
    // no window covers.
    for (var i = dims.elements + lid; i < dims.stride; i += WORKGROUP) {
        omnigram[base + i] = pack_coord(vec2<u32>(0u));
    }
    storageBarrier();

    // The ordinal image: each pixel's block in the omnigram, unquantized, as
    // in the crate: the CUDA code clamps blocks to the 256 around those that
    // can hold results, to fit bytes, but a word per pixel holds any. Pixels
    // outside every window are left as they are, since nothing reads them.
    for (var i = lid; i < dims.elements; i += WORKGROUP) {
        let pixel = unpack_coord(omnigram[base + i]);
        ordinal[ordinal_base + pixel.y * in_tile + pixel.x] = i >> SHIFT;
    }
    // Each seed pixel's histogram over the omnigram's blocks goes in the
    // sort's table, which is no longer needed.
    let num_blocks = dims.num_blocks;
    for (var i = lid; i < NUM_SEEDS * num_blocks; i += WORKGROUP) {
        atomicStore(&scratch[scratch_base + i], 0u);
    }
    storageBarrier();

    // The crate's `solve_first_pixel`: counts each seed's window's pixels by
    // their blocks in the ordinal image, a row of a window at a time, where
    // the CUDA code's `SolveSeedPixels` tests every pixel of the tile against
    // the window.
    let diameter = 2u * radius + 1u;
    for (var item = lid; item < NUM_SEEDS * diameter; item += WORKGROUP) {
        let seed = item % NUM_SEEDS;
        let k = item / NUM_SEEDS;
        // Window row `k`, inset as the window's, from the window's bounding
        // square at the seed, which starts at the seed's output pixel.
        let row = seed_output(seed) + vec2<u32>(0u, k);
        let inset = u32(insets[k]);
        let histogram = scratch_base + seed * num_blocks;
        for (var x = row.x + inset; x < row.x + diameter - inset; x++) {
            atomicAdd(&scratch[histogram + ordinal[ordinal_base + row.y * in_tile + x]], 1u);
        }
    }
    storageBarrier();

    // Finds the block with each seed's result, then the result in it.
    if lid < NUM_SEEDS {
        let histogram = scratch_base + lid * num_blocks;
        var block = 0u;
        var count = 0u;
        loop {
            let n = atomicLoad(&scratch[histogram + block]);
            if count + n >= rank || block + 1u >= num_blocks {
                break;
            }
            count += n;
            block++;
        }
        let out = seed_output(lid);
        let center = vec2<i32>(out + radius);
        let found = (block << SHIFT) + nth_in_block(block_bits(base, block, center), rank - count);
        write_output(tile_origin, out, channel, values[base + found]);
        let row = lid / SEEDS.x * OUT_TILE + out.x;
        row_pivots[row] = block;
        row_counts[row] = count;
    }
    // For the seeds' pivots and counts.
    workgroupBarrier();

    // `HorizontalSweep`: from each seed, moves the window left and right to
    // fill in the seed rows.
    if lid < 2u * NUM_SEEDS {
        let seed = lid % NUM_SEEDS;
        let out = seed_output(seed);
        let seed_row = seed / SEEDS.x;
        let at = seed_row * OUT_TILE + out.x;
        let right = lid >= NUM_SEEDS;
        let step = select(vec2<i32>(-1, 0), vec2<i32>(1, 0), right);
        let steps = select(SEED_OFFSET.x, SPACING.x - 1u - SEED_OFFSET.x, right);
        sweep(base, ordinal_base, tile_origin, channel, radius, out, step, steps, row_pivots[at], row_counts[at], i32(seed_row));
    }
    workgroupBarrier();

    // `VerticalSweep`: from each seed row, moves the windows up and down to
    // fill in the tile.
    for (var item = lid; item < OUT_TILE * 2u * SEEDS.y; item += WORKGROUP) {
        let seed_row = item / OUT_TILE % SEEDS.y;
        let out = vec2<u32>(item % OUT_TILE, SEED_OFFSET.y + seed_row * SPACING.y);
        let at = seed_row * OUT_TILE + out.x;
        let down = item >= OUT_TILE * SEEDS.y;
        let step = select(vec2<i32>(0, -1), vec2<i32>(0, 1), down);
        let steps = select(SEED_OFFSET.y, SPACING.y - 1u - SEED_OFFSET.y, down);
        sweep(base, ordinal_base, tile_origin, channel, radius, out, step, steps, row_pivots[at], row_counts[at], -1);
    }
}
