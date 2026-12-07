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

// Bits per pixel value: 8 or 16.
const BITS: u32 = {{BITS}}u;
// Distinct pixel values, the size of the counting sort's table.
const NUM_BINS: u32 = 1u << BITS;
// Side of an output tile: 32 or 64.
const OUT_TILE: u32 = {{OUT_TILE}}u;
// log2 of the omnigram block a pivot steps over: 6 or 7.
const SHIFT: u32 = {{SHIFT}}u;
const BLOCK: u32 = 1u << SHIFT;
// 32-bit words of a block's window bitmask.
const BLOCK_WORDS: u32 = BLOCK / 32u;
// Seed pixels, solved from scratch, on a grid of SEEDS_X by SEEDS_Y.
const SEEDS_X: u32 = 8u;
const SEEDS_Y: u32 = {{SEEDS_Y}}u;
const NUM_SEEDS: u32 = SEEDS_X * SEEDS_Y;
const SPACING_X: u32 = OUT_TILE / SEEDS_X;
const SPACING_Y: u32 = OUT_TILE / SEEDS_Y;
const SEED_OFFSET_X: u32 = SPACING_X / 2u;
const SEED_OFFSET_Y: u32 = SPACING_Y / 2u;
const WORKGROUP: u32 = 256u;
// An omnigram coordinate past the tile's end, outside every window.
const SENTINEL: u32 = 0x40004000u;

struct Dims {
    // The image's width and height, in pixels.
    image_size: vec2<u32>,
    // Samples per pixel, alpha included.
    channels: u32,
    // Side of an input tile: OUT_TILE + 2 * radius.
    in_tile: u32,
    // Pixels of an input tile that some window covers: the omnigram's length.
    elements: u32,
    // `elements` rounded up to 128, a tile's stride in `values` and `omnigram`.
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
    percentile: i32,
    // Rows of a window, 2 * radius + 1.
    num_offsets: u32,
    // Omnigram blocks below the lowest that quantized ordinals tell apart.
    omnigram_offset: i32,
    // Omnigram blocks, rounded up.
    num_buckets: u32,
    // A tile's stride in `scratch`.
    scratch_stride: u32,
}

@group(0) @binding(0) var<uniform> dims: Dims;
// [0, 256): each input tile row's inset from the tile's sides, which leaves out
// the corners no window covers. Then the window's leading and trailing edges,
// as offsets from its center in the ordinal image, a 256-entry array each:
// north, south, west and east.
@group(0) @binding(1) var<storage, read> params: array<i32>;
// The image's samples, packed into words.
@group(0) @binding(2) var<storage, read> input: array<u32>;
// The filtered samples, one per word, where the image's are.
@group(0) @binding(3) var<storage, read_write> output: array<u32>;
// Per tile: the counting sort's table, then the seed pixels' histograms.
@group(0) @binding(4) var<storage, read_write> scratch: array<atomic<u32>>;
// Per tile: the sorted values, the reverse map from ordinals to values.
@group(0) @binding(5) var<storage, read_write> values: array<u32>;
// Per tile: the sorted pixels' coordinates, `y << 16 | x`.
@group(0) @binding(6) var<storage, read_write> omnigram: array<u32>;
// Per tile: the quantized ordinal of each input tile pixel.
@group(0) @binding(7) var<storage, read_write> ordinal: array<u32>;

const PARAM_INSETS: u32 = 0u;
const PARAM_OFFSETS_N: u32 = 256u;
const PARAM_OFFSETS_S: u32 = 512u;
const PARAM_OFFSETS_W: u32 = 768u;
const PARAM_OFFSETS_E: u32 = 1024u;

var<workgroup> row_pivots: array<i32, SEEDS_Y * OUT_TILE>;
var<workgroup> row_counts: array<i32, SEEDS_Y * OUT_TILE>;
var<workgroup> partial_sums: array<u32, WORKGROUP>;

// The sample of input tile pixel `pixel` in channel `channel`, or zero beyond
// the image's edges, which the image isn't padded with.
fn read_input(in_origin: vec2<i32>, pixel: vec2<u32>, channel: u32) -> u32 {
    let at = in_origin + vec2<i32>(pixel);
    if any(at < vec2<i32>(0)) || any(vec2<u32>(at) >= dims.image_size) {
        return 0u;
    }
    let index = (u32(at.y) * dims.image_size.x + u32(at.x)) * dims.channels + channel;
    if BITS == 8u {
        return (input[index >> 2u] >> ((index & 3u) * 8u)) & 0xFFu;
    } else {
        return (input[index >> 1u] >> ((index & 1u) * 16u)) & 0xFFFFu;
    }
}

// Whether the omnigram coordinate `coord` is in the window centered on
// `center`.
fn in_circle(coord: u32, center: vec2<i32>) -> bool {
    let d = vec2<i32>(i32(coord & 0xFFFFu), i32(coord >> 16u)) - center;
    return dot(d, d) <= dims.threshold;
}

// Position of the `n`th set bit of `mask`, counting from 1.
fn nth_set_bit(mask: u32, n: i32) -> u32 {
    var m = mask;
    for (var i = 1; i < n; i++) {
        m &= m - 1u;
    }
    return countTrailingZeros(m);
}

// Where window `center`'s pixels in quantized block `pivot` are, as a
// bitmask.
fn block_bits(base: u32, pivot: i32, center: vec2<i32>) -> array<u32, 4> {
    var bits: array<u32, 4>;
    let start = base + u32((pivot + dims.omnigram_offset) << SHIFT);
    for (var w = 0u; w < BLOCK_WORDS; w++) {
        var mask = 0u;
        for (var b = 0u; b < 32u; b++) {
            if in_circle(omnigram[start + w * 32u + b], center) {
                mask |= 1u << b;
            }
        }
        bits[w] = mask;
    }
    return bits;
}

fn popcount_bits(bits: array<u32, 4>) -> i32 {
    var total = 0;
    for (var w = 0u; w < BLOCK_WORDS; w++) {
        total += i32(countOneBits(bits[w]));
    }
    return total;
}

// After a window moves and `count` holds how many of its pixels have quantized
// ordinals below `pivot`, scans the omnigram block by block from the pivot to
// the one with the result, finds the result in it, and returns its value. Then
// moves the pivot and count to the block boundary nearest the result, for the
// next window.
fn solve(base: u32, center: vec2<i32>, pivot: ptr<function, i32>, count: ptr<function, i32>) -> u32 {
    let percentile = dims.percentile;
    var bits: array<u32, 4>;
    loop {
        let down = *count >= percentile;
        var block = *pivot;
        if down {
            block -= 1;
        }
        bits = block_bits(base, block, center);
        let popct = popcount_bits(bits);
        if down {
            *count -= popct;
            *pivot -= 1;
            if *count < percentile {
                break;
            }
        } else {
            if *count + popct >= percentile {
                break;
            }
            *count += popct;
            *pivot += 1;
        }
    }

    // `SolveLastBits`: the result is in block `pivot`.
    var solution = *pivot << SHIFT;
    var pivot_adj = *pivot;
    var count_adj = *count;
    var c = *count;
    var lo = bits[0];
    var hi = bits[1];
    if BLOCK_WORDS == 4u {
        let first = i32(countOneBits(bits[0]) + countOneBits(bits[1]));
        if c + first < percentile {
            pivot_adj += 1;
            count_adj += first + i32(countOneBits(bits[2]) + countOneBits(bits[3]));
            c += first;
            lo = bits[2];
            hi = bits[3];
            solution += 64;
        }
    }
    if c + i32(countOneBits(lo)) < percentile {
        // The result is nearer the block's upper end, so the next window
        // starts from there, unless the quantized pivot would overflow.
        if BLOCK_WORDS == 2u && pivot_adj < 255 {
            pivot_adj += 1;
            count_adj += i32(countOneBits(lo) + countOneBits(hi));
        }
        c += i32(countOneBits(lo));
        solution += 32 + i32(nth_set_bit(hi, percentile - c));
    } else {
        solution += i32(nth_set_bit(lo, percentile - c));
    }
    *pivot = pivot_adj;
    *count = count_adj;
    return values[base + u32(solution + (dims.omnigram_offset << SHIFT))];
}

fn write_output(tile_origin: vec2<u32>, out: vec2<u32>, channel: u32, value: u32) {
    let at = tile_origin + out;
    if all(at < dims.image_size) {
        output[(at.y * dims.image_size.x + at.x) * dims.channels + channel] = value;
    }
}

fn seed_center(seed: u32, radius: u32) -> vec2<i32> {
    let out_x = SEED_OFFSET_X + (seed % SEEDS_X) * SPACING_X;
    let out_y = SEED_OFFSET_Y + (seed / SEEDS_X) * SPACING_Y;
    return vec2<i32>(i32(radius + out_x), i32(radius + out_y));
}

// Whether input tile pixel `pixel` is in some window.
fn covered(pixel: vec2<u32>) -> bool {
    let inset = u32(params[PARAM_INSETS + pixel.y]);
    return pixel.x >= inset && pixel.x < dims.in_tile - inset;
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
    let percentile = dims.percentile;

    // Sorts the tile's pixels by value, with their coordinates, which the CUDA
    // code packs and hands to CUB's segmented radix sort. A counting sort
    // doesn't keep equal values in order, but the result doesn't depend on
    // how ties are ordered: any order gives a window the same values.
    for (var i = lid; i < NUM_BINS; i += WORKGROUP) {
        atomicStore(&scratch[scratch_base + i], 0u);
    }
    storageBarrier();
    for (var i = lid; i < pixels; i += WORKGROUP) {
        let pixel = vec2<u32>(i % in_tile, i / in_tile);
        if covered(pixel) {
            let value = read_input(in_origin, pixel, channel);
            atomicAdd(&scratch[scratch_base + value], 1u);
        }
    }
    storageBarrier();

    // Exclusive prefix sum of the counts: each thread sums a run of the table,
    // the threads' sums are scanned, and each thread then fills in its run.
    let per_thread = NUM_BINS / WORKGROUP;
    let run_start = scratch_base + lid * per_thread;
    var run_sum = 0u;
    for (var i = 0u; i < per_thread; i++) {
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
    for (var i = 0u; i < per_thread; i++) {
        let n = atomicLoad(&scratch[run_start + i]);
        atomicStore(&scratch[run_start + i], position);
        position += n;
    }
    storageBarrier();

    for (var i = lid; i < pixels; i += WORKGROUP) {
        let pixel = vec2<u32>(i % in_tile, i / in_tile);
        if covered(pixel) {
            let value = read_input(in_origin, pixel, channel);
            let at = base + atomicAdd(&scratch[scratch_base + value], 1u);
            omnigram[at] = pixel.y << 16u | pixel.x;
            values[at] = value;
        }
    }
    // Blocks past the end read coordinates outside every window.
    for (var i = dims.elements + lid; i < dims.stride; i += WORKGROUP) {
        omnigram[base + i] = SENTINEL;
        values[base + i] = 0u;
    }
    storageBarrier();

    // `SolveSeedPixels`: histograms of each seed pixel's window over the
    // omnigram's blocks, in the sort's table, which is no longer needed.
    let num_buckets = dims.num_buckets;
    for (var item = lid; item < NUM_SEEDS * num_buckets; item += WORKGROUP) {
        let seed = item % NUM_SEEDS;
        let bucket = item / NUM_SEEDS;
        let center = seed_center(seed, radius);
        var sum = 0u;
        for (var i = 0u; i < BLOCK; i++) {
            sum += u32(in_circle(omnigram[base + bucket * BLOCK + i], center));
        }
        atomicStore(&scratch[scratch_base + seed * num_buckets + bucket], sum);
    }
    storageBarrier();

    // Finds the block with each seed's result, then the result in it.
    if lid < NUM_SEEDS {
        let hist = scratch_base + lid * num_buckets;
        var bucket = 0u;
        var count = 0;
        loop {
            let n = i32(atomicLoad(&scratch[hist + bucket]));
            if count + n >= percentile || bucket + 1u >= num_buckets {
                break;
            }
            count += n;
            bucket++;
        }
        let center = seed_center(lid, radius);
        var nth = percentile - count;
        var found = bucket * BLOCK;
        for (var i = 0u; i < BLOCK; i++) {
            if in_circle(omnigram[base + bucket * BLOCK + i], center) {
                nth -= 1;
                if nth == 0 {
                    found = bucket * BLOCK + i;
                    break;
                }
            }
        }
        let seed_x = lid % SEEDS_X;
        let seed_y = lid / SEEDS_X;
        let out_x = SEED_OFFSET_X + seed_x * SPACING_X;
        write_output(tile_origin, vec2<u32>(out_x, SEED_OFFSET_Y + seed_y * SPACING_Y), channel, values[base + found]);
        row_pivots[seed_y * OUT_TILE + out_x] = i32(bucket) - dims.omnigram_offset;
        row_counts[seed_y * OUT_TILE + out_x] = count;
    }

    // The ordinal image: each pixel's block in the omnigram, offset so that
    // the blocks that can hold results fit in [0, 255]. Pixels outside every
    // window are left as they are, since nothing reads them.
    for (var i = lid; i < dims.elements; i += WORKGROUP) {
        let q = clamp(i32(i >> SHIFT) - dims.omnigram_offset, 0, 255);
        let coord = omnigram[base + i];
        ordinal[ordinal_base + (coord >> 16u) * in_tile + (coord & 0xFFFFu)] = u32(q);
    }
    // For the ordinal image, and for the seeds' pivots and counts.
    storageBarrier();
    workgroupBarrier();

    // `HorizontalSweep`: from each seed, moves the window left and right to
    // fill in the seed rows.
    if lid < 2u * NUM_SEEDS {
        let seed = lid % NUM_SEEDS;
        let seed_y = seed / SEEDS_X;
        let right = lid >= NUM_SEEDS;
        var out_x = SEED_OFFSET_X + (seed % SEEDS_X) * SPACING_X;
        let out_y = SEED_OFFSET_Y + seed_y * SPACING_Y;
        var pivot = row_pivots[seed_y * OUT_TILE + out_x];
        var count = row_counts[seed_y * OUT_TILE + out_x];
        var steps = SEED_OFFSET_X;
        if right {
            steps = SPACING_X - 1u - SEED_OFFSET_X;
        }
        for (var step = 0u; step < steps; step++) {
            var center_index: i32;
            var leading_at: u32;
            var trailing_at: u32;
            if right {
                out_x += 1u;
                center_index = i32((radius + out_y) * in_tile + radius + out_x);
                leading_at = PARAM_OFFSETS_E;
                trailing_at = PARAM_OFFSETS_W;
            } else {
                out_x -= 1u;
                center_index = i32((radius + out_y) * in_tile + radius + out_x + 1u);
                leading_at = PARAM_OFFSETS_W;
                trailing_at = PARAM_OFFSETS_E;
            }
            for (var k = 0u; k < dims.num_offsets; k++) {
                let leading = i32(ordinal[ordinal_base + u32(center_index + params[leading_at + k])]);
                let trailing = i32(ordinal[ordinal_base + u32(center_index + params[trailing_at + k])]);
                count += i32(leading < pivot) - i32(trailing < pivot);
            }
            let center = vec2<i32>(i32(radius + out_x), i32(radius + out_y));
            write_output(tile_origin, vec2<u32>(out_x, out_y), channel, solve(base, center, &pivot, &count));
            row_pivots[seed_y * OUT_TILE + out_x] = pivot;
            row_counts[seed_y * OUT_TILE + out_x] = count;
        }
    }
    workgroupBarrier();

    // `VerticalSweep`: from each seed row, moves the windows up and down to
    // fill in the tile.
    for (var item = lid; item < OUT_TILE * 2u * SEEDS_Y; item += WORKGROUP) {
        let out_x = item % OUT_TILE;
        let row = item / OUT_TILE;
        let down = row >= SEEDS_Y;
        let seed_y = row % SEEDS_Y;
        var out_y = SEED_OFFSET_Y + seed_y * SPACING_Y;
        var pivot = row_pivots[seed_y * OUT_TILE + out_x];
        var count = row_counts[seed_y * OUT_TILE + out_x];
        var steps = SEED_OFFSET_Y;
        if down {
            steps = SPACING_Y - 1u - SEED_OFFSET_Y;
        }
        for (var step = 0u; step < steps; step++) {
            var center_index: i32;
            var leading_at: u32;
            var trailing_at: u32;
            if down {
                out_y += 1u;
                center_index = i32((radius + out_y) * in_tile + radius + out_x);
                leading_at = PARAM_OFFSETS_S;
                trailing_at = PARAM_OFFSETS_N;
            } else {
                out_y -= 1u;
                center_index = i32((radius + out_y + 1u) * in_tile + radius + out_x);
                leading_at = PARAM_OFFSETS_N;
                trailing_at = PARAM_OFFSETS_S;
            }
            for (var k = 0u; k < dims.num_offsets; k++) {
                let leading = i32(ordinal[ordinal_base + u32(center_index + params[leading_at + k])]);
                let trailing = i32(ordinal[ordinal_base + u32(center_index + params[trailing_at + k])]);
                count += i32(leading < pivot) - i32(trailing < pivot);
            }
            let center = vec2<i32>(i32(radius + out_x), i32(radius + out_y));
            write_output(tile_origin, vec2<u32>(out_x, out_y), channel, solve(base, center, &pivot, &count));
        }
    }
}
