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
// with constants, so that arrays get fixed sizes and loops fixed counts, and
// adds `webgpu_scan.wgsl` or, where the device has subgroups,
// `webgpu_scan_subgroups.wgsl`, for the prefix sum and the sweeps' searches.
//
// Every loop is a `for` over an index from a start by one to a constant bound,
// and breaks early where its real count is only known at run time. Chrome's
// compiler, Tint, gives every other loop a 64-bit counter, so that no loop
// runs forever: the counter costs registers and a test per iteration, and
// NVIDIA's D3D12 compiler has stored past a nested loop's range with one.
// The bounds come from the largest input tile, `MAX_IN_TILE`.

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
// Where the range is tracked, the table is also cut into groups of a word's
// entries, with a bit each in `occupied` for whether the tile has a value in
// the group, so that the sums, the fill and the clear skip empty groups: a
// tile has at most as many values as pixels, against the 16-bit table's
// 65536 entries.
const GROUP_BINS: u32 = select(1u, 32u, TRACK_RANGE);
const NUM_GROUPS: u32 = NUM_BINS / GROUP_BINS;
const OCCUPIED_WORDS: u32 = (NUM_GROUPS + 31u) / 32u;
// Whether the tile is sorted a byte at a time instead, the low byte first,
// each pass stable, so that the table holds a byte's values and stays in
// workgroup memory: the host's choice for 16-bit tiles small enough that
// two more passes over their pixels cost less than the table's walk.
const RADIX: bool = {{RADIX}};
const DIGIT_BITS: u32 = 8u;
const TABLE_BINS: u32 = 1u << DIGIT_BITS;
// A table entry per thread, for the prefix sum over it, and for each thread
// to add up one digit's items after a round.
const_assert TABLE_BINS == WORKGROUP;
// Side of an output tile, a multiple of the seed grid's.
const OUT_TILE: u32 = {{OUT_TILE}}u;
// log2 of the pixels in an omnigram block, the unit a pivot steps by.
const SHIFT: u32 = {{SHIFT}}u;
const BLOCK: u32 = 1u << SHIFT;
// Which of a block's pixels are in a window, a bit each, as the crate's
// `CoordBlock::cmp` gives them.
const MASK_WORDS: u32 = BLOCK / WORD_BITS;
alias BlockMask = array<u32, MASK_WORDS>;
// A pixel's block, and a block's count of a window's pixels, fit 16 bits:
// the largest input tile has fewer than 2^16 blocks, and the largest window
// fewer than 2^16 pixels.
const HALF_BITS: u32 = WORD_BITS / 2u;
// Bits of each of an omnigram coordinate's halves, `y` above `x`: the
// largest input tile needs more than 8.
const COORD_BITS: u32 = HALF_BITS;
// Seed pixels, solved from scratch, on a grid, from which windows move left and
// right to fill in the seed rows, then up and down. As tiles grow, so do the
// gaps between seeds, and the seed rows are fewer.
const SEEDS: vec2<u32> = vec2<u32>({{SEED_COLUMNS}}u, {{SEED_ROWS}}u);
const NUM_SEEDS: u32 = SEEDS.x * SEEDS.y;
// A seed's window's pixels are counted by superblock, a run of
// `SUPER_BLOCKS` omnigram blocks, of which the tile has `NUM_SUPERS`, then by
// the blocks of the superblock with the seed's result: two histograms small
// enough for workgroup memory, `SEED_BINS` counts each.
const SUPER_SHIFT: u32 = {{SUPER_SHIFT}}u;
const SUPER_BLOCKS: u32 = 1u << SUPER_SHIFT;
const NUM_SUPERS: u32 = {{NUM_SUPERS}}u;
const SEED_BINS: u32 = max(NUM_SUPERS, SUPER_BLOCKS);
const SPACING: vec2<u32> = OUT_TILE / SEEDS;
const SEED_OFFSET: vec2<u32> = SPACING / 2u;

// The loops' bounds. The radius isn't a constant, so they're the largest
// radius's and input tile's: a window's rows, an input tile's pixels and its
// omnigram's blocks.
const MAX_RADIUS: u32 = {{MAX_RADIUS}}u;
const MAX_DIAMETER: u32 = 2u * MAX_RADIUS + 1u;
const MAX_IN_TILE: u32 = OUT_TILE + 2u * MAX_RADIUS;
const MAX_PIXELS: u32 = MAX_IN_TILE * MAX_IN_TILE;
const MAX_BLOCKS: u32 = (MAX_PIXELS + BLOCK - 1u) / BLOCK;
// Rounds of the workgroup over an input tile's pixels, and over its pairs of
// pixels side by side, as rows have an even length.
const PIXEL_ROUNDS: u32 = (MAX_PIXELS + WORKGROUP - 1u) / WORKGROUP;
const PAIR_ROUNDS: u32 = (MAX_PIXELS / 2u + WORKGROUP - 1u) / WORKGROUP;
// Bins of the table per thread, as rounds of the workgroup, and groups of it
// per thread, as a run.
const BINS_PER_THREAD: u32 = (NUM_BINS + WORKGROUP - 1u) / WORKGROUP;
const GROUPS_PER_THREAD: u32 = (NUM_GROUPS + WORKGROUP - 1u) / WORKGROUP;
// Halvings of a word down to a bit.
const WORD_HALVINGS: u32 = countTrailingZeros(WORD_BITS);
// Steps a sweep takes, along either axis, from a seed towards the next.
const MOST_STEPS: vec2<u32> = max(SEED_OFFSET, SPACING - 1u - SEED_OFFSET);
// Whether the ordinal image goes in workgroup memory, a byte a pixel, as the
// CUDA code's does in shared memory, where the host's choice of input tile
// fits it beside the other workgroup arrays. Its rows are padded to whole
// words, `ORDINAL_STRIDE` bytes, and the shader then knows the input tile's
// side, `ORDINAL_ROWS`.
const ORDINAL_ON_CHIP: bool = {{ORDINAL_ON_CHIP}};
const ORDINAL_STRIDE: u32 = {{ORDINAL_STRIDE}}u;
const ORDINAL_ROWS: u32 = {{ORDINAL_ROWS}}u;
// Pixels side by side that one thread places and writes the ordinals of in
// one word: four bytes on chip, two halves in the buffer.
const GROUP_PIXELS: u32 = select(2u, 4u, ORDINAL_ON_CHIP);
// Rounds of the workgroup over the ordinal image's words.
const GROUP_ROUNDS: u32 = select(PAIR_ROUNDS, (ORDINAL_STRIDE / 4u * ORDINAL_ROWS + WORKGROUP - 1u) / WORKGROUP, ORDINAL_ON_CHIP);

struct Dims {
    // The image's width and height, in pixels.
    image_size: vec2<u32>,
    // Samples per pixel, alpha included.
    channels: u32,
    // Side of an input tile: OUT_TILE + 2 * radius.
    in_tile: u32,
    // Pixels of an input tile that some window covers: the omnigram's length.
    elements: u32,
    // Omnigram blocks per tile, the last padded.
    num_blocks: u32,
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
    // The block of the tile's `rank`th value, the lowest that can hold a
    // window's result: an on-chip ordinal is 1 there, 0 below it, and counts
    // up to 255 for the blocks above.
    low_block: u32,
    // Whether windows hold only their pixels in the image, the crate's
    // `Edges::Clip`, rather than zeros beyond its edges as well. Each window
    // across an edge then takes its own rank, from `insets`.
    clip: u32,
}

@group(0) @binding(0) var<uniform> dims: Dims;
// Each window row's inset from the window's bounding square, top to bottom.
// With `dims.clip`, the rank of the percentile among `n` pixels follows, at
// `2 * radius + 1 + n`, for each `n` up to the window's.
@group(0) @binding(1) var<storage, read> insets: array<u32>;
// The image, and `read_sample` of its samples: packed into words of a
// buffer, or a texture's texels.
{{INPUT}}
// The filtered samples, packed as the input's, into words that start as zeros.
// Neighbouring samples of a word can come from other tiles' workgroups.
@group(0) @binding(3) var<storage, read_write> output: array<atomic<u32>>;
// The counting sort's table. The host declares the 8-bit one in workgroup
// memory, a single slot of 1 KiB, and the 16-bit one, of 256 KiB, past what
// WebGPU promises a workgroup, in a storage buffer with a slot per tile.
{{TABLE}}
const TABLE_ON_CHIP: bool = {{TABLE_ON_CHIP}};
// Per slot, for the two-pass sort: its pixels' pairs of value and coordinate,
// in order of their low bytes, between its passes, then each input tile
// pixel's block, in `x`. A binding of its own, rather than the table's,
// which must start each tile as zeros after a call with the other sort.
@group(0) @binding(7) var<storage, read_write> pairs: array<vec2<u32>>;
// Per omnigram block of each slot: the sorted pixels' coordinates. A result's
// value is read back from the input at its pixel, rather than kept here.
@group(0) @binding(5) var<storage, read_write> omnigram: array<array<u32, BLOCK>>;
// Per slot: the ordinal block of each input tile pixel, in rows of the
// radius's input tile, 16 bits each, two pixels side by side to a word, the
// left one's in the low half; unused where the ordinal image is on chip.
@group(0) @binding(6) var<storage, read_write> ordinal: array<u32>;
// The on-chip ordinal image, where `ORDINAL_ON_CHIP`: each pixel's block as a
// byte relative to `dims.low_block`, four pixels side by side to a word, the
// leftmost in the low byte.
var<workgroup> ordinal_bytes: array<u32, ORDINAL_STRIDE / 4u * ORDINAL_ROWS>;

// A window's pivot, as the crate's `Pivot`: the omnigram block its search
// starts from, and how many of its pixels are in the blocks below.
struct Pivot {
    block: u32,
    count: u32,
}

// What a workgroup filters, as `main` finds it.
struct Tile {
    // The output tile's top left in the image, and its input tile's.
    origin: vec2<u32>,
    in_origin: vec2<i32>,
    channel: u32,
    radius: u32,
    // Its slot in `table`, and where its blocks of `histograms` and
    // `omnigram` and its pixels of `ordinal` start.
    slot: u32,
    first_block: u32,
    first_pixel: u32,
}

var<private> tile: Tile;

// Each seed row's pivots.
var<workgroup> seed_rows: array<array<Pivot, OUT_TILE>, SEEDS.y>;
// The seeds' windows' pixels, by superblock, then by block of a superblock, as
// 16-bit counts, two seeds' to a word, the even seed's in the low half.
var<workgroup> seed_bins: array<array<atomic<u32>, SEED_BINS>, NUM_SEEDS / 2u>;
// Each seed's superblock, and its window's pixels below it.
var<workgroup> seed_supers: array<Pivot, NUM_SEEDS>;
// A word per thread, for the prefix sum's and the seeds' searches' sums.
var<workgroup> partial_sums: array<u32, WORKGROUP>;
// The tile's highest value, and how far below the highest possible its lowest
// is, so that both start at zero, as workgroup memory does.
var<workgroup> highest: atomic<u32>;
var<workgroup> lowest_below_top: atomic<u32>;
// Each item's digit in a round of the 16-bit sort's stable placement, by its
// place in the round, `TABLE_BINS` for none, where subgroups don't rank them.
var<workgroup> round_digits: array<u32, select(1u, WORKGROUP, RADIX)>;
// A bit per group of the table, set where the tile has a value in it.
var<workgroup> occupied: array<atomic<u32>, OCCUPIED_WORDS>;

// Whether group `group` of the table holds any of the tile's values: every
// group does where the table isn't cut into groups.
fn group_occupied(group: u32) -> bool {
    return !TRACK_RANGE || extractBits(atomicLoad(&occupied[group / 32u]), group % 32u, 1u) != 0u;
}

// The tile's sample at input tile pixel `pixel`, or zero beyond the image's
// edges, which the image isn't padded with.
fn read_input(pixel: vec2<u32>) -> u32 {
    let at = tile.in_origin + vec2<i32>(pixel);
    if any(at < vec2<i32>(0)) || any(vec2<u32>(at) >= dims.image_size) {
        return 0u;
    }
    return read_sample(vec2<u32>(at));
}

fn write_output(out: vec2<u32>, value: u32) {
    let at = tile.origin + out;
    if all(at < dims.image_size) {
        let index = (at.y * dims.image_size.x + at.x) * dims.channels + tile.channel;
        atomicOr(&output[index / SAMPLES_PER_WORD], value << (index % SAMPLES_PER_WORD * SAMPLE_BITS));
    }
}

// Where input tile pixel `pixel` is in `ordinal`. Rows of the input tile have
// the radius's length, which the shader isn't specialized for, so they aren't
// arrays of their own.
fn ordinal_index(pixel: vec2<u32>) -> u32 {
    return tile.first_pixel + pixel.y * dims.in_tile + pixel.x;
}

// The ordinal block of input tile pixel `pixel`, from the buffer.
fn read_ordinal(pixel: vec2<u32>) -> u32 {
    let index = ordinal_index(pixel);
    return extractBits(ordinal[index / 2u], index % 2u * HALF_BITS, HALF_BITS);
}

// The on-chip ordinal of block `block`: 0 below `dims.low_block`, 1 there,
// and up to 255 above. The blocks that can hold a window's result are at
// most 254, as the host's block size keeps them, so every such block has its
// own value and the comparisons with one are exact.
fn ordinal_byte(block: u32) -> u32 {
    if block < dims.low_block {
        return 0u;
    }
    return min(block - dims.low_block + 1u, 255u);
}

// Input tile pixel `pixel`'s on-chip ordinal.
fn read_ordinal_byte(pixel: vec2<u32>) -> u32 {
    return extractBits(ordinal_bytes[pixel.y * (ORDINAL_STRIDE / 4u) + pixel.x / 4u], pixel.x % 4u * 8u, 8u);
}

// Whether input tile pixel `pixel`'s block is below `block`, a block that can
// hold a window's result, as a pivot's is.
fn ordinal_below(pixel: vec2<u32>, block: u32) -> bool {
    if ORDINAL_ON_CHIP {
        return read_ordinal_byte(pixel) < block + 1u - dims.low_block;
    }
    return read_ordinal(pixel) < block;
}

// A block that counts input tile pixel `pixel` as its own block does for the
// seeds' histograms, which need only the counts below each block that can
// hold a result: its own block, or for an on-chip ordinal outside those
// blocks, the one just below them or a block above them.
fn ordinal_block(pixel: vec2<u32>) -> u32 {
    if ORDINAL_ON_CHIP {
        let byte = read_ordinal_byte(pixel);
        if byte == 0u {
            return dims.low_block - 1u;
        }
        return min(dims.low_block + byte - 1u, dims.num_blocks - 1u);
    }
    return read_ordinal(pixel);
}

// Pixels side by side, in groups of `GROUP_PIXELS`, in a row of the ordinal
// image, padded to whole words where it's on chip.
fn row_groups(in_tile: u32) -> u32 {
    return select(in_tile, ORDINAL_STRIDE, ORDINAL_ON_CHIP) / GROUP_PIXELS;
}

// Ordinal `k` of a group of pixels, of block `block`, in the group's word.
fn group_ordinal(block: u32, k: u32) -> u32 {
    if ORDINAL_ON_CHIP {
        return ordinal_byte(block) << (k * 8u);
    }
    return block << (k * HALF_BITS);
}

// Writes the word of group `group` of the ordinal image.
fn write_ordinal_group(group: u32, word: u32) {
    if ORDINAL_ON_CHIP {
        ordinal_bytes[group] = word;
    } else {
        ordinal[(tile.first_pixel + GROUP_PIXELS * group) / 2u] = word;
    }
}

fn pack_coord(pixel: vec2<u32>) -> u32 {
    return insertBits(pixel.x, pixel.y, COORD_BITS, COORD_BITS);
}

// The value of the pixel of an `omnigram` entry.
fn entry_value(entry: u32) -> u32 {
    return read_input(unpack_coord(entry));
}

// Seed `seed`'s count in bin `bin` of `seed_bins`.
fn seed_count(seed: u32, bin: u32) -> u32 {
    return extractBits(atomicLoad(&seed_bins[seed / 2u][bin]), seed % 2u * HALF_BITS, HALF_BITS);
}

// One-based rank of the result in seed `seed`'s window.
fn seed_rank(seed: u32) -> u32 {
    return window_rank(vec2<i32>(seed_output(seed_at(seed)) + tile.radius));
}

// Counts the seeds' windows' pixels into `seed_bins`, a row of a window at a
// time, by their blocks in the ordinal image: by superblock if `by_super`,
// and otherwise by block of the seed's superblock alone, as `seed_supers`
// has it.
fn count_seed_windows(lid: u32, by_super: bool) {
    let diameter = 2u * tile.radius + 1u;
    for (var round = 0u; round < (NUM_SEEDS * MAX_DIAMETER + WORKGROUP - 1u) / WORKGROUP; round++) {
        let item = round * WORKGROUP + lid;
        if item >= NUM_SEEDS * diameter {
            break;
        }
        let seed = item % NUM_SEEDS;
        let k = item / NUM_SEEDS;
        let super_block = seed_supers[seed].block;
        // Window row `k`, inset as the window's, from the window's bounding
        // square at the seed, which starts at the seed's output pixel.
        let row = seed_output(seed_at(seed)) + vec2<u32>(0u, k);
        let inset = insets[k];
        for (var j = 0u; j < MAX_DIAMETER; j++) {
            let x = row.x + inset + j;
            if x >= row.x + diameter - inset {
                break;
            }
            let block = ordinal_block(vec2<u32>(x, row.y));
            let bin = select(block & (SUPER_BLOCKS - 1u), block >> SUPER_SHIFT, by_super);
            if by_super || block >> SUPER_SHIFT == super_block {
                atomicAdd(&seed_bins[seed / 2u][bin], 1u << (seed % 2u * HALF_BITS));
            }
        }
    }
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

// One-based rank of the result in the window centered on input tile pixel
// `center`: `dims.rank`, unless `dims.clip` and the window reaches past the
// image's edges. As in the crate, its pixels beyond them are still the
// input's zeros, which sort at or below every pixel in the image, so the
// percentile of the `inside` pixels in the image is the item of rank
// `outside + rank(inside)` of the whole window. A window centered beyond the
// image, as a tile past its edge has, takes `dims.rank` too: its result is
// never written, but the pivot it leaves is the next window's, so its rank
// must be within the window.
fn window_rank(center: vec2<i32>) -> u32 {
    let radius = i32(tile.radius);
    let at = tile.in_origin + center;
    let size = vec2<i32>(dims.image_size);
    let inner = all(at >= vec2<i32>(radius)) && all(at + radius < size);
    let beyond = any(at < vec2<i32>(0)) || any(at >= size);
    if dims.clip == 0u || inner || beyond {
        return dims.rank;
    }
    var inside = 0u;
    for (var row = 0u; row < MAX_DIAMETER; row++) {
        let k = i32(row);
        if k > 2 * radius {
            break;
        }
        let y = at.y + k - radius;
        if y < 0 || y >= size.y {
            continue;
        }
        let half_chord = radius - i32(insets[k]);
        inside += u32(max(min(at.x + half_chord, size.x - 1) - max(at.x - half_chord, 0) + 1, 0));
    }
    let support = u32(i32(arrayLength(&insets)) - 2 * radius - 2);
    return support - inside + insets[u32(2 * radius + 1) + inside];
}

// Position of the `n`th set bit of `mask`, counting from 1.
// Narrows the search to the half of the remaining bits that holds it, as many
// times as halving a word takes, whatever `n`.
fn nth_set_bit(mask: u32, n: u32) -> u32 {
    var position = 0u;
    var k = n;
    for (var halving = 1u; halving <= WORD_HALVINGS; halving++) {
        let width = WORD_BITS >> halving;
        let lower = countOneBits(extractBits(mask, position, width));
        let above = k > lower;
        position += select(0u, width, above);
        k -= select(0u, lower, above);
    }
    return position;
}

// Which pixels of the tile's omnigram block `block` are in window `center`.
fn block_mask(block: u32, center: vec2<i32>) -> BlockMask {
    let coords = &omnigram[tile.first_block + block];
    var mask: BlockMask;
    // A word at a time: a mask built a bit at a time, by a single loop over
    // the block, runs three times slower on lavapipe.
    for (var w = 0u; w < MASK_WORDS; w++) {
        var word = 0u;
        for (var b = 0u; b < WORD_BITS; b++) {
            word |= u32(in_circle((*coords)[w * WORD_BITS + b], center)) << b;
        }
        mask[w] = word;
    }
    return mask;
}

fn mask_ones(mask: BlockMask) -> u32 {
    var total = 0u;
    for (var w = 0u; w < MASK_WORDS; w++) {
        total += countOneBits(mask[w]);
    }
    return total;
}

// Position of the `n`th set bit of `mask`, counting from 1.
fn mask_nth_set_bit(mask: BlockMask, n: u32) -> u32 {
    var k = n;
    var word = 0u;
    for (var w = 0u; w < MASK_WORDS; w++) {
        let ones = countOneBits(mask[w]);
        if k <= ones || w == MASK_WORDS - 1u {
            word = w;
            break;
        }
        k -= ones;
    }
    return word * WORD_BITS + nth_set_bit(mask[word], k);
}

// The crate's `search_up_down`: after a window moves and `pivot`'s count is
// up to date, scans the omnigram's blocks from the pivot's towards the one
// with the result, and returns the result's value. Leaves the pivot at that
// block, so the next window's search takes that block first if it goes up,
// and the one below if it goes down.
fn solve(center: vec2<i32>, pivot: ptr<function, Pivot>) -> u32 {
    let rank = window_rank(center);
    var mask: BlockMask;
    if (*pivot).count >= rank {
        for (var i = 0u; i < MAX_BLOCKS; i++) {
            (*pivot).block -= 1u;
            mask = block_mask((*pivot).block, center);
            (*pivot).count -= mask_ones(mask);
            if (*pivot).count < rank {
                break;
            }
        }
    } else {
        for (var i = 0u; i < MAX_BLOCKS; i++) {
            mask = block_mask((*pivot).block, center);
            let ones = mask_ones(mask);
            if (*pivot).count + ones >= rank {
                break;
            }
            (*pivot).count += ones;
            (*pivot).block += 1u;
        }
    }
    return entry_value(omnigram[tile.first_block + (*pivot).block][mask_nth_set_bit(mask, rank - (*pivot).count)]);
}

// Where seed number `seed` is on the seed grid.
fn seed_at(seed: u32) -> vec2<u32> {
    return vec2<u32>(seed % SEEDS.x, seed / SEEDS.x);
}

// The output pixel of the seed at `seed` on the seed grid.
fn seed_output(seed: vec2<u32>) -> vec2<u32> {
    return SEED_OFFSET + seed * SPACING;
}

// Whether input tile pixel `pixel` is in some window: the tile's rows nearer
// its edges than the radius are inset as the window's are.
fn covered(pixel: vec2<u32>) -> bool {
    let edge = min(pixel, dims.in_tile - 1u - pixel);
    return edge.y >= tile.radius || edge.x >= insets[edge.y];
}

// Moves a window one pixel, by `step`, from center `origin`, keeping `pivot`'s
// count: adds the pixels it gains past its leading edge in blocks below the
// pivot's, and subtracts those it loses.
fn update_count(origin: vec2<i32>, step: vec2<i32>, pivot: ptr<function, Pivot>) {
    let radius = i32(tile.radius);
    let across = abs(step.yx);
    for (var row = 0u; row < MAX_DIAMETER; row++) {
        let k = i32(row);
        if k > 2 * radius {
            break;
        }
        let half_chord = radius - i32(insets[k]);
        let line = origin + across * (k - radius);
        let leading = vec2<u32>(line + step * (half_chord + 1));
        let trailing = vec2<u32>(line - step * half_chord);
        (*pivot).count += u32(ordinal_below(leading, (*pivot).block));
        (*pivot).count -= u32(ordinal_below(trailing, (*pivot).block));
    }
}

// Called by every thread: turns the table's counts, complete after a barrier,
// into each digit's first position, an entry per thread in the scan's order.
fn digit_starts(lid: u32) {
    let counts = &table[0];
    let bin = scan_order(lid);
    let start = exclusive_scan(lid, atomicLoad(&counts[bin]));
    atomicStore(&counts[bin], start);
    workgroupBarrier();
}

// Called by every thread, with its item of the round, `order`th in it, with
// `digit`, `TABLE_BINS` for none: the item's position, after the items of
// earlier rounds: the digit's next position plus the items with the same
// digit before it in the round, so that each digit's items keep their order.
// Subgroups rank them where `ballot_ranks` says they can; otherwise each item
// counts the round's digits before its own.
fn place_in_round(lid: u32, order: u32, digit: u32, ballot_ranks: bool) -> u32 {
    if ballot_ranks {
        return ballot_place(lid, digit);
    }
    let counts = &table[0];
    round_digits[order] = digit;
    workgroupBarrier();
    var at = 0u;
    if digit < TABLE_BINS {
        at = atomicLoad(&counts[digit]);
        for (var other = 0u; other < WORKGROUP; other++) {
            if other >= order {
                break;
            }
            at += u32(round_digits[other] == digit);
        }
    }
    workgroupBarrier();
    if digit < TABLE_BINS {
        atomicAdd(&counts[digit], 1u);
    }
    workgroupBarrier();
    return at;
}

// Called by every thread: the 16-bit sort, a stable counting sort by each
// byte in turn, which places each pixel as the one-pass sort does. Each round
// deals the workgroup's items out in the scan's order, so that subgroups can
// rank them. The low byte's pass takes the pixels in order into `pairs`; the
// high byte's takes `pairs` in that order, and keeps each pixel's block in
// `pairs` past the tile's sorted pairs, from which a last pass writes the
// ordinal image a pair of pixels at a time.
fn radix_sort(lid: u32, pixels: u32, in_tile: u32) {
    let counts = &table[0];
    let elements = dims.elements;
    let first_pair = tile.slot * (dims.num_blocks * BLOCK + pixels);
    let first_block_of_pixel = first_pair + dims.num_blocks * BLOCK;
    let low = TABLE_BINS - 1u;

    for (var round = 0u; round < PIXEL_ROUNDS; round++) {
        let i = round * WORKGROUP + lid;
        if i >= pixels {
            break;
        }
        let pixel = vec2<u32>(i % in_tile, i / in_tile);
        if covered(pixel) {
            atomicAdd(&counts[read_input(pixel) & low], 1u);
        }
    }
    workgroupBarrier();
    // Both need a barrier since `start_scan`.
    let order = scan_order(lid);
    let ballot_ranks = uses_ballot_ranks(lid);
    digit_starts(lid);
    for (var round = 0u; round < PIXEL_ROUNDS; round++) {
        if round * WORKGROUP >= pixels {
            break;
        }
        let i = round * WORKGROUP + order;
        let pixel = vec2<u32>(i % in_tile, i / in_tile);
        var value = 0u;
        var digit = TABLE_BINS;
        if i < pixels && covered(pixel) {
            value = read_input(pixel);
            digit = value & low;
        }
        let at = place_in_round(lid, order, digit, ballot_ranks);
        if digit < TABLE_BINS {
            pairs[first_pair + at] = vec2<u32>(value, pack_coord(pixel));
        }
    }
    storageBarrier();

    atomicStore(&counts[lid], 0u);
    workgroupBarrier();
    for (var round = 0u; round < PIXEL_ROUNDS; round++) {
        let k = round * WORKGROUP + lid;
        if k >= elements {
            break;
        }
        atomicAdd(&counts[pairs[first_pair + k].x >> DIGIT_BITS], 1u);
    }
    workgroupBarrier();
    digit_starts(lid);
    for (var round = 0u; round < PIXEL_ROUNDS; round++) {
        if round * WORKGROUP >= elements {
            break;
        }
        let k = round * WORKGROUP + order;
        var pair = vec2<u32>(0u);
        var digit = TABLE_BINS;
        if k < elements {
            pair = pairs[first_pair + k];
            digit = pair.x >> DIGIT_BITS;
        }
        let at = place_in_round(lid, order, digit, ballot_ranks);
        if digit < TABLE_BINS {
            let block = at >> SHIFT;
            omnigram[tile.first_block + block][at % BLOCK] = pair.y;
            let pixel = unpack_coord(pair.y);
            pairs[first_block_of_pixel + pixel.y * in_tile + pixel.x].x = block;
        }
    }
    // Both, as before the seeds' searches: the last pass reads blocks that
    // other threads wrote.
    storageBarrier();
    workgroupBarrier();

    let groups = row_groups(in_tile);
    for (var round = 0u; round < GROUP_ROUNDS; round++) {
        let group = round * WORKGROUP + lid;
        if group >= groups * in_tile {
            break;
        }
        let first = vec2<u32>(group % groups * GROUP_PIXELS, group / groups);
        var word = 0u;
        for (var k = 0u; k < GROUP_PIXELS; k++) {
            let pixel = first + vec2<u32>(k, 0u);
            if pixel.x < in_tile && covered(pixel) {
                word |= group_ordinal(pairs[first_block_of_pixel + pixel.y * in_tile + pixel.x].x, k);
            }
        }
        write_ordinal_group(group, word);
    }
}

// `HorizontalSweep` and `VerticalSweep`: moves the window of output pixel
// `out`, in seed row `seed_row`, along `axis`, forwards or backwards, through
// its share of the gap to the next seed or seed row, filtering each pixel it
// reaches. It starts from `out`'s pivot, `start`, and with `record`, keeps
// each pixel's pivot in the seed row in turn.
//
// Called by every thread, the same number of steps along `axis` whichever
// way it goes, so that `solve_any` has all of a subgroup's threads; those
// that aren't `busy`, or are past their share, only take part in it.
fn sweep(out: vec2<u32>, start: Pivot, seed_row: u32, axis: vec2<u32>, forwards: bool, record: bool, busy: bool) {
    let step = vec2<i32>(axis) * select(-1, 1, forwards);
    let steps = dot(select(SEED_OFFSET, SPACING - 1u - SEED_OFFSET, forwards), axis);
    let most_steps = dot(MOST_STEPS, axis);
    var pivot = start;
    var center = vec2<i32>(out + tile.radius);
    for (var i = 0u; i < max(MOST_STEPS.x, MOST_STEPS.y); i++) {
        if i >= most_steps {
            break;
        }
        let moving = busy && i < steps;
        if moving {
            update_count(center, step, &pivot);
            center += step;
        }
        let value = solve_any(center, &pivot, moving);
        if moving {
            let at = vec2<u32>(center) - tile.radius;
            write_output(at, value);
            if record {
                seed_rows[seed_row][at.x] = pivot;
            }
        }
    }
}

// Called by every thread first: what workgroup `workgroup` of the dispatch
// filters, into `tile`.
fn start_tile(workgroup: vec3<u32>, workgroups: vec3<u32>, lid: u32) {
    start_scan(lid);
    let index = dims.tile_base + workgroup.x;
    let slot = workgroup.y * workgroups.x + workgroup.x;
    let in_tile = dims.in_tile;
    let radius = (in_tile - OUT_TILE) / 2u;
    let origin = vec2<u32>(index % dims.tile_columns, index / dims.tile_columns) * OUT_TILE;
    tile = Tile(
        origin,
        vec2<i32>(origin) - i32(radius),
        workgroup.y,
        radius,
        slot,
        slot * dims.num_blocks,
        slot * in_tile * in_tile,
    );
}

// The tile's sort: sorts its pixels into its omnigram, and writes its ordinal
// image, for `filter_tile`.
fn sort_tile(lid: u32) {
    let slot = tile.slot;
    let in_tile = dims.in_tile;
    let pixels = in_tile * in_tile;
    let num_blocks = dims.num_blocks;

    // Sorts the tile's pixels by value, with their coordinates, which the CUDA
    // code packs and hands to CUB's segmented radix sort. A counting sort
    // doesn't keep equal values in order, but the result doesn't depend on
    // how ties are ordered: any order gives a window the same values. As in
    // the crate's `sort_in_one`, where the table is larger than a pass over it
    // costs, only its entries from the tile's lowest value to its highest are
    // used.
    //
    // The table is all zeros on the way in, as workgroup memory and buffers
    // start and as the seeds' counts below leave a buffer's for the next
    // tile, so it needs no pass to clear it first, and the range is found
    // while counting.
    if RADIX {
        radix_sort(lid, pixels, in_tile);
    } else {
    let counts = &table[select(slot, 0u, TABLE_ON_CHIP)];
    var thread_lowest = 0u;
    var thread_highest = NUM_BINS - 1u;
    if TRACK_RANGE {
        thread_lowest = NUM_BINS - 1u;
        thread_highest = 0u;
    }
    for (var round = 0u; round < PIXEL_ROUNDS; round++) {
        let i = round * WORKGROUP + lid;
        if i >= pixels {
            break;
        }
        let pixel = vec2<u32>(i % in_tile, i / in_tile);
        if covered(pixel) {
            let value = read_input(pixel);
            atomicAdd(&counts[value], 1u);
            if TRACK_RANGE {
                thread_lowest = min(thread_lowest, value);
                thread_highest = max(thread_highest, value);
                let group = value / GROUP_BINS;
                atomicOr(&occupied[group / 32u], 1u << (group % 32u));
            }
        }
    }
    if TRACK_RANGE {
        atomicMax(&highest, thread_highest);
        atomicMax(&lowest_below_top, NUM_BINS - 1u - thread_lowest);
    }
    // A buffer's table needs the storage barrier too.
    if !TABLE_ON_CHIP {
        storageBarrier();
    }
    workgroupBarrier();
    var first_bin = 0u;
    var end_bin = NUM_BINS;
    if TRACK_RANGE {
        first_bin = NUM_BINS - 1u - atomicLoad(&lowest_below_top);
        end_bin = atomicLoad(&highest) + 1u;
    }

    // Exclusive prefix sum of the counts: each thread sums a run of the table,
    // the threads' sums are scanned, and each thread then fills in its run.
    // The runs follow the scan's order, which may not be the threads', and
    // are of whole groups, of which only the occupied are read. A group's
    // entries outside the range are zeros, so they add nothing.
    let first_group = first_bin / GROUP_BINS;
    let end_group = (end_bin + GROUP_BINS - 1u) / GROUP_BINS;
    let per_thread = (end_group - first_group + WORKGROUP - 1u) / WORKGROUP;
    let run_start = min(first_group + scan_order(lid) * per_thread, end_group);
    let run_end = min(run_start + per_thread, end_group);
    var run_sum = 0u;
    for (var j = 0u; j < GROUPS_PER_THREAD; j++) {
        let group = run_start + j;
        if group >= run_end {
            break;
        }
        if group_occupied(group) {
            for (var k = 0u; k < GROUP_BINS; k++) {
                run_sum += atomicLoad(&counts[group * GROUP_BINS + k]);
            }
        }
    }
    var position = exclusive_scan(lid, run_sum);
    for (var j = 0u; j < GROUPS_PER_THREAD; j++) {
        let group = run_start + j;
        if group >= run_end {
            break;
        }
        if group_occupied(group) {
            for (var k = 0u; k < GROUP_BINS; k++) {
                let bin = group * GROUP_BINS + k;
                let n = atomicLoad(&counts[bin]);
                atomicStore(&counts[bin], position);
                position += n;
            }
        }
    }
    if !TABLE_ON_CHIP {
        storageBarrier();
    }
    workgroupBarrier();

    // Places each pixel, and writes its block to the ordinal image as it goes:
    // each pixel's block in the omnigram, unquantized in the buffer, as in
    // the crate, and on chip clamped to a byte around the blocks that can
    // hold results, as the CUDA code does. A thread places a group of pixels
    // side by side, and writes their word of the ordinal image whole. Pixels
    // outside every window get 0, since nothing reads them.
    let groups = row_groups(in_tile);
    for (var round = 0u; round < GROUP_ROUNDS; round++) {
        let group = round * WORKGROUP + lid;
        if group >= groups * in_tile {
            break;
        }
        let first = vec2<u32>(group % groups * GROUP_PIXELS, group / groups);
        var word = 0u;
        for (var k = 0u; k < GROUP_PIXELS; k++) {
            let pixel = first + vec2<u32>(k, 0u);
            if pixel.x < in_tile && covered(pixel) {
                let value = read_input(pixel);
                let at = atomicAdd(&counts[value], 1u);
                let block = at >> SHIFT;
                omnigram[tile.first_block + block][at % BLOCK] = pack_coord(pixel);
                word |= group_ordinal(block, k);
            }
        }
        write_ordinal_group(group, word);
    }

    // Clears a buffer's table for the next tile, once every thread is done
    // placing; workgroup memory starts each workgroup as zeros.
    if !TABLE_ON_CHIP {
        storageBarrier();
        workgroupBarrier();
        for (var round = 0u; round < BINS_PER_THREAD; round++) {
            let bin = first_group * GROUP_BINS + round * WORKGROUP + lid;
            if bin >= end_group * GROUP_BINS {
                break;
            }
            if group_occupied(bin / GROUP_BINS) {
                atomicStore(&counts[bin], 0u);
            }
        }
    }
    }
    // As in the crate, the last block is padded with the tile's corner, which
    // no window covers: fewer than a block's pixels.
    for (var round = 0u; round < (BLOCK + WORKGROUP - 1u) / WORKGROUP; round++) {
        let at = dims.elements + round * WORKGROUP + lid;
        if at >= num_blocks * BLOCK {
            break;
        }
        omnigram[tile.first_block + (at >> SHIFT)][at % BLOCK] = pack_coord(vec2<u32>(0u));
    }
    // The storage barrier only for an ordinal image in a buffer, which the
    // seeds read next: the omnigram is next read after the seeds' own.
    if !ORDINAL_ON_CHIP {
        storageBarrier();
    }
    workgroupBarrier();
}

// The tile's filtering, once `sort_tile` has filled its omnigram and ordinal
// image: solves the seeds and sweeps the windows.
fn filter_tile(lid: u32) {
    let radius = tile.radius;
    let num_blocks = dims.num_blocks;

    // The crate's `solve_first_pixel`: counts each seed's window's pixels by
    // their blocks in the ordinal image, where the CUDA code's
    // `SolveSeedPixels` tests every pixel of the tile against the window. In
    // two passes, so that the counts stay in workgroup memory: by superblock,
    // to find each seed's superblock, a thread per seed, then by block within
    // that superblock alone, to find its block. `seed_bins` starts the tile
    // as zeros, as workgroup memory does.
    count_seed_windows(lid, true);
    workgroupBarrier();
    if lid < NUM_SEEDS {
        let rank = seed_rank(lid);
        var pivot = Pivot(0u, 0u);
        for (var j = 0u; j < NUM_SUPERS - 1u; j++) {
            let n = seed_count(lid, pivot.block);
            if pivot.count + n >= rank {
                break;
            }
            pivot.count += n;
            pivot.block++;
        }
        seed_supers[lid] = pivot;
    }
    workgroupBarrier();
    for (var round = 0u; round < (NUM_SEEDS / 2u * SEED_BINS + WORKGROUP - 1u) / WORKGROUP; round++) {
        let bin = round * WORKGROUP + lid;
        if bin < NUM_SEEDS / 2u * SEED_BINS {
            atomicStore(&seed_bins[bin / SEED_BINS][bin % SEED_BINS], 0u);
        }
    }
    workgroupBarrier();
    count_seed_windows(lid, false);
    workgroupBarrier();
    if lid < NUM_SEEDS {
        let rank = seed_rank(lid);
        let super_block = seed_supers[lid];
        var pivot = Pivot(super_block.block << SUPER_SHIFT, super_block.count);
        for (var j = 0u; j < SUPER_BLOCKS - 1u; j++) {
            let n = seed_count(lid, j);
            if pivot.count + n >= rank {
                break;
            }
            pivot.count += n;
            pivot.block++;
        }
        let seed = seed_at(lid);
        let out = seed_output(seed);
        let mask = block_mask(pivot.block, vec2<i32>(out + radius));
        write_output(out, entry_value(omnigram[tile.first_block + pivot.block][mask_nth_set_bit(mask, rank - pivot.count)]));
        seed_rows[seed.y][out.x] = pivot;
    }
    workgroupBarrier();

    // From each seed, moves the window left and right to fill in the seed
    // rows, on the first threads, with the rest taking part.
    {
        let seed = seed_at(lid % NUM_SEEDS);
        let out = seed_output(seed);
        sweep(out, seed_rows[seed.y][out.x], seed.y, vec2<u32>(1u, 0u), lid >= NUM_SEEDS, true, lid < 2u * NUM_SEEDS);
    }
    workgroupBarrier();

    // From each seed row, moves the windows up and down to fill in the tile,
    // in the same number of rounds on every thread.
    const COLUMNS: u32 = 2u * SEEDS.y * OUT_TILE;
    for (var round = 0u; round < (COLUMNS + WORKGROUP - 1u) / WORKGROUP; round++) {
        let item = round * WORKGROUP + lid;
        let seed_row = item / OUT_TILE % SEEDS.y;
        let out = vec2<u32>(item % OUT_TILE, seed_output(vec2<u32>(0u, seed_row)).y);
        sweep(out, seed_rows[seed_row][out.x], seed_row, vec2<u32>(0u, 1u), item % COLUMNS >= SEEDS.y * OUT_TILE, false, item < COLUMNS);
    }
}

// Sorts and filters each tile in one kernel, so that a GPU overlaps one
// tile's sort with another's sweeps, whichever sort the tile takes.
@compute @workgroup_size(WORKGROUP)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(num_workgroups) workgroups: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    start_tile(workgroup, workgroups, lid);
    sort_tile(lid);
    filter_tile(lid);
}
