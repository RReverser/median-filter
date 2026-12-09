// Copyright 2026 Ingvar Stepanyan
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

// `webgpu.wgsl`'s prefix sum and search on a device with subgroups: each
// subgroup scans its threads' values in hardware, and each thread adds the
// totals of the subgroups before its own, after a single barrier, and a
// subgroup of a block's size searches its windows' blocks together. The
// functions are `webgpu_scan.wgsl`'s.
//
// WGSL promises neither that subgroups take consecutive threads nor that
// they're full, so the scan's order is the subgroups', and their active
// threads' within each, rather than the threads' own. Subgroups number
// themselves, rather than by `subgroup_id`, which not every browser has.

// The most subgroups a workgroup has: WebGPU's subgroups have at least 4
// threads. `partial_sums` holds their totals in its first such entries, and
// their threads in the next.
const MAX_SUBGROUPS: u32 = WORKGROUP / 4u;

// Subgroups numbered so far.
var<workgroup> subgroups_seen: atomic<u32>;

// The thread's subgroup's number, and its place among the subgroup's
// active threads.
var<private> subgroup_index: u32;
var<private> lane_order: u32;
// Whether the thread's subgroup searches its windows' blocks together, in
// `solve_any`: with exactly a block's threads, all active, so that the
// `n`th tests the block's `n`th pixel and the ballot is the block's mask.
var<private> cooperative: bool;

// Subgroups of a word's threads, all active.
var<workgroup> full_subgroups: atomic<u32>;
// Whether every subgroup is of a word's threads, all active, as
// `uses_ballot_ranks` finds it.
var<workgroup> all_full: u32;
// The 16-bit sort's count of each digit's items in a round per subgroup, a
// byte each, four subgroups to a word: with every subgroup full, the
// workgroup has `WORKGROUP / WORD_BITS` of them, and each has at most a
// word's items of a digit.
const SUBGROUP_WORDS: u32 = WORKGROUP / WORD_BITS / 4u;
var<workgroup> round_counts: array<atomic<u32>, select(1u, TABLE_BINS * SUBGROUP_WORDS, RADIX)>;

// Called by every thread first.
fn start_scan(lid: u32) {
    lane_order = subgroupExclusiveAdd(1u);
    let lanes = subgroupAdd(1u);
    let full = all(subgroupBallot(true) == vec4<u32>(~0u, 0u, 0u, 0u));
    cooperative = BLOCK == WORD_BITS && full;
    // The first active thread numbers the subgroup: `subgroupElect` would
    // pick the same one, but wgpu's compiler doesn't have it yet.
    var index = 0u;
    if lane_order == 0u {
        index = atomicAdd(&subgroups_seen, 1u);
        partial_sums[MAX_SUBGROUPS + index] = lanes;
        if full {
            atomicAdd(&full_subgroups, 1u);
        }
    }
    subgroup_index = subgroupMax(index);
}

// Called by every thread, after a barrier since `start_scan`: whether the
// 16-bit sort's rounds are ranked by `ballot_place`, which needs every
// subgroup full, of a word's threads.
fn uses_ballot_ranks(lid: u32) -> bool {
    if lid == 0u {
        all_full = u32(atomicLoad(&full_subgroups) == WORKGROUP / WORD_BITS);
    }
    return workgroupUniformLoad(&all_full) != 0u;
}

// Sum of a word's four bytes, each at most a word's items, so that the sum
// fits the top byte.
fn byte_sum(word: u32) -> u32 {
    return (word * 0x01010101u) >> 24u;
}

// Called by every thread, as `place_in_round`, with every subgroup full and
// a round's items dealt out in the scan's order. Each subgroup finds the
// threads with the thread's digit from a ballot per bit of it, and the
// thread's rank among them; the first of them adds their count to the
// subgroup's byte for the digit, and the thread's position follows the
// digit's items in the subgroups before its own. Then each thread adds one
// digit's round's items to its entry of the table, and clears its bytes.
fn ballot_place(lid: u32, digit: u32) -> u32 {
    let counts = &table[0];
    let valid = digit < TABLE_BINS;
    var same = subgroupBallot(valid).x;
    for (var bit = 0u; bit < DIGIT_BITS; bit++) {
        let one = extractBits(digit, bit, 1u) != 0u;
        let ones = subgroupBallot(one).x;
        same &= select(~ones, ones, one);
    }
    let rank = countOneBits(same & ((1u << lane_order) - 1u));
    let word = subgroup_index / 4u;
    let shift = subgroup_index % 4u * 8u;
    if valid && rank == 0u {
        atomicAdd(&round_counts[digit * SUBGROUP_WORDS + word], countOneBits(same) << shift);
    }
    workgroupBarrier();
    var at = 0u;
    if valid {
        at = atomicLoad(&counts[digit]) + rank;
        for (var w = 0u; w < SUBGROUP_WORDS; w++) {
            let bytes = atomicLoad(&round_counts[digit * SUBGROUP_WORDS + w]);
            if w < word {
                at += byte_sum(bytes);
            } else if w == word {
                at += byte_sum(bytes & ((1u << shift) - 1u));
            }
        }
    }
    workgroupBarrier();
    var total = 0u;
    for (var w = 0u; w < SUBGROUP_WORDS; w++) {
        total += byte_sum(atomicExchange(&round_counts[lid * SUBGROUP_WORDS + w], 0u));
    }
    atomicAdd(&counts[lid], total);
    workgroupBarrier();
    return at;
}

// The thread's place in the scan's order, from 0 to `WORKGROUP - 1`, after
// a barrier since `start_scan`.
fn scan_order(lid: u32) -> u32 {
    var order = lane_order;
    for (var subgroup = 0u; subgroup < MAX_SUBGROUPS; subgroup++) {
        if subgroup >= subgroup_index {
            break;
        }
        order += partial_sums[MAX_SUBGROUPS + subgroup];
    }
    return order;
}

// Called by every thread: the sum of `value` over the threads before this
// one in the scan's order.
fn exclusive_scan(lid: u32, value: u32) -> u32 {
    var below = subgroupExclusiveAdd(value);
    let total = subgroupAdd(value);
    if lane_order == 0u {
        partial_sums[subgroup_index] = total;
    }
    workgroupBarrier();
    for (var subgroup = 0u; subgroup < MAX_SUBGROUPS; subgroup++) {
        if subgroup >= subgroup_index {
            break;
        }
        below += partial_sums[subgroup];
    }
    return below;
}

// Called by every thread of the subgroup together: `solve` for each thread
// that's `busy`, returning its result. As the CUDA code's sweeps do with a
// warp, while any thread still needs a block, the whole subgroup tests each
// such thread's next block for that thread's window, a pixel per thread, and
// the ballot gives the thread the block's mask: the block's pixels are read
// side by side, once per window, and no thread waits on another's search.
fn solve_any(center: vec2<i32>, pivot: ptr<function, Pivot>, busy: bool) -> u32 {
    if !cooperative {
        if busy {
            return solve(center, pivot);
        }
        return 0u;
    }
    let rank = window_rank(center);
    let down = (*pivot).count >= rank;
    var searching = busy;
    var mask = 0u;
    // A block per searching thread per round, and a last round with none.
    for (var round = 0u; round <= MAX_BLOCKS; round++) {
        var pending = subgroupBallot(searching).x;
        if pending == 0u {
            break;
        }
        let wanted = select((*pivot).block, (*pivot).block - 1u, down);
        // Two searching threads at a time, both their blocks' pixels loaded
        // before either is tested, so that the loads wait on memory together.
        for (var lane = 0u; lane < WORD_BITS; lane += 2u) {
            if pending == 0u {
                break;
            }
            // `firstTrailingBit(pending)`, which Chrome's compiler builds
            // from shifts and selects rather than a single instruction;
            // `WORD_BITS` for none left. The trailing zeros' mask is
            // `(pending & (0u - pending)) - 1u`, not the equal
            // `~pending & (pending - 1u)`, which Intel's driver 32.0.101.8804
            // compiles wrong through both Vulkan and D3D12 (32.0.101.9175
            // gets it right), so that few threads ever get their blocks
            // tested and their searches run off the omnigram.
            let first = countOneBits((pending & (0u - pending)) - 1u);
            pending &= pending - 1u;
            let second = countOneBits((pending & (0u - pending)) - 1u);
            pending &= pending - 1u;
            let first_coord = omnigram[tile.first_block + subgroupShuffle(wanted, first)][lane_order];
            let second_coord = omnigram[tile.first_block + subgroupShuffle(wanted, min(second, WORD_BITS - 1u))][lane_order];
            let first_bits = subgroupBallot(in_circle(first_coord, subgroupShuffle(center, first))).x;
            if lane_order == first {
                mask = first_bits;
            }
            if second < WORD_BITS {
                let second_bits = subgroupBallot(in_circle(second_coord, subgroupShuffle(center, second))).x;
                if lane_order == second {
                    mask = second_bits;
                }
            }
        }
        // As `solve` steps, from the block just tested.
        if searching {
            let ones = countOneBits(mask);
            if down {
                (*pivot).block -= 1u;
                (*pivot).count -= ones;
                searching = (*pivot).count >= rank;
            } else if (*pivot).count + ones >= rank {
                searching = false;
            } else {
                (*pivot).count += ones;
                (*pivot).block += 1u;
            }
        }
    }
    if !busy {
        return 0u;
    }
    return entry_value(omnigram[tile.first_block + (*pivot).block][nth_set_bit(mask, rank - (*pivot).count)]);
}
