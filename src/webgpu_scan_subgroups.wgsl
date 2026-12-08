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

// Called by every thread first.
fn start_scan(lid: u32) {
    lane_order = subgroupExclusiveAdd(1u);
    let lanes = subgroupAdd(1u);
    cooperative = BLOCK == WORD_BITS && all(subgroupBallot(true) == vec4<u32>(~0u, 0u, 0u, 0u));
    // The first active thread numbers the subgroup: `subgroupElect` would
    // pick the same one, but wgpu's compiler doesn't have it yet.
    var index = 0u;
    if lane_order == 0u {
        index = atomicAdd(&subgroups_seen, 1u);
        partial_sums[MAX_SUBGROUPS + index] = lanes;
    }
    subgroup_index = subgroupMax(index);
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
    let rank = dims.rank;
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
        for (var lane = 0u; lane < WORD_BITS; lane++) {
            if pending == 0u {
                break;
            }
            // `firstTrailingBit(pending)`, which Chrome's compiler builds
            // from shifts and selects rather than a single instruction.
            let thread = countOneBits(~pending & (pending - 1u));
            pending &= pending - 1u;
            let block = subgroupShuffle(wanted, thread);
            let window = subgroupShuffle(center, thread);
            let inside = in_circle(omnigram[tile.first_block + block][lane_order], window);
            let bits = subgroupBallot(inside).x;
            if lane_order == thread {
                mask = bits;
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
