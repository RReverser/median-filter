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

// `webgpu.wgsl`'s prefix sum on a device with subgroups: each subgroup
// scans its threads' values in hardware, and each thread adds the totals of
// the subgroups before its own, after a single barrier. The functions are
// `webgpu_scan.wgsl`'s.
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

// Called by every thread first.
fn start_scan(lid: u32) {
    lane_order = subgroupExclusiveAdd(1u);
    let lanes = subgroupAdd(1u);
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
    for (var subgroup = 0u; subgroup < subgroup_index; subgroup++) {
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
    for (var subgroup = 0u; subgroup < subgroup_index; subgroup++) {
        below += partial_sums[subgroup];
    }
    return below;
}
