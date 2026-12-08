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

// `webgpu.wgsl`'s prefix sum and search on a device without subgroups: a
// Hillis–Steele scan over every thread's value, a pair of barriers per
// doubling step, and each window searched on its own thread.
// `webgpu_scan_subgroups.wgsl` has the same functions with subgroups.

// Called by every thread first.
fn start_scan(lid: u32) {}

// The thread's place in the scan's order, from 0 to `WORKGROUP - 1`, after
// a barrier since `start_scan`.
fn scan_order(lid: u32) -> u32 {
    return lid;
}

// Called by every thread: the sum of `value` over the threads before this
// one in the scan's order.
fn exclusive_scan(lid: u32, value: u32) -> u32 {
    partial_sums[lid] = value;
    workgroupBarrier();
    // Doublings of the step up to the workgroup's size.
    const DOUBLINGS: u32 = 32u - countLeadingZeros(WORKGROUP - 1u);
    for (var doubling = 0u; doubling < DOUBLINGS; doubling++) {
        let step = 1u << doubling;
        var addend = 0u;
        if lid >= step {
            addend = partial_sums[lid - step];
        }
        workgroupBarrier();
        partial_sums[lid] += addend;
        workgroupBarrier();
    }
    return partial_sums[lid] - value;
}

// Called by every thread: whether the 16-bit sort's rounds are ranked by
// subgroups, which needs them.
fn uses_ballot_ranks(lid: u32) -> bool {
    return false;
}

// Never called without subgroups.
fn ballot_place(lid: u32, digit: u32) -> u32 {
    return 0u;
}

// Called by every thread together: `solve` for each thread that's `busy`,
// returning its result. Without subgroups, each thread searches alone.
fn solve_any(center: vec2<i32>, pivot: ptr<function, Pivot>, busy: bool) -> u32 {
    if busy {
        return solve(center, pivot);
    }
    return 0u;
}
