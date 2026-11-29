// Copyright 2025 Google LLC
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

#![warn(
    trivial_casts,
    trivial_numeric_casts,
    clippy::pedantic,
    clippy::nursery,
    unused_qualifications
)]
#![expect(clippy::too_many_arguments, clippy::similar_names)]
#![allow(clippy::too_many_lines)]

// FFI to existing C++ implementation
#[cfg(feature = "test")]
pub mod ffi;

use bytemuck::{Pod, TransparentWrapper, TransparentWrapperAlloc, Zeroable};
use image::{GenericImageView, ImageBuffer, Luma};
use itertools::izip;
use ndarray::parallel::prelude::*;
use ndarray::{
    Array2 as Gray, ArrayRef2, ArrayView2 as ReadViewGray, ArrayViewMut2 as WriteViewGray, Axis, s,
};
use num_traits::PrimInt;
use soa_rs::{Soa, Soars};
use std::any::type_name;
use std::cmp::{max, min};
use std::fmt::{Debug, Display};
use std::ops::{AddAssign, SubAssign};
use voracious_radix_sort::{RadixKey, Radixable};
use wide::{i16x16, u8x32, u32x8};

// The fast isotropic median filter is built on several techniques working
// together. First, tiles of the input 16-bit image are reversibly transformed
// to an "ordinal" space where each pixel value is unique. A lookup table is
// created which specifies where each ordinal value can be found within the
// tile. From this, the binary histogram of each circular window within the tile
// can be dynamically computed. After the solution is computed for a given
// output pixel, the circular window is "slid" down one pixel, and the histogram
// search direction and distance updated. (For instance, suppose the value 'p'
// is 50th of 99 values in a circular window. When we slide the window down one
// pixel we might find that 'p' is now 45th of the 99 values in the new window,
// so we must search the histogram upward to find 5 more values.) This window-
// sliding and updating can be processed efficiently for several adjacent
// columns at once. Finally, the ordinal transform is reversed to produce the
// final output for that tile.

const MAXIMUM_FILTER_RADIUS: usize = 100;

// Empirical threshold for switching between quantized 8-bit and full 16-bit
// ordinal images.
const MAXIMUM_QUANTIZED_RADIUS: usize = 32;

// When set, the last row of solutions for each tile is encoded and forwarded to
// the next tile, avoiding an expensive initialization step. Set up here as a
// constant, to enable easier future debugging if needed.
const FEED_FORWARD: bool = true;

// In this simplified implementation the output tile size is fixed at 64x64
// pixels, but in principle it could go as high as 248x248.
const MAX_OUTPUT_TILE_COLS: usize = 248;

const TARGET_OUTPUT_PIXELS_PER_BLOCK: usize = 65536;

const PIVOT_STEP: u16 = 64;

// The 'FindRank()' function that searches the compound histogram is templatized
// by search direction.
#[derive(Clone, Copy, Debug, PartialEq)]
enum SearchDirection {
    Upward,
    Downward,
}

#[derive(Clone, Copy, Debug)]
struct PixelOffset {
    dx: i8,
    dy: i8,
}

#[derive(Default, Debug, Clone, Copy, Soars)]
struct Pivot<O: OrdinalType> {
    value: O,
    count: u16,
}

// TODO: use https://crates.io/crates/has_fast_pdep to skip on AMD.
#[cfg(target_feature = "bmi2")]
#[inline(always)]
fn nth_bit_pos_pdep(mask: u64, n: u16) -> u16 {
    unsafe { std::arch::x86_64::_pdep_u64(1 << (n - 1), mask) }.trailing_zeros() as u16
}

// TODO: replace with better polyfill, look at https://github.com/zwegner/zp7.
#[cfg(not(target_feature = "bmi2"))]
pub fn nth_bit_pos_pdep(mask: u64, n: u16) -> u16 {
    let mut count = n;
    for i in 0..64 {
        count -= ((mask >> i) & 1) as u16;
        if count == 0 {
            return i;
        }
    }
    0
}

impl<O: OrdinalType> PivotRefMut<'_, O> {
    #[tracing::instrument(level = "debug", skip_all, fields(O = type_name::<O>()))]
    fn search_up_down<C: OrdinalType>(
        self,
        col: usize,
        row: usize,
        threshold: usize,
        rank: u16,
        omnigram: &Omnigram<C>,
    ) -> u16 {
        let mut count_val = *self.count;
        let mut pivot_val = self.value.cast_to_u16();
        let direction = if count_val < rank {
            SearchDirection::Upward
        } else {
            SearchDirection::Downward
        };

        debug_assert!(pivot_val.is_multiple_of(PIVOT_STEP));

        let (lo, hi) = omnigram.0.split_at(usize::from(pivot_val / PIVOT_STEP));

        match direction {
            SearchDirection::Downward => {
                for chunk in lo.iter().rev() {
                    let cmp = chunk.cmp(col, row, threshold);

                    let cmp_count = cmp.count_ones() as u16;

                    if cmp_count > count_val - rank {
                        // The solution is in this chunk, store the aligned pivot and iterate through elements.

                        *self.value = O::cast_from_u16(pivot_val);
                        *self.count = count_val;

                        return pivot_val
                            - (nth_bit_pos_pdep(cmp.reverse_bits(), count_val - rank + 1) + 1);
                    }

                    pivot_val -= PIVOT_STEP;
                    count_val -= cmp_count;
                }
            }
            SearchDirection::Upward => {
                for chunk in hi {
                    let cmp = chunk.cmp(col, row, threshold);

                    let cmp_count = cmp.count_ones() as u16;

                    if cmp_count >= rank - count_val {
                        // The solution is in this chunk, store the aligned pivot and iterate through elements.

                        *self.value = O::cast_from_u16(pivot_val);
                        *self.count = count_val;

                        return pivot_val + nth_bit_pos_pdep(cmp, rank - count_val);
                    }

                    pivot_val += PIVOT_STEP;
                    count_val += cmp_count;
                }
            }
        }

        pivot_val
    }
}

trait OrdinalType:
    'static
    + Pod
    + PrimInt
    + Display
    + Debug
    + AddAssign
    + SubAssign
    + Default
    + image::Primitive
    + Sync
    + Send
    + RadixKey
    + voracious_radix_sort::Dispatcher<OmnigramItem<Self>, Self>
{
    const BLOCK_SIZE: usize;

    fn cast_from_u16(value: u16) -> Self;

    fn cast_to_u16(self) -> u16;

    fn cast_to_usize(self) -> usize {
        usize::from(self.cast_to_u16())
    }

    // Solves for the top left pixel in the ordinal image, placing the exact
    // cardinal solution in cardinal_output(0, 0), and the quantized pivot and count
    // values in *pivot and *count, respectively.
    fn solve_first_pixel<C: OrdinalType>(
        ordinal_input: ReadViewGray<Self>,
        rank: u16,
        omnigram: &Omnigram<C>,
        inset: &[u8],
        radius: usize,
    ) -> (u16, Pivot<Self>);

    // If solutions have been forwarded from previous tile, incorporates them per column.
    fn incorporate_forwarded_solutions<C: OrdinalType>(
        omnigram: &Omnigram<C>,
        radius: usize,
        threshold: usize,
        col: usize,
        offset_x: isize,
        offset_y: isize,
        piv: Self,
        ct: &mut u16,
    ) -> (/* solution */ u16, /* pivot */ Self);

    fn out_tile_size_y(x: usize, _radius: usize) -> usize {
        x
    }
}

const U8_ORDINAL_SHIFT: usize = 6;

impl OrdinalType for u8 {
    const BLOCK_SIZE: usize = 16;

    #[expect(clippy::cast_possible_truncation)]
    fn cast_from_u16(mut value: u16) -> Self {
        value >>= U8_ORDINAL_SHIFT;
        if cfg!(debug_assertions) {
            value
                .try_into()
                .map_err(|_| value)
                .expect("value out of range")
        } else {
            value as Self
        }
    }

    fn cast_to_u16(self) -> u16 {
        u16::from(self) << U8_ORDINAL_SHIFT
    }

    #[tracing::instrument(level = "debug", skip_all, fields(Self = type_name::<Self>()))]
    fn solve_first_pixel<C: OrdinalType>(
        ordinal_input: ReadViewGray<Self>,
        rank: u16,
        omnigram: &Omnigram<C>,
        inset: &[u8],
        radius: usize,
    ) -> (u16, Pivot<Self>) {
        // Makes a histogram of the top left circular ROI.
        let mut hist = [0u16; 256];
        for y in 0..=2 * radius {
            let inset_v = usize::from(inset[radius.abs_diff(y)]);
            for x in inset_v..=2 * radius - inset_v {
                hist[usize::from(ordinal_input[[y, x]])] += 1;
            }
        }

        // Scans the histogram to find the index of the 'rank'th value.
        let mut ct = 0;
        let mut pivot = Pivot::default();
        for (h, i) in hist.iter().zip(0..) {
            ct += h;
            if ct >= rank {
                pivot = Pivot {
                    value: i,
                    count: ct - h, // Count of values below 'i'.
                };
                break;
            }
        }

        // Finds the exact solution in the omnigram and writes to output.
        // TODO: This is slight overkill. We know the solution is in the
        // next 64 values of the omnigram, so we could find it without the full
        // SearchUpDown logic. Also, we don't need to write the cardinal value to the
        // output, since it was already written by the previous tile.
        let threshold = threshold_for_radius(radius);

        // debug_assert_eq!(threshold, unsafe {
        //     ffi::threshold_for_radius(radius.to_i32().unwrap())
        //         .to_usize()
        //         .unwrap()
        // });

        let ordinal_output = PivotRefMut {
            value: &mut pivot.value,
            count: &mut pivot.count,
        }
        .search_up_down(radius, radius, threshold, rank, omnigram);

        (ordinal_output, pivot)
    }

    #[tracing::instrument(level = "debug", skip_all, fields(Self = type_name::<Self>()))]
    fn incorporate_forwarded_solutions<C: OrdinalType>(
        omnigram: &Omnigram<C>,
        radius: usize,
        threshold: usize,
        col: usize,
        offset_x: isize,
        offset_y: isize,
        piv: Self,
        ct: &mut u16,
    ) -> (/* solution */ u16, /* pivot */ Self) {
        let solution = piv;
        let piv = piv.cast_to_u16();

        // The pivot is approximate. We need to search the omnigram
        // to find a match for the exact offset, which will tell us the exact
        // pivot value. The exact value is somewhere in [piv .. piv + 63]. As
        // we search, we keep track of the number of non-solution pixels that
        // are within the circular window, and decrement the count for the
        // original quantized pivot to match.
        let target_x = (col + radius).wrapping_add_signed(offset_x);
        let target_y = radius.wrapping_add_signed(offset_y);
        let target_xy = PackedCoord::new(target_x, target_y);

        debug_assert!(piv.is_multiple_of(PIVOT_STEP));

        for block in &omnigram.0[usize::from(piv / PIVOT_STEP)..] {
            if let Some(i) = block.0.iter().position(|item| item.coord == target_xy) {
                let cmp = block.cmp(col + radius, radius, threshold);
                *ct -= (cmp & !(u64::MAX << i)).count_ones() as u16;
                return (piv + i as u16, solution);
            }
        }

        unreachable!()
    }

    // If the ordinal image is quantized to 8-bit, we can have a maximum of 16384
    // pixels in each input tile.
    fn out_tile_size_y(x: usize, radius: usize) -> usize {
        // Empirical restriction to near-square.
        min(16384 / (x + 2 * radius) - 2 * radius, x + 16)
    }
}

impl OrdinalType for u16 {
    const BLOCK_SIZE: usize = 8;

    fn cast_from_u16(value: u16) -> Self {
        value
    }

    fn cast_to_u16(self) -> u16 {
        self
    }

    #[tracing::instrument(level = "debug", skip_all, fields(Self = type_name::<Self>()))]
    fn solve_first_pixel<C: OrdinalType>(
        ordinal_input: ReadViewGray<Self>,
        rank: u16,
        _omnigram: &Omnigram<C>,
        inset: &[u8],
        radius: usize,
    ) -> (u16, Pivot<Self>) {
        // Gathers pixels from the top left circular ROI.
        let mut top_left_pixels = (0..=2 * radius)
            .flat_map(|y| {
                let inset_v = usize::from(inset[y.abs_diff(radius)]);
                (inset_v..=(2 * radius - inset_v)).map(move |x| ordinal_input[[y, x]])
            })
            .collect::<Vec<_>>();

        // Finds the 'rank'th value in the top left circular ROI, which is the
        // result for this output pixel.
        let rank_idx = usize::from(rank) - 1;
        let (smaller, &mut pivot, _) = top_left_pixels.select_nth_unstable(rank_idx);

        let ordinal_output = pivot;

        // Rounds down to multiple of 64 for SIMD-friendliness.
        let pivot_val = pivot & 0xFFC0;

        (
            ordinal_output,
            Pivot {
                value: pivot_val,
                // Counts the number of pixels in the top left circular ROI that are below
                // the 'rank'th value.
                count: smaller.iter().filter(move |&&p| p < pivot_val).count() as u16,
            },
        )
    }

    #[tracing::instrument(level = "debug", skip_all, fields(Self = type_name::<Self>()))]
    fn incorporate_forwarded_solutions<C: OrdinalType>(
        omnigram: &Omnigram<C>,
        radius: usize,
        threshold: usize,
        col: usize,
        _offset_x: isize,
        _offset_y: isize,
        piv: Self,
        ct: &mut u16,
    ) -> (/* solution */ Self, /* pivot */ Self) {
        // 16-bit ordinal image.
        // We've found the solution for this pixel, so we can write it to the
        // output immediately.
        let solution = piv;

        // Sets the pivot to an 64-element-aligned value.
        let in_range =
            omnigram.0[usize::from(piv / PIVOT_STEP)].cmp(col + radius, radius, threshold);
        let hi_mask = u64::MAX << piv % PIVOT_STEP;

        let end_piv = if piv < 0x8000 {
            // Upward: align piv to next multiple of 64
            // Note: `in_range` is `-1` when in range, so we need to subtract the sum for SIMD-efficient counting.
            // Already aligned: nothing to scan (the mask would otherwise cover the whole block).
            if piv % PIVOT_STEP != 0 {
                let hi = in_range & hi_mask;
                *ct += hi.count_ones() as u16;
            }
            piv.next_multiple_of(64)
        } else {
            // Downward: align piv to previous multiple of 64
            // Note: `in_range` is `-1` when in range, so we need to add the sum for SIMD-efficient counting.
            let lo = in_range & !hi_mask;
            *ct -= lo.count_ones() as u16;
            piv & !63
        };

        (solution, end_piv)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Zeroable)]
#[repr(transparent)]
struct PackedCoord(u16);

impl PackedCoord {
    #[inline(always)]
    fn new(x: usize, y: usize) -> Self {
        Self(u16::from_ne_bytes([x, y].map(|v| {
            debug_assert!(u8::try_from(v).is_ok(), "coordinate out of range");
            v as u8
        })))
    }

    fn xy(self) -> [u8; 2] {
        self.0.to_ne_bytes()
    }
}

#[derive(Debug, Clone, Copy, Zeroable, PartialEq, Eq, PartialOrd, Ord)]
#[repr(C, align(4))]
struct OmnigramItem<C> {
    pixel: C,
    coord: PackedCoord,
}

impl<C: OrdinalType> Radixable<C> for OmnigramItem<C> {
    type Key = C;

    fn key(&self) -> Self::Key {
        self.pixel
    }
}

unsafe impl<C: OrdinalType> Pod for OmnigramItem<C> {}

#[derive(Clone, Copy, Zeroable)]
#[repr(C, align(256))]
struct OmnigramItemBlock<C>([OmnigramItem<C>; PIVOT_STEP as usize]);

unsafe impl<C: OrdinalType> Pod for OmnigramItemBlock<C> {}

impl<C: OrdinalType> OmnigramItemBlock<C> {
    #[inline(always)]
    fn cmp(self, col: usize, row: usize, threshold: usize) -> u64 {
        let arr = self.0.map(|item| item.coord.xy().map(i16::from));
        let arr: [i16x16; (PIVOT_STEP as usize * 2) / 16] = bytemuck::must_cast(arr);

        let center = u32x8::splat((row as u32) << 16 | (col as u32));
        let center: i16x16 = bytemuck::must_cast(center);

        let diffs = arr.map(|vec| vec - center);
        let dist_sqs = diffs.map(|vec| vec.dot(vec));
        let dist_sqs: [i32; PIVOT_STEP as usize] = bytemuck::must_cast(dist_sqs);

        let cmp = dist_sqs.map(|dist_sq| {
            // This weird-looking pattern is to trigger autovectorized simd
            // comparison which produces -1 for true and 0 for false.
            // If we just did i16::from(bool), then extra instruction would
            // be generated to convert -1 / 0xFFFF to 1.
            -i8::from(dist_sq > threshold as i32)
        });

        // As far as I can tell, there's no autovectorization support for
        // movemasks, so we'll have to do some manual SIMD here.

        let cmp: [u8x32; PIVOT_STEP as usize / 32] = bytemuck::must_cast(cmp);
        let bitmask = cmp.map(|cmp| cmp.to_bitmask());
        let bitmask: u64 = bytemuck::must_cast(bitmask);

        // SIMD has greater-than but not less-than, so we do greater-then in
        // the vector above and bulk-invert all bits here.
        !bitmask
    }
}

#[derive(TransparentWrapper)]
#[repr(transparent)]
struct Omnigram<C>([OmnigramItemBlock<C>]);

impl<C: OrdinalType> Omnigram<C> {
    fn flat(&self) -> &[OmnigramItem<C>] {
        bytemuck::must_cast_slice(&self.0)
    }
}

#[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
fn ordinal_transform_simple<C: OrdinalType, O: OrdinalType>(
    cardinal_input: ReadViewGray<C>,
    mut ordinal_output: WriteViewGray<O>,
) -> Box<Omnigram<C>> {
    debug_assert_eq!(cardinal_input.dim(), ordinal_output.dim());

    let mut output =
        bytemuck::allocation::zeroed_slice_box(cardinal_input.len().div_ceil(PIVOT_STEP.into()));

    let tuples: &mut [OmnigramItem<C>] =
        &mut bytemuck::must_cast_slice_mut(&mut output)[..cardinal_input.len()];

    cardinal_input
        .indexed_iter()
        .map(|((row, col), &pixel)| OmnigramItem {
            pixel,
            coord: PackedCoord::new(col, row),
        })
        .zip(&mut *tuples)
        .for_each(|(src, dst)| *dst = src);

    // Note: stable sort here is important. Alternatively, we could use unstable
    // sort while comparing the whole OmnigramItem, so that the coord is the
    // tiebreaker, but that's actually significantly (~20%) slower.
    voracious_radix_sort::voracious_sort(tuples, 8);

    debug_assert!(tuples.len() <= usize::from(u16::MAX) + 1);

    for (item, i) in tuples.iter().zip(0..=u16::MAX) {
        let [col, row] = item.coord.xy().map(usize::from);
        ordinal_output[[row, col]] = O::cast_from_u16(i);
    }

    Omnigram::wrap_box(output)
}

// The threshold is used to determine inclusion in the circular window.
// For a pixel at offset (dx, dy) from the center, it is included iff:
//   (dx * dx + dy * dy) <= threshold.
// Radius = 1 is special-cased to avoid a square window shape.
#[expect(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]
fn threshold_for_radius(radius: usize) -> usize {
    if radius == 1 {
        1
    } else {
        (radius as f32 + 0.5).powi(2) as usize
    }
}

#[tracing::instrument(level = "debug", skip_all, fields(O = type_name::<O>()))]
fn update_counts<O: OrdinalType>(
    ordinal_input: ReadViewGray<O>,
    radius: usize,
    inset: &[u8],
    pivot: &mut Soa<Pivot<O>>,
) {
    let pivot_len = pivot.len();
    let pivot = pivot.slices_mut();

    for (ordinal_input_window, col) in ordinal_input
        .axis_windows(Axis(1), pivot_len)
        .into_iter()
        .zip(0..=(2 * radius))
    {
        let inset_val = usize::from(inset[col.abs_diff(radius)]);

        let start = ordinal_input_window.row(inset_val);
        let end = ordinal_input_window.row(2 * radius + 1 - inset_val);

        let [start, end] = [&start, &end].map(|row| row.as_slice().unwrap());

        // Note: avoiding Soa's iter_mut because it doesn't get optimised well by LLVM.
        // Iterating over native slices works 15-18% better.
        for (count, value, start, end) in izip!(&mut *pivot.count, &mut *pivot.value, start, end) {
            *count = count.wrapping_add_signed(i16::from(end < value) - i16::from(start < value));
        }
    }
}

// The first output row is processed by stepping the circular kernel window
// horizontally, adding new pixels on the right and removing them on the left.
// By rearranging/"transposing" these pixels such that the added/subtracted
// pixels are contiguous, the stepping can subsequently be more efficiently
// processed using SIMD vectorization. Visualized below, where '*' illustrates
// the first few rows of the circular kernel shape, and [A .. H] shows pixels
// that will be added as the window is stepped to the right:
//
//           * * * * * A B C D E F G H                     A A A A A A A A
//       * * * * * * * * * A B C D E F G H                 B B B B B B B B
//     * * * * * * * * * * * A B C D E F G H               C C C C C C C C
//     * * * * * * * * * * * A B C D E F G H     ------>   D D D D D D D D
//   * * * * * * * * * * * * * A B C D E F G H   ------>   E E E E E E E E
//   * * * * * * * * * * * * * A B C D E F G H             F F F F F F F F
//   * * * * * * * * * * * * * A B C D E F G H             G G G G G G G G
//   * * * * * * * * * * * * * A B C D E F G H             H H H H H H H H
//
#[tracing::instrument(level = "debug", skip_all, fields(O = type_name::<O>()))]
fn transpose_first_rows<O: OrdinalType>(
    ordinal_input: ReadViewGray<O>,
    radius: usize,
    inset: &[u8],
) -> (Gray<O>, Gray<O>) {
    let kernel_width_ceil = (2 * radius + 16) & !15;

    let output_width = ordinal_input.ncols() - 2 * radius;

    let mut pixels_left = Gray::<O>::zeros((output_width, kernel_width_ceil));
    let mut pixels_right = Gray::<O>::zeros((output_width, kernel_width_ceil));

    for (y, mut pixels_left, mut pixels_right) in izip!(
        0..=2 * radius,
        pixels_left.columns_mut(),
        pixels_right.columns_mut(),
    ) {
        let dr = y.abs_diff(radius);
        let inset_v = usize::from(inset[dr]);
        let row_view = ordinal_input.row(y);
        let pl = row_view.slice_move(s![inset_v..inset_v + output_width]);
        let pr = row_view.slice_move(s![2 * radius - inset_v..2 * radius - inset_v + output_width]);

        // Steps through blocks and shears/transposes into buffers.
        pixels_left.assign(&pl);
        pixels_right.assign(&pr);
    }

    (pixels_left, pixels_right)
}

#[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
fn solve_first_row<O: OrdinalType, C: OrdinalType>(
    ordinal_input: ReadViewGray<O>,
    rank: u16,
    omnigram: &Omnigram<C>,
    inset: &[u8],
    cardinal_output: &mut [C],
) -> Soa<Pivot<O>> {
    let output_width = cardinal_output.len();
    debug_assert!(output_width.is_multiple_of(O::BLOCK_SIZE));

    let radius = (ordinal_input.ncols() - output_width) / 2;

    let (ordinal_output, mut cur_pivot) =
        O::solve_first_pixel(ordinal_input, rank, omnigram, inset, radius);

    let omnigram_flat = omnigram.flat();

    cardinal_output[0] = omnigram_flat[usize::from(ordinal_output)].pixel;

    let threshold = threshold_for_radius(radius);

    // Rearranges the pixels in the top 'kernel_width' rows.
    let (pixels_left, pixels_right) = transpose_first_rows(ordinal_input, radius, inset);

    // Walks across the row, updating pivot and count for each output pixel.
    std::iter::once(cur_pivot)
        .chain((1..output_width).map(|col| {
            let pixels_left = pixels_left.row(col - 1);
            let pixels_right = pixels_right.row(col);

            let [pixels_left, pixels_right] =
                [&pixels_left, &pixels_right].map(|row| row.as_slice().unwrap());

            let count_diff =
                std::iter::zip(pixels_left.iter().copied(), pixels_right.iter().copied())
                    .map(|(left, right)| {
                        i16::from(right < cur_pivot.value) - i16::from(left < cur_pivot.value)
                    })
                    .sum::<i16>();

            cur_pivot.count = cur_pivot.count.wrapping_add_signed(count_diff);

            let ordinal_output = PivotRefMut {
                value: &mut cur_pivot.value,
                count: &mut cur_pivot.count,
            }
            .search_up_down(col + radius, radius, threshold, rank, omnigram);

            cardinal_output[col] = omnigram_flat[ordinal_output.cast_to_usize()].pixel;

            cur_pivot
        }))
        .collect()
}

#[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
fn fast_isotropic_median_filter_ordinal<O: OrdinalType, C: OrdinalType>(
    ordinal_input: ReadViewGray<O>,
    percentile: f32,
    support: usize,
    inset: &[u8],
    omnigram: &Omnigram<C>,
    first_row_offsets: bool,
    last_row_offsets: bool,
    offsets: &mut [PixelOffset],
    mut cardinal_output: WriteViewGray<C>,
) {
    let (input_height, input_width) = ordinal_input.dim();
    let (output_height, output_width) = cardinal_output.dim();
    let radius = (input_width - output_width) / 2;

    // Consistency checks.
    debug_assert_eq!(input_width - output_width, input_height - output_height);
    debug_assert!((input_width - output_width).is_multiple_of(2));
    debug_assert!((input_height - output_height).is_multiple_of(2));
    debug_assert!((0.0..=1.0).contains(&percentile));
    debug_assert!(output_width <= MAX_OUTPUT_TILE_COLS);

    // Note: `rank` is 1-based. E.g. for a 3x3 kernel it will be in [1 .. 9].
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    let rank = percentile.mul_add((support - 1) as f32, 1.5) as u16;

    // Pivots and Counts. The "pivot" for each output column is a brightness
    // threshold close to the previous scanline's output for that column, and
    // the "count" is the number of input pixels within that output pixel's ROI
    // that are strictly below the corresponding 'pivot' value. These arrays are
    // updated as the ROI's sweep from top to bottom of the tile.
    // Note: the arrays are allocated with `alignas` to ensure 32-byte vector
    // alignment, required for certain AVX load and store instructions.

    let threshold = threshold_for_radius(radius);

    let omnigram_flat = omnigram.flat();

    // If solutions have been forwarded from previous tile, incorporates them.
    let mut pivot = if first_row_offsets {
        let _span = tracing::debug_span!("incorporate_all_forwarded_solutions").entered();

        // Use forwarded solutions from previous tile
        cardinal_output
            .row_mut(0)
            .indexed_iter_mut()
            .zip(&*offsets)
            .map(|((col, cardinal_dst), offset)| {
                let offset_x = isize::from(offset.dx);
                let offset_y = isize::from(offset.dy);

                let piv = ordinal_input[[
                    radius.wrapping_add_signed(offset_y),
                    col + radius.wrapping_add_signed(offset_x),
                ]];

                let mut ct = rank - 1;

                let (ordinal_solution, pivot_value) = O::incorporate_forwarded_solutions(
                    omnigram, radius, threshold, col, offset_x, offset_y, piv, &mut ct,
                );
                *cardinal_dst = omnigram_flat[ordinal_solution.cast_to_usize()].pixel;
                Pivot {
                    value: pivot_value,
                    count: ct,
                }
            })
            .collect::<Soa<_>>()
    } else {
        solve_first_row(
            ordinal_input,
            rank,
            omnigram,
            inset,
            cardinal_output.row_mut(0).into_slice().unwrap(),
        )
    };

    debug_assert_eq!(pivot.len(), output_width);
    debug_assert!(pivot.len().is_multiple_of(O::BLOCK_SIZE));

    {
        let _span = tracing::debug_span!("process_main_rows").entered();
        for row in 1..output_height - usize::from(last_row_offsets) {
            // Updates 'counts' array from previous row.
            update_counts(
                ordinal_input.slice(s![row - 1.., ..]),
                radius,
                inset,
                &mut pivot,
            );

            // Using pivots and counts as a starting point, searches the compound
            // histogram for solutions for this output column.
            {
                let mut cardinal_output = cardinal_output.row_mut(row);
                for (col, pivot) in pivot.iter_mut().enumerate() {
                    let ordinal_output =
                        pivot.search_up_down(col + radius, row + radius, threshold, rank, omnigram);
                    // Inverts the ordinal transform for this pixel and writes to output.
                    cardinal_output[col] = omnigram_flat[usize::from(ordinal_output)].pixel;
                }
            };
        }
    }

    // If this is not the last tile in the column, finds the offset of the
    // solution for each output pixel in the last row.
    if last_row_offsets {
        let _span = tracing::debug_span!("process_last_row_offsets").entered();
        let row = output_height - 1;
        // Updates 'counts' array from previous row.
        update_counts(
            ordinal_input.slice(s![row - 1.., ..]),
            radius,
            inset,
            &mut pivot,
        );
        for ((col, offset), pivot) in offsets
            .iter_mut()
            .enumerate()
            .take(output_width)
            .zip(&mut pivot)
        {
            let ordv = pivot.search_up_down(col + radius, row + radius, threshold, rank, omnigram);
            // Inverts the ordinal transform for this pixel and writes to output.
            let [x, y] = omnigram_flat[usize::from(ordv)].coord.xy();

            let offset_x = x.cast_signed().wrapping_sub_unsigned((col + radius) as u8);
            let offset_y = y
                .cast_signed()
                .wrapping_sub_unsigned((output_height - 1 + radius) as u8);

            #[expect(clippy::cast_possible_truncation)]
            {
                *offset = PixelOffset {
                    dx: offset_x,
                    dy: offset_y,
                };
            }
        }
    }
}

#[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
fn process_block<O: OrdinalType, C: OrdinalType>(
    input_block: &ArrayRef2<C>,
    radius: usize,
    percentile: f32,
    support: usize,
    inset: &[u8],
    out_tile_size_y: usize,
    output_block: &mut ArrayRef2<C>,
) {
    // Multiple of 32 bytes for SIMD friendliness.
    let tile_width_alignment = 32 / size_of::<O>();
    let output_block_height = output_block.nrows();
    let in_tile_size_y = out_tile_size_y + 2 * radius;

    // If the blocks are not aligned, we need to operate on padded copies.
    let mut input_block_padded;
    let mut output_block_padded;
    let (input_block, output_block, output_block_orig) =
        if output_block.ncols().is_multiple_of(tile_width_alignment) {
            (input_block, output_block, None)
        } else {
            let _span = tracing::debug_span!("pad_inputs_outputs").entered();
            let pad = tile_width_alignment - (output_block.ncols() % tile_width_alignment);
            input_block_padded = Gray::zeros((input_block.nrows(), input_block.ncols() + pad));
            input_block_padded
                .slice_mut(s![.., ..input_block.ncols()])
                .assign(&input_block);
            output_block_padded = Gray::zeros((output_block.nrows(), output_block.ncols() + pad));
            (
                &*input_block_padded,
                &mut *output_block_padded,
                Some(output_block),
            )
        };
    let in_tile_size_x = input_block.ncols();

    // Allocates buffers for this thread.
    let mut input_ordinal = Gray::<O>::zeros((in_tile_size_y, in_tile_size_x));

    // Lookup table for inverse ordinal transform.
    let mut pixel_offsets = vec![PixelOffset { dx: 0, dy: 0 }; input_block.ncols()];

    // Steps down the column of tiles, processing them sequentially.
    // println!("Rust input block = {:?}", input_block.dim());
    {
        let _span = tracing::debug_span!("process_tiles").entered();
        let mut row: isize = 0;
        while row < output_block_height as isize {
            let out_tile_height = min(
                out_tile_size_y,
                output_block_height.wrapping_add_signed(row),
            );
            let in_tile_height = out_tile_height + 2 * radius;
            let input_tile = input_block.slice(s![
                row.max(0) as usize
                    ..in_tile_height
                        .wrapping_add_signed(row)
                        .min(input_block.nrows()),
                ..
            ]);
            // println!("Rust input_tile = {:?}", input_tile.dim());
            let output_block_height = output_block.nrows();
            let output_tile = output_block.slice_mut(s![
                row.max(0) as usize
                    ..out_tile_height
                        .wrapping_add_signed(row)
                        .min(output_block_height),
                ..
            ]);
            debug_assert_eq!(input_tile.ncols(), output_tile.ncols() + 2 * radius);
            debug_assert_eq!(input_tile.nrows(), output_tile.nrows() + 2 * radius);
            let mut input_ordinal_cropped =
                input_ordinal.slice_mut(s![0..input_tile.nrows(), 0..input_tile.ncols()]);

            let omnigram = ordinal_transform_simple(input_tile, input_ordinal_cropped.view_mut());

            fast_isotropic_median_filter_ordinal::<O, C>(
                input_ordinal_cropped.view(),
                percentile,
                support,
                inset,
                &omnigram,
                FEED_FORWARD && row > 0,
                FEED_FORWARD && out_tile_size_y.wrapping_add_signed(row) < output_block_height,
                &mut pixel_offsets,
                output_tile,
            );
            // If not last tile in row, sets up next tile to overlap one row to
            // process encoded solutions.
            if FEED_FORWARD && out_tile_size_y.wrapping_add_signed(row) < output_block_height {
                row -= 1;
            }

            row = row.wrapping_add_unsigned(out_tile_size_y);
        }
    }

    if let Some(output_block_orig) = output_block_orig {
        let _span = tracing::debug_span!("unpad_outputs").entered();
        let ncols = output_block_orig.ncols();
        output_block_orig.assign(&output_block.slice(s![.., ..ncols]));
    }
}

#[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
fn fast_isotropic_median_filter_simple_impl<O: OrdinalType, C: OrdinalType>(
    input: ReadViewGray<C>,
    percentile: f32,
    mut output: WriteViewGray<C>,
) {
    // Multiple of 32 bytes for SIMD friendliness.
    let tile_width_alignment = 32 / size_of::<O>();
    let (input_height, input_width) = input.dim();
    let (output_height, output_width) = output.dim();
    let radius = (input_width - output_width) / 2;
    let square_support = (2 * radius + 1).pow(2);

    // Consistency checks.
    debug_assert_eq!(input_width - output_width, input_height - output_height);
    debug_assert!((input_width - output_width).is_multiple_of(2));
    debug_assert!(radius <= MAXIMUM_FILTER_RADIUS);
    debug_assert!((0.0..=1.0).contains(&percentile));

    let mut inset_data = [0u8; MAXIMUM_FILTER_RADIUS + 1];
    let mut support = square_support;

    // Initializes the 'inset' array to a circular shape.
    {
        let _span = tracing::debug_span!("compute_inset_circle").entered();
        let threshold = threshold_for_radius(radius);
        for (rad, inset) in inset_data.iter_mut().enumerate().take(radius + 1) {
            let chord = (threshold - rad.pow(2)).isqrt();
            #[expect(clippy::cast_possible_truncation)]
            {
                *inset = (radius - chord) as u8;
            }
            support -= 4 * usize::from(*inset);
        }
        // The kernel shouldn't be a perfect square!
        debug_assert!(inset_data[radius] > 0);
    }
    // For threading, avoids copying array.
    let inset = &inset_data;

    // Determine optimal output tile size
    let target_output_tile_size = if radius <= 96 { 64 } else { 56 };
    let mut out_tile_size_x = target_output_tile_size.clamp(32, 256);
    let out_tile_size_y = O::out_tile_size_y(out_tile_size_x, radius);

    out_tile_size_x = min(out_tile_size_x, 256 - 2 * radius) & !(tile_width_alignment - 1);
    let in_tile_size_x = out_tile_size_x + 2 * radius;

    // Tile widths, padded to ensure alignment.
    let out_tile_width = out_tile_size_x.next_multiple_of(tile_width_alignment);
    let in_tile_width = out_tile_width + 2 * radius;

    // Loops through vertical blocks of tiles, rather than entire columns. (The
    // finer granularity helps load-balance the work across threads.)
    let tiles_per_block = max(
        1,
        TARGET_OUTPUT_PIXELS_PER_BLOCK / (out_tile_size_x * out_tile_size_y),
    );
    let rows_per_block =
        out_tile_size_y * tiles_per_block - if FEED_FORWARD { tiles_per_block - 1 } else { 0 };

    // Loops through columns of tiles.
    output
        .axis_chunks_iter_mut(Axis(1), out_tile_size_x)
        .into_par_iter()
        .enumerate()
        .for_each(move |(i, mut output_column)| {
            // let row_span = &tracing::debug_span!("process_output_column");
            // let _row_span_entered = row_span.enter();

            let col = i * out_tile_size_x;
            let input_column = input.slice(s![.., col..(col + in_tile_size_x).min(input_width)]);

            // println!(
            //     "Rust: col={}, input_column=({}, {}), output_column=({}, {}), out_tile_width={}, in_tile_width={}",
            //     col,
            //     input_column.nrows(),
            //     input_column.ncols(),
            //     output_column.nrows(),
            //     output_column.ncols(),
            //     out_tile_width,
            //     in_tile_width
            // );

            output_column
                .axis_chunks_iter_mut(Axis(0), rows_per_block)
                .into_par_iter()
                .enumerate()
                .for_each(move |(j, mut output_block)| {
                    let block_top = j * rows_per_block;
                    let input_block = input_column.slice_move(s![
                        block_top
                            ..(block_top + rows_per_block + 2 * radius).min(input_column.nrows()),
                        0..in_tile_width.min(input_column.ncols())
                    ]);

                    process_block::<O, C>(
                        &input_block,
                        radius,
                        percentile,
                        support,
                        inset,
                        out_tile_size_y,
                        &mut *output_block,
                    );
                });
        });
}

#[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>()))]
fn fast_isotropic_median_filter_simple<C: OrdinalType>(
    input: ReadViewGray<C>,
    percentile: f32,
    output: WriteViewGray<C>,
) {
    let radius = (input.ncols() - output.ncols()) / 2;

    if radius <= MAXIMUM_QUANTIZED_RADIUS {
        fast_isotropic_median_filter_simple_impl::<u8, _>(input, percentile, output);
    } else {
        fast_isotropic_median_filter_simple_impl::<u16, _>(input, percentile, output);
    }
}

#[must_use]
#[expect(clippy::missing_panics_doc, private_bounds)] // the panics here are unreachable
#[tracing::instrument(level = "debug", skip_all, fields(O = type_name::<O>()))]
pub fn median_filter<O: OrdinalType>(
    img: &ImageBuffer<Luma<O>, Vec<O>>,
    radius: u32,
) -> ImageBuffer<Luma<O>, Vec<O>> {
    let (w, h) = img.dimensions();
    let w = w as usize;
    let h = h as usize;
    let radius = radius as usize;

    // radius == 0 is a no-op; return a copy of the input.
    if radius == 0 {
        return img.clone();
    }

    // Create a padded input array with zeros.
    let in_w = w + 2 * radius;
    let in_h = h + 2 * radius;
    let mut input_padded = Gray::zeros((in_h, in_w));

    // Copy the image into the center of the padded array.
    let input_view = ReadViewGray::from_shape((h, w), img.as_raw()).unwrap();
    input_padded
        .slice_mut(s![radius..radius + h, radius..radius + w])
        .assign(&input_view);

    // Create the output GrayImage.
    let mut out = img.buffer_like();

    // Create a mutable view into the output GrayImage's buffer.
    let output_view = WriteViewGray::from_shape((h, w), out.as_mut()).unwrap();

    // Run the median filter. Use 0.5 percentile => median.
    fast_isotropic_median_filter_simple(input_padded.view(), 0.5, output_view);

    out
}
