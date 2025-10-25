// restored header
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
pub mod ffi;
pub use ffi::median_filter_cpp_rs;

use image::{GenericImageView, GrayImage, ImageBuffer};
use ndarray::parallel::prelude::*;
use ndarray::{
    Array2 as Gray, ArrayView1, ArrayView2 as ReadViewGray, ArrayViewMut2 as WriteViewGray, Axis, s,
};
use num_traits::PrimInt;
#[cfg(test)]
use pretty_assertions::assert_eq;
use std::cmp::{max, min};
use std::fmt::{Debug, Display};
use std::ops::{AddAssign, IndexMut, SubAssign};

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

const HIST_PAD: usize = 128;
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

impl PixelOffset {
    #[expect(clippy::cast_sign_loss)]
    const fn to_u16(self) -> u16 {
        u16::from_ne_bytes([self.dx as u8, self.dy as u8])
    }

    #[expect(clippy::cast_possible_wrap)]
    const fn from_u16(value: u16) -> Self {
        let [dx, dy] = value.to_ne_bytes();
        Self {
            dx: dx as i8,
            dy: dy as i8,
        }
    }
}

trait OrdinalType:
    'static + PrimInt + Into<u16> + Into<usize> + Display + Debug + AddAssign + SubAssign + Default
{
    const ZERO: Self;
    const ORDINAL_SHIFT: usize;

    const BLOCK_SIZE: usize;
    type BlockSized<T: Copy + Default>: IndexMut<usize, Output = T> + Copy + Default;

    fn cast_from_usize(value: usize) -> Self;

    fn cast_to_u16(self) -> u16 {
        self.into()
    }

    fn cast_to_usize(self) -> usize {
        self.into()
    }

    // Solves for the top left pixel in the ordinal image, placing the exact
    // cardinal solution in cardinal_output(0, 0), and the quantized pivot and count
    // values in *pivot and *count, respectively.
    fn solve_first_pixel<C: PrimInt>(
        ordinal_input: ReadViewGray<Self>,
        rank: u16,
        support: usize,
        omnigram: &[PackedCoord],
        inset: &[u8],
        ordinal_to_cardinal_lut: &[C],
        pivot: &mut Self,
        count: &mut u16,
        cardinal_output: WriteViewGray<C>,
        col: usize,
    );

    // If solutions have been forwarded from previous tile, incorporates them per column.
    fn incorporate_forwarded_solutions(
        omnigram: &[PackedCoord],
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

impl OrdinalType for u8 {
    const ZERO: Self = 0;
    const ORDINAL_SHIFT: usize = 6;

    const BLOCK_SIZE: usize = 16;
    type BlockSized<T: Copy + Default> = [T; Self::BLOCK_SIZE];

    #[expect(clippy::cast_possible_truncation)]
    fn cast_from_usize(value: usize) -> Self {
        if cfg!(debug_assertions) {
            value
                .try_into()
                .map_err(|_| value)
                .expect("value out of range")
        } else {
            value as Self
        }
    }

    fn solve_first_pixel<C: PrimInt>(
        ordinal_input: ReadViewGray<Self>,
        rank: u16,
        support: usize,
        omnigram: &[PackedCoord],
        inset: &[u8],
        ordinal_to_cardinal_lut: &[C],
        pivot: &mut Self,
        count: &mut u16,
        mut cardinal_output: WriteViewGray<C>,
        col: usize,
    ) {
        // println!(
        //     "solve_first_pixel<u8>: rank={}, support={}, col={}, ordinal_input dim={:?}, cardinal_output dim={:?}, omnigram size={}, inset size={}, ordinal_to_cardinal_lut size={}",
        //     rank,
        //     support,
        //     col,
        //     ordinal_input.dim(),
        //     cardinal_output.dim(),
        //     omnigram.len(),
        //     inset.len(),
        //     ordinal_to_cardinal_lut.len()
        // );
        let radius = (ordinal_input.ncols() - cardinal_output.ncols()) / 2;

        // Makes a histogram of the top left circular ROI.
        let mut hist = [0u16; 256];
        for y in 0..=2 * radius {
            let inset_v = usize::from(inset[radius.abs_diff(y)]);
            for x in col + inset_v..=(col + 2 * radius - inset_v) {
                hist[usize::from(ordinal_input[[y, x]])] += 1;
            }
        }

        // Scans the histogram to find the index of the 'rank'th value.
        let mut ct = 0;
        for (h, i) in hist.iter().zip(0..) {
            ct += h;
            if ct >= rank {
                *pivot = i;
                *count = ct - h; // Count of values below 'i'.
                break;
            }
        }

        // println!(
        //     "DEBUG solve_first_pixel_u8: col={}, radius={}, threshold={}, rank={}, pivot={}, count={}",
        //     col,
        //     radius,
        //     threshold_for_radius(radius),
        //     rank,
        //     pivot[col],
        //     count[col]
        // );
        // print!("DEBUG omnigram first 10 values: ");
        // for value in omnigram.iter().take(10) {
        //     print!("{} ", value.0);
        // }
        // println!();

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

        // let mut ffi_pivot_col = *pivot;
        // let mut ffi_count_col = *count;
        // let ffi_res = unsafe {
        //     ffi::search_up_down(
        //         radius + col,
        //         radius,
        //         threshold,
        //         rank,
        //         omnigram.as_ptr().cast(),
        //         &raw mut ffi_pivot_col,
        //         &raw mut ffi_count_col,
        //     )
        // };

        let ordinal_output = search_up_down(
            radius + col,
            radius,
            threshold,
            rank,
            omnigram,
            pivot,
            count,
        );
        // debug_assert_eq!(ffi_pivot_col, *pivot);
        // debug_assert_eq!(ffi_count_col, *count);
        // debug_assert_eq!(ffi_res, ordinal_output);
        cardinal_output[[0, col]] = ordinal_to_cardinal_lut[usize::from(ordinal_output)];
    }

    fn incorporate_forwarded_solutions(
        omnigram: &[PackedCoord],
        radius: usize,
        threshold: usize,
        col: usize,
        offset_x: isize,
        offset_y: isize,
        piv: Self,
        ct: &mut u16,
    ) -> (/* solution */ u16, /* pivot */ Self) {
        let solution = piv;
        let piv = u16::from(piv) << Self::ORDINAL_SHIFT;

        // The pivot is approximate. We need to search the omnigram
        // to find a match for the exact offset, which will tell us the exact
        // pivot value. The exact value is somewhere in [piv .. piv + 63]. As
        // we search, we keep track of the number of non-solution pixels that
        // are within the circular window, and decrement the count for the
        // original quantized pivot to match.
        let target_x = (col + radius).wrapping_add_signed(offset_x);
        let target_y = radius.wrapping_add_signed(offset_y);
        let target_xy = PackedCoord::new(target_x, target_y);

        let mut found = false;
        let mut ind = 0;
        while ind < (1 << Self::ORDINAL_SHIFT) {
            let coords_xy = omnigram[(piv + ind) as usize];
            if coords_xy == target_xy {
                found = true;
                break;
            }
            let [coords_x, coords_y] = coords_xy.xy();
            let dx = coords_x.abs_diff(col + radius);
            let dy = coords_y.abs_diff(radius);
            if dx.pow(2) + dy.pow(2) <= threshold {
                *ct -= 1;
            }
            ind += 1;
        }
        debug_assert!(found);

        (piv + ind, solution)
    }

    // If the ordinal image is quantized to 8-bit, we can have a maximum of 16384
    // pixels in each input tile.
    fn out_tile_size_y(x: usize, radius: usize) -> usize {
        // Empirical restriction to near-square.
        min(16384 / (x + 2 * radius) - 2 * radius, x + 16)
    }
}

impl OrdinalType for u16 {
    const ZERO: Self = 0;
    const ORDINAL_SHIFT: usize = 0;

    const BLOCK_SIZE: usize = 8;
    type BlockSized<T: Copy + Default> = [T; Self::BLOCK_SIZE];

    #[expect(clippy::cast_possible_truncation)]
    fn cast_from_usize(value: usize) -> Self {
        if cfg!(debug_assertions) {
            value.try_into().expect("value out of range")
        } else {
            value as Self
        }
    }

    fn solve_first_pixel<C: PrimInt>(
        ordinal_input: ReadViewGray<Self>,
        rank: u16,
        support: usize,
        omnigram: &[PackedCoord],
        inset: &[u8],
        ordinal_to_cardinal_lut: &[C],
        pivot: &mut Self,
        count: &mut u16,
        mut cardinal_output: WriteViewGray<C>,
        col: usize,
    ) {
        // println!(
        //     "solve_first_pixel<u16>: rank={}, support={}, col={}, ordinal_input dim={:?}, cardinal_output dim={:?}, omnigram size={}, inset size={}, ordinal_to_cardinal_lut size={}",
        //     rank,
        //     support,
        //     col,
        //     ordinal_input.dim(),
        //     cardinal_output.dim(),
        //     omnigram.len(),
        //     inset.len(),
        //     ordinal_to_cardinal_lut.len()
        // );
        let radius = (ordinal_input.ncols() - cardinal_output.ncols()) / 2;

        // Gathers pixels from the top left circular ROI.
        let mut top_left_pixels = Vec::with_capacity(support);
        for y in 0..=2 * radius {
            let inset_v = usize::from(inset[y.abs_diff(radius)]);
            for x in inset_v..=(2 * radius - inset_v) {
                top_left_pixels.push(ordinal_input[[y, x + col]]);
            }
        }
        debug_assert_eq!(top_left_pixels.len(), support);

        // Finds the 'rank'th value in the top left circular ROI, which is the
        // result for this output pixel.
        let rank_idx = usize::from(rank) - 1;
        top_left_pixels.select_nth_unstable(rank_idx);

        cardinal_output[[0, col]] = ordinal_to_cardinal_lut[usize::from(top_left_pixels[rank_idx])];

        // Rounds down to multiple of 64 for SIMD-friendliness.
        let pivot_val = top_left_pixels[rank_idx] & 0xFFC0;

        // Counts the number of pixels in the top left circular ROI that are below
        // the 'rank'th value.
        let mut count_val = 0;
        for &pixel in &top_left_pixels[..rank_idx] {
            if pixel < pivot_val {
                count_val += 1;
            }
        }

        *pivot = pivot_val;
        *count = count_val;
    }

    fn incorporate_forwarded_solutions(
        omnigram: &[PackedCoord],
        radius: usize,
        threshold: usize,
        col: usize,
        _offset_x: isize,
        _offset_y: isize,
        mut piv: Self,
        ct: &mut u16,
    ) -> (/* solution */ Self, /* pivot */ Self) {
        // 16-bit ordinal image.
        // We've found the solution for this pixel, so we can write it to the
        // output immediately.
        let solution = piv;

        // Sets the pivot to an 64-element-aligned value.
        if piv < 0x8000 {
            while (piv & 63) != 0 {
                let [x, y] = omnigram[usize::from(piv)].xy();
                piv += 1;
                let dx = x - col - radius;
                let dy = y - radius;
                if dx.pow(2) + dy.pow(2) <= threshold {
                    *ct += 1;
                }
            }
        } else {
            while (piv & 63) != 0 {
                piv -= 1;
                let [x, y] = omnigram[usize::from(piv)].xy();
                let dx = x - col - radius;
                let dy = y - radius;
                if dx.pow(2) + dy.pow(2) <= threshold {
                    *ct -= 1;
                }
            }
        }

        (solution, piv)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(transparent)]
struct PackedCoord(u16);

impl PackedCoord {
    fn new(x: usize, y: usize) -> Self {
        let x = u8::try_from(x).expect("x out of range");
        let y = u8::try_from(y).expect("y out of range");
        Self(u16::from_ne_bytes([x, y]))
    }

    fn xy(self) -> [usize; 2] {
        self.0.to_ne_bytes().map(usize::from)
    }
}

fn ordinal_transform_simple<C: PrimInt + Ord, O: OrdinalType>(
    cardinal_input: ReadViewGray<C>,
    mut ordinal_output: WriteViewGray<O>,
    sorted_values: &mut [C],
    sorted_coords: &mut [PackedCoord],
) {
    // println!(
    //     "ordinal_transform_simple: cardinal_input dim={:?}, ordinal_output dim={:?}",
    //     cardinal_input.dim(),
    //     ordinal_output.dim()
    // );
    debug_assert_eq!(cardinal_input.dim(), ordinal_output.dim());
    let size = ordinal_output.len();
    debug_assert!(sorted_values.len() >= size);
    debug_assert_eq!(sorted_coords.len(), size);

    let mut tuples = cardinal_input
        .indexed_iter()
        .map(|((row, col), &pixel)| (pixel, PackedCoord::new(col, row)))
        .collect::<Vec<_>>();

    // Note: since some of the cardinal values may be duplicates, and the relative
    // ordering must be consistent between overlapping tiles in order to enable
    // solution-forwarding from one to the next, we use stable_sort here.
    tuples.sort();

    for (i, (((pixel, coord), sorted_value), sorted_coord)) in tuples
        .into_iter()
        .zip(sorted_values)
        .zip(sorted_coords)
        .enumerate()
    {
        let [col, row] = coord.xy();
        *sorted_value = pixel;
        *sorted_coord = coord;
        ordinal_output[[row, col]] = O::cast_from_usize(i >> O::ORDINAL_SHIFT);
    }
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

fn value_in_range(v: PackedCoord, col: usize, row: usize, threshold: usize) -> bool {
    let mut v = v.xy();
    v[0] = v[0].abs_diff(col);
    v[1] = v[1].abs_diff(row);
    let [dx_sq, dy_sq] = v.map(|v| v.pow(2));
    dx_sq + dy_sq <= threshold
}

fn find_rank<O: OrdinalType>(
    direction: SearchDirection,
    omnigram: &[PackedCoord],
    col: usize,
    row: usize,
    threshold: usize,
    rank: u16,
    count_col_ptr: &mut u16,
    pivot_col_ptr: &mut O,
) -> u16 {
    let mut count_val = *count_col_ptr;
    let mut pivot_val = pivot_col_ptr.cast_to_u16() << O::ORDINAL_SHIFT;

    // println!(
    //     "DEBUG find_rank: direction={:?}, col={}, row={}, threshold={}, rank={}, initial_count={}, initial_pivot={}, shifted_pivot={}, omnigram_len={}",
    //     direction,
    //     col,
    //     row,
    //     threshold,
    //     rank,
    //     count_val,
    //     pivot_col_ptr,
    //     pivot_val,
    //     omnigram.len()
    // );

    match direction {
        SearchDirection::Downward => {
            while count_val >= rank {
                for neg_ind in 1..=PIVOT_STEP {
                    let i = pivot_val - neg_ind;
                    if value_in_range(omnigram[usize::from(i)], col, row, threshold) {
                        count_val -= 1;
                        if count_val < rank {
                            return i;
                        }
                    }
                }

                pivot_val -= PIVOT_STEP;
                // println!("DEBUG: Downward - stepped pivot to {pivot_val}");
                *count_col_ptr = count_val;
                *pivot_col_ptr = O::cast_from_usize(usize::from(pivot_val >> O::ORDINAL_SHIFT));
            }
        }
        SearchDirection::Upward => {
            while count_val < rank {
                for ind in 0..PIVOT_STEP {
                    let i = pivot_val.cast_to_u16() + ind;
                    if value_in_range(omnigram[usize::from(i)], col, row, threshold) {
                        count_val += 1;
                        if count_val >= rank {
                            return i;
                        }
                    }
                }

                pivot_val += PIVOT_STEP;
                // println!("DEBUG: Upward - stepped pivot to {pivot_val}");
                *count_col_ptr = count_val;
                *pivot_col_ptr = O::cast_from_usize(usize::from(pivot_val >> O::ORDINAL_SHIFT));
            }
        }
    }

    // println!("DEBUG: find_rank failed - count_val={count_val}, rank={rank}, pivot_val={pivot_val}");
    panic!("End of FindRank() unexpectedly reached!");
}

fn search_up_down<O: OrdinalType>(
    col: usize,
    row: usize,
    threshold: usize,
    rank: u16,
    omnigram: &[PackedCoord],
    pivot_col_ptr: &mut O,
    count_col_ptr: &mut u16,
) -> u16 {
    // println!(
    //     "search_up_down: col={}, row={}, threshold={}, rank={}, pivot={}, count={}",
    //     col, row, threshold, rank, *pivot_col_ptr, *count_col_ptr
    // );

    // let mut ffi_pivot_col = *pivot_col_ptr;
    // let mut ffi_count_col = *count_col_ptr;
    // let ffi_res = unsafe {
    //     ffi::search_up_down(
    //         col,
    //         row,
    //         threshold,
    //         rank,
    //         omnigram.as_ptr().cast(),
    //         (&raw mut ffi_pivot_col).cast(),
    //         &raw mut ffi_count_col,
    //     )
    // };

    let rs_res = find_rank(
        if *count_col_ptr < rank {
            SearchDirection::Upward
        } else {
            SearchDirection::Downward
        },
        omnigram,
        col,
        row,
        threshold,
        rank,
        count_col_ptr,
        pivot_col_ptr,
    );

    // debug_assert_eq!(ffi_pivot_col, *pivot_col_ptr);
    // debug_assert_eq!(ffi_count_col, *count_col_ptr);
    // debug_assert_eq!(ffi_res, rs_res);

    rs_res
}

fn update_counts<O: OrdinalType>(
    ordinal_input: ReadViewGray<O>,
    radius: usize,
    row: usize,
    inset: &[u8],
    pivot: &[O],
    count: &mut [u16],
) {
    let output_width = ordinal_input.ncols() - 2 * radius;
    for col in 0..=(2 * radius) {
        let inset_val = usize::from(inset[col.abs_diff(radius)]);
        for ind in 0..output_width {
            let val_t = ordinal_input[[row + inset_val, col + ind]];
            let val_b = ordinal_input[[row + 2 * radius + 1 - inset_val, col + ind]];
            if val_b < pivot[ind] {
                count[ind] += 1;
            }
            if val_t < pivot[ind] {
                count[ind] -= 1;
            }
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
fn transpose_first_rows<O: OrdinalType>(
    ordinal_input: ReadViewGray<O>,
    radius: usize,
    inset: &[u8],
    pixels_left: &mut [O],
    pixels_right: &mut [O],
) {
    // println!(
    //     "transpose_first_rows: ordinal_input dim={:?}, radius={}, inset size={}, pixels_left size={}, pixels_right size={}",
    //     ordinal_input.dim(),
    //     radius,
    //     inset.len(),
    //     pixels_left.len(),
    //     pixels_right.len()
    // );

    // let mut ffi_pixels_left = pixels_left.to_owned();
    // let mut ffi_pixels_right = pixels_right.to_owned();
    // unsafe {
    //     if size_of::<O>() == 1 {
    //         ffi::transpose_first_rows_u8(
    //             ordinal_input.as_ptr().cast(),
    //             ordinal_input.ncols(),
    //             ordinal_input.nrows(),
    //             ordinal_input.stride_of(Axis(0)).cast_unsigned(),
    //             radius.to_i32().unwrap(),
    //             inset.as_ptr(),
    //             inset.len(),
    //             ffi_pixels_left.as_mut_ptr().cast(),
    //             ffi_pixels_left.len(),
    //             ffi_pixels_right.as_mut_ptr().cast(),
    //             ffi_pixels_right.len(),
    //         );
    //     } else {
    //         ffi::transpose_first_rows_u16(
    //             ordinal_input.as_ptr().cast(),
    //             ordinal_input.ncols(),
    //             ordinal_input.nrows(),
    //             ordinal_input.stride_of(Axis(0)).cast_unsigned(),
    //             radius.to_i32().unwrap(),
    //             inset.as_ptr(),
    //             inset.len(),
    //             ffi_pixels_left.as_mut_ptr().cast(),
    //             ffi_pixels_left.len(),
    //             ffi_pixels_right.as_mut_ptr().cast(),
    //             ffi_pixels_right.len(),
    //         );
    //     }
    // }

    let kernel_width_ceil = (2 * radius + 16) & !15;

    let output_width = ordinal_input.ncols() - 2 * radius;

    // Process pixels in (kBlockSize x kBlockSize) blocks
    for row in (0..kernel_width_ceil).step_by(O::BLOCK_SIZE) {
        let mut pl: O::BlockSized<Option<ArrayView1<O>>> = Default::default();
        let mut pr: O::BlockSized<Option<ArrayView1<O>>> = Default::default();

        // Sets up slices.
        for dy in 0..O::BLOCK_SIZE {
            if row + dy > 2 * radius {
                break;
            }
            let dr = (row + dy).abs_diff(radius);
            let inset_v = usize::from(inset[dr]);
            let row_view = ordinal_input.row(row + dy);
            pl[dy] = Some(row_view.slice_move(s![inset_v..]));
            pr[dy] = Some(row_view.slice_move(s![2 * radius - inset_v..]));
        }

        // Steps through blocks and shears/transposes into buffers.
        for col in (0..output_width).step_by(O::BLOCK_SIZE) {
            for dy in 0..O::BLOCK_SIZE {
                for dx in 0..O::BLOCK_SIZE {
                    let x = col + dx;
                    let idx = x * kernel_width_ceil + (row + dy);
                    if let Some(pl) = pl[dy] {
                        pixels_left[idx] = pl[x];
                    }
                    if let Some(pr) = pr[dy] {
                        pixels_right[idx] = pr[x];
                    }
                }
            }
        }
    }

    // debug_assert_eq!(ffi_pixels_left, pixels_left);
    // debug_assert_eq!(ffi_pixels_right, pixels_right);
}

fn solve_first_row<O: OrdinalType, C: PrimInt + Debug>(
    ordinal_input: ReadViewGray<O>,
    rank: u16,
    support: usize,
    omnigram: &[PackedCoord],
    inset: &[u8],
    ordinal_to_cardinal_lut: &[C],
    pivot: &mut [O; MAX_OUTPUT_TILE_COLS],
    count: &mut [u16; MAX_OUTPUT_TILE_COLS],
    mut cardinal_output: WriteViewGray<C>,
) {
    // println!(
    //     "solve_first_row: ordinal_input dim={:?}, rank={}, support={}, omnigram size={}, inset size={}, ordinal_to_cardinal_lut size={}, pivot size={}, count size={}, cardinal_output dim={:?}",
    //     ordinal_input.dim(),
    //     rank,
    //     support,
    //     omnigram.len(),
    //     inset.len(),
    //     ordinal_to_cardinal_lut.len(),
    //     pivot.len(),
    //     count.len(),
    //     cardinal_output.dim()
    // );

    // Invoke the C++ equivalent for the entire SolveFirstRow and store outputs separately
    // let mut whole_ffi_pivot = *pivot;
    // let mut whole_ffi_count = *count;
    // let mut whole_ffi_cardinal_output = cardinal_output.to_owned();
    // if size_of::<C>() == 1 {
    //     unsafe {
    //         ffi::solve_first_row_u8(
    //             ordinal_input.as_ptr().cast(),
    //             rank,
    //             support,
    //             omnigram.as_ptr().cast(),
    //             inset.as_ptr(),
    //             ordinal_to_cardinal_lut.as_ptr().cast(),
    //             whole_ffi_pivot.as_mut_ptr().cast(),
    //             whole_ffi_count.as_mut_ptr(),
    //             whole_ffi_cardinal_output.as_mut_ptr().cast(),
    //             ordinal_input.ncols(),
    //             ordinal_input.nrows(),
    //             cardinal_output.ncols(),
    //             cardinal_output.nrows(),
    //             ordinal_input.stride_of(Axis(0)).cast_unsigned(),
    //             cardinal_output.stride_of(Axis(0)).cast_unsigned(),
    //         );
    //     }
    // } else {
    //     unsafe {
    //         ffi::solve_first_row_u16(
    //             ordinal_input.as_ptr().cast(),
    //             rank,
    //             support,
    //             omnigram.as_ptr().cast(),
    //             inset.as_ptr(),
    //             ordinal_to_cardinal_lut.as_ptr().cast(),
    //             whole_ffi_pivot.as_mut_ptr().cast(),
    //             whole_ffi_count.as_mut_ptr(),
    //             whole_ffi_cardinal_output.as_mut_ptr().cast(),
    //             ordinal_input.ncols(),
    //             ordinal_input.nrows(),
    //             cardinal_output.ncols(),
    //             cardinal_output.nrows(),
    //             ordinal_input.stride_of(Axis(0)).cast_unsigned(),
    //             cardinal_output.stride_of(Axis(0)).cast_unsigned(),
    //         );
    //     }
    // }

    let output_width = cardinal_output.ncols();
    debug_assert_eq!(output_width % O::BLOCK_SIZE, 0);

    // Note: for reference, the entire first row could be solved "brute-force"
    // as follows:
    //
    //     for (int col = 0; col < output_width; ++col) {
    //       SolveFirstPixel(ordinal_input, rank, support, omnigram,
    //       inset,
    //                               ordinal_to_cardinal_lut, pivot,
    //                               count, cardinal_output, col);
    //     }

    // Invoke the C++ equivalent
    // let mut ffi_pivot = pivot[0];
    // let mut ffi_count = count[0];
    // let mut ffi_cardinal_output = cardinal_output.to_owned();
    // if size_of::<C>() == 1 {
    //     unsafe {
    //         ffi::solve_first_pixel_u8(
    //             ordinal_input.as_ptr().cast(),
    //             rank,
    //             support,
    //             omnigram.as_ptr().cast(),
    //             inset.as_ptr(),
    //             ordinal_to_cardinal_lut.as_ptr().cast(),
    //             (&raw mut ffi_pivot).cast(),
    //             &raw mut ffi_count,
    //             ffi_cardinal_output.as_mut_ptr().cast(),
    //             0,
    //             ordinal_input.ncols(),
    //             ordinal_input.nrows(),
    //             cardinal_output.ncols(),
    //             cardinal_output.nrows(),
    //             ordinal_input.stride_of(Axis(0)).cast_unsigned(),
    //             cardinal_output.stride_of(Axis(0)).cast_unsigned(),
    //         );
    //     }
    // } else {
    //     unsafe {
    //         ffi::solve_first_pixel_u16(
    //             ordinal_input.as_ptr().cast(),
    //             rank,
    //             support,
    //             omnigram.as_ptr().cast(),
    //             inset.as_ptr(),
    //             ordinal_to_cardinal_lut.as_ptr().cast(),
    //             (&raw mut ffi_pivot).cast(),
    //             &raw mut ffi_count,
    //             ffi_cardinal_output.as_mut_ptr().cast(),
    //             0,
    //             ordinal_input.ncols(),
    //             ordinal_input.nrows(),
    //             cardinal_output.ncols(),
    //             cardinal_output.nrows(),
    //             ordinal_input.stride_of(Axis(0)).cast_unsigned(),
    //             cardinal_output.stride_of(Axis(0)).cast_unsigned(),
    //         );
    //     }
    // }

    O::solve_first_pixel(
        ordinal_input,
        rank,
        support,
        omnigram,
        inset,
        ordinal_to_cardinal_lut,
        &mut pivot[0],
        &mut count[0],
        cardinal_output.view_mut(),
        0,
    );

    // println!(
    //     "solve_first_pixel({rank}, {support}) => pivot={}, count={}, cardinal={:?}",
    //     pivot[0],
    //     count[0],
    //     cardinal_output[[0, 0]]
    // );

    // debug_assert_eq!(ffi_pivot, pivot[0]);
    // debug_assert_eq!(ffi_count, count[0]);
    // debug_assert_eq!(ffi_cardinal_output, cardinal_output.to_owned());

    let mut pivot_val = pivot[0];
    let mut count_val = count[0];

    let radius = (ordinal_input.ncols() - output_width) / 2;
    let threshold = threshold_for_radius(radius);
    let kernel_width_ceil = (2 * radius + 16) & !15;

    // Rearranges the pixels in the top 'kernel_width' rows.
    let mut pixels_left = vec![O::ZERO; output_width * kernel_width_ceil];
    let mut pixels_right = vec![O::ZERO; output_width * kernel_width_ceil];

    transpose_first_rows(
        ordinal_input,
        radius,
        inset,
        &mut pixels_left,
        &mut pixels_right,
    );

    // Walks across the row, updating pivot and count for each output pixel.
    for col in 1..output_width {
        let pixels_left_ptr = &pixels_left[((col - 1) * kernel_width_ceil)..];
        let pixels_right_ptr = &pixels_right[(col * kernel_width_ceil)..];

        for row in 0..=2 * radius {
            if pixels_left_ptr[row] < pivot_val {
                count_val -= 1;
            }
            if pixels_right_ptr[row] < pivot_val {
                count_val += 1;
            }
        }

        pivot[col] = pivot_val;
        count[col] = count_val;

        let ordinal_output = search_up_down(
            col + radius,
            radius,
            threshold,
            rank,
            omnigram,
            &mut pivot[col],
            &mut count[col],
        );

        pivot_val = pivot[col];
        count_val = count[col];
        cardinal_output[[0, col]] = ordinal_to_cardinal_lut[ordinal_output.cast_to_usize()];
    }

    // for col in 0..output_width {
    //     debug_assert_eq!(
    //         whole_ffi_pivot[col], pivot[col],
    //         "pivot mismatch at col {col}"
    //     );
    //     debug_assert_eq!(
    //         whole_ffi_count[col], count[col],
    //         "count mismatch at col {col}"
    //     );
    //     debug_assert_eq!(
    //         whole_ffi_cardinal_output[[0, col]],
    //         cardinal_output[[0, col]],
    //         "cardinal_output mismatch at col {col}"
    //     );
    // }
}

fn search_up_down_row<O: OrdinalType, C: PrimInt>(
    row: usize,
    radius: usize,
    output_width: usize,
    threshold: usize,
    rank: u16,
    omnigram: &[PackedCoord],
    pivot: &mut [O; MAX_OUTPUT_TILE_COLS],
    count: &mut [u16; MAX_OUTPUT_TILE_COLS],
    ordinal_to_cardinal_lut: &[C],
    mut last_row_offsets: Option<&mut [PixelOffset]>,
    mut cardinal_output: WriteViewGray<C>,
) {
    for col in 0..output_width {
        let ordinal_output = search_up_down(
            col + radius,
            row + radius,
            threshold,
            rank,
            omnigram,
            &mut pivot[col],
            &mut count[col],
        );
        // Inverts the ordinal transform for this pixel and writes to output.
        if let Some(ref mut offsets) = last_row_offsets {
            offsets[col] = PixelOffset::from_u16(ordinal_output);
        } else {
            cardinal_output[[row, col]] = ordinal_to_cardinal_lut[usize::from(ordinal_output)];
        }
    }
}

fn fast_isotropic_median_filter_ordinal<O: OrdinalType, C: PrimInt + Debug>(
    ordinal_input: ReadViewGray<O>,
    percentile: f32,
    support: usize,
    inset: &[u8],
    ordinal_to_cardinal_lut: &[C],
    omnigram: &[PackedCoord],
    first_row_offsets: bool,
    last_row_offsets: bool,
    offsets: &mut [PixelOffset],
    mut cardinal_output: WriteViewGray<C>,
) {
    let (input_height, input_width) = ordinal_input.dim();
    let (output_height, output_width) = cardinal_output.dim();
    let radius = (input_width - output_width) / 2;

    // println!(
    //     "fast_isotropic_median_filter_ordinal: percentile={}, support={}, inset_len={}, first_row_offsets={}, last_row_offsets={}, ordinal_input dim={:?}, cardinal_output dim={:?}, radius={}",
    //     percentile,
    //     support,
    //     inset.len(),
    //     first_row_offsets,
    //     last_row_offsets,
    //     ordinal_input.dim(),
    //     cardinal_output.dim(),
    //     radius,
    // );

    // Consistency checks.
    debug_assert_eq!(input_width - output_width, input_height - output_height);
    debug_assert!(input_width > output_width);
    debug_assert!(input_height > output_height);
    debug_assert_eq!((input_width - output_width) % 2, 0);
    debug_assert_eq!((input_height - output_height) % 2, 0);
    debug_assert!(percentile >= 0.0);
    debug_assert!(percentile <= 1.0);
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
    let mut pivot = [O::default(); MAX_OUTPUT_TILE_COLS];
    let mut count = [0u16; MAX_OUTPUT_TILE_COLS];

    let threshold = threshold_for_radius(radius);

    // If solutions have been forwarded from previous tile, incorporates them.
    if first_row_offsets {
        // Use forwarded solutions from previous tile
        for col in 0..output_width {
            let offset_x = isize::from(offsets[col].dx);
            let offset_y = isize::from(offsets[col].dy);

            let piv = ordinal_input[[
                radius.wrapping_add_signed(offset_y),
                col + radius.wrapping_add_signed(offset_x),
            ]];
            // println!(
            //     "col={col}, offset=({offset_x}, {offset_y}), radius={radius}, rank={rank}, piv={piv}"
            // );

            let mut ct = rank - 1;

            let (ordinal_solution, pivot_value) = O::incorporate_forwarded_solutions(
                omnigram, radius, threshold, col, offset_x, offset_y, piv, &mut ct,
            );
            cardinal_output[[0, col]] = ordinal_to_cardinal_lut[ordinal_solution.cast_to_usize()];
            count[col] = ct;
            pivot[col] = pivot_value;

            // println!(
            //     "[{},{}] col: {} pivot: {} count: {} cardinal: {:?}",
            //     col + radius.wrapping_add_signed(offset_x),
            //     radius.wrapping_add_signed(offset_y),
            //     col,
            //     pivot[col],
            //     count[col],
            //     cardinal_output[[0, col]]
            // );
        }
    } else {
        solve_first_row(
            ordinal_input,
            rank,
            support,
            omnigram,
            inset,
            ordinal_to_cardinal_lut,
            &mut pivot,
            &mut count,
            cardinal_output.view_mut(),
        );
    }

    for row in 1..output_height {
        // Updates 'counts' array from previous row.
        update_counts(ordinal_input, radius, row - 1, inset, &pivot, &mut count);

        let encode = last_row_offsets && row == output_height - 1;

        // Using pivots and counts as a starting point, searches the compound
        // histogram for solutions for this output column.
        search_up_down_row(
            row,
            radius,
            output_width,
            threshold,
            rank,
            omnigram,
            &mut pivot,
            &mut count,
            ordinal_to_cardinal_lut,
            encode.then_some(offsets),
            cardinal_output.view_mut(),
        );
    }

    // If this is not the last tile in the column, finds the offset of the
    // solution for each output pixel in the last row.
    if last_row_offsets {
        for (col, offset) in offsets.iter_mut().enumerate().take(output_width) {
            let ordv = offset.to_u16();
            let [x, y] = omnigram[ordv as usize].xy();

            let offset_x = x.cast_signed().wrapping_sub_unsigned(col + radius);
            let offset_y = y
                .cast_signed()
                .wrapping_sub_unsigned(output_height - 1 + radius);

            #[expect(clippy::cast_possible_truncation)]
            {
                *offset = PixelOffset {
                    dx: offset_x as i8,
                    dy: offset_y as i8,
                };
            }
        }
    }
}

fn process_block<O: OrdinalType, C: PrimInt + Ord + Debug>(
    input_block: ReadViewGray<C>,
    radius: usize,
    percentile: f32,
    support: usize,
    inset: &[u8],
    out_tile_size_y: usize,
    output_block: WriteViewGray<C>,
) {
    // println!(
    //     "process_block: radius={}, percentile={}, support={}, inset_len={}, out_tile_size_y={}, input_block dim={:?}, output_block dim={:?}",
    //     radius,
    //     percentile,
    //     support,
    //     inset.len(),
    //     out_tile_size_y,
    //     input_block.dim(),
    //     output_block.dim()
    // );

    // Multiple of 32 bytes for SIMD friendliness.
    let tile_width_alignment = 16 / size_of::<O>();
    let output_block_height = output_block.nrows();
    let in_tile_size_y = out_tile_size_y + 2 * radius;

    // If the blocks are not aligned, we need to operate on padded copies.
    let mut input_block_padded;
    let mut output_block_padded;
    let (input_block, mut output_block, output_block_orig) =
        if output_block.ncols().is_multiple_of(tile_width_alignment) {
            (input_block.reborrow(), output_block.reborrow(), None)
        } else {
            let pad = tile_width_alignment - (output_block.ncols() % tile_width_alignment);
            input_block_padded = Gray::zeros((input_block.nrows(), input_block.ncols() + pad));
            input_block_padded
                .slice_mut(s![.., ..input_block.ncols()])
                .assign(&input_block);
            output_block_padded = Gray::zeros((output_block.nrows(), output_block.ncols() + pad));
            (
                input_block_padded.view(),
                output_block_padded.view_mut(),
                Some(output_block),
            )
        };
    let in_tile_size_x = input_block.ncols();

    // Allocates buffers for this thread.
    let mut input_ordinal = Gray::<O>::zeros((in_tile_size_y, in_tile_size_x));

    // Lookup table for inverse ordinal transform.
    let mut ordinal_to_cardinal_lut = vec![C::zero(); input_ordinal.len()];
    let mut pixel_offsets = vec![PixelOffset { dx: 0, dy: 0 }; input_block.ncols()];

    // Steps down the column of tiles, processing them sequentially.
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
        let output_tile = output_block.slice_mut(s![
            row.max(0) as usize
                ..out_tile_height
                    .wrapping_add_signed(row)
                    .min(output_block.nrows()),
            ..
        ]);
        debug_assert_eq!(input_tile.ncols(), output_tile.ncols() + 2 * radius);
        debug_assert_eq!(input_tile.nrows(), output_tile.nrows() + 2 * radius);
        let mut input_ordinal_cropped =
            input_ordinal.slice_mut(s![0..input_tile.nrows(), 0..input_tile.ncols()]);

        // The sorted_coords array can be thought of as an "omnigram"; any
        // element of the binary histogram of any region of the ordinal image
        // can be instantly extracted from it. Note that the span is padded by
        // kHistPad on either end to allow slight overshoot by the vector
        // inner loop which scans the array with a large stride. We allocate an
        // extra 16 elements (32 bytes) to allow for SIMD alignment.
        let tile_size = input_tile.ncols() * input_tile.nrows();
        let mut sorted_coords = vec![PackedCoord(0); tile_size + 2 * HIST_PAD + 16];

        // For the base pointer of the omnigram, we want to inset by kHistPad, but
        // also align to a multiple of 32 bytes for optimal SIMD performance.
        let mut omnigram = &mut sorted_coords[HIST_PAD..];
        let base = omnigram.as_ptr().align_offset(32);
        omnigram = &mut omnigram[base..][..tile_size];

        ordinal_transform_simple(
            input_tile,
            input_ordinal_cropped.view_mut(),
            &mut ordinal_to_cardinal_lut,
            omnigram,
        );

        if FEED_FORWARD {
            fast_isotropic_median_filter_ordinal::<O, C>(
                input_ordinal_cropped.view(),
                percentile,
                support,
                inset,
                &ordinal_to_cardinal_lut,
                omnigram,
                row > 0,
                out_tile_size_y.wrapping_add_signed(row) < output_block_height,
                &mut pixel_offsets,
                output_tile,
            );
            // If not last tile in row, sets up next tile to overlap one row to
            // process encoded solutions.
            if out_tile_size_y.wrapping_add_signed(row) < output_block_height {
                row -= 1;
            }
        } else {
            fast_isotropic_median_filter_ordinal::<O, C>(
                input_ordinal_cropped.view(),
                percentile,
                support,
                inset,
                &ordinal_to_cardinal_lut,
                omnigram,
                false,
                false,
                &mut pixel_offsets,
                output_tile,
            );
        }

        row = row.wrapping_add_unsigned(out_tile_size_y);
    }

    if let Some(mut output_block_orig) = output_block_orig {
        output_block_orig.assign(&output_block.slice(s![.., ..output_block_orig.ncols()]));
    }
}

// Done up to here

fn fast_isotropic_median_filter_simple_impl<O: OrdinalType, C: PrimInt + Send + Sync + Debug>(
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
    debug_assert!(input_width > output_width);
    debug_assert_eq!((input_width - output_width) % 2, 0);
    debug_assert!(radius <= MAXIMUM_FILTER_RADIUS);
    debug_assert!(percentile >= 0.0);
    debug_assert!(percentile <= 1.0);

    let mut inset_data = [0u8; MAXIMUM_FILTER_RADIUS + 1];
    let mut support = square_support;

    // Initializes the 'inset' array to a circular shape.
    let threshold = threshold_for_radius(radius);
    for (rad, inset) in inset_data.iter_mut().enumerate().take(radius + 1) {
        let chord = ((threshold - rad.pow(2)) as f64).sqrt() as usize;
        #[expect(clippy::cast_possible_truncation)]
        {
            *inset = (radius - chord) as u8;
        }
        support -= 4 * usize::from(*inset);
    }
    // The kernel shouldn't be a perfect square!
    debug_assert!(inset_data[radius] > 0);
    // For threading, avoids copying array.
    let inset = &inset_data;

    // Determine optimal output tile size
    let target_output_tile_size = if radius <= 96 { 64 } else { 56 };
    let mut out_tile_size_x = target_output_tile_size.clamp(32, 256);
    let out_tile_size_y = O::out_tile_size_y(out_tile_size_x, radius);

    out_tile_size_x = min(out_tile_size_x, 256 - 2 * radius) & !(O::BLOCK_SIZE - 1);
    let in_tile_size_x = out_tile_size_x + 2 * radius;

    // Loops through columns of tiles.
    output
        .axis_chunks_iter_mut(Axis(1), out_tile_size_x)
        .into_par_iter()
        .enumerate()
        .for_each(|(i, mut output_column)| {
            let col = i * out_tile_size_x;
            let input_column = input.slice(s![.., col..(col + in_tile_size_x).min(input_width)]);

            // Tile widths, padded to ensure alignment.
            let out_tile_width =
                (out_tile_size_x + (tile_width_alignment - 1)) & !(tile_width_alignment - 1);
            let in_tile_width = out_tile_width + 2 * radius;

            // Loops through vertical blocks of tiles, rather than entire columns. (The
            // finer granularity helps load-balance the work across threads.)
            let tiles_per_block = max(
                1,
                TARGET_OUTPUT_PIXELS_PER_BLOCK / (out_tile_size_x * out_tile_size_y),
            );
            let rows_per_block = out_tile_size_y * tiles_per_block
                - if FEED_FORWARD { tiles_per_block - 1 } else { 0 };

            output_column
                .axis_chunks_iter_mut(Axis(0), rows_per_block)
                .into_par_iter()
                .enumerate()
                .for_each(|(j, output_block)| {
                    let block_top = j * rows_per_block;
                    let input_block = input_column.slice_move(s![
                        block_top
                            ..(block_top + rows_per_block + 2 * radius).min(input_column.nrows()),
                        0..in_tile_width.min(input_column.ncols())
                    ]);

                    process_block::<O, C>(
                        input_block,
                        radius,
                        percentile,
                        support,
                        inset,
                        out_tile_size_y,
                        output_block,
                    );
                });
        });
}

fn fast_isotropic_median_filter_simple<C: PrimInt + Send + Sync + Debug>(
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
#[expect(clippy::missing_panics_doc)] // the panics here are unreachable
pub fn median_filter(img: &GrayImage, radius: u32) -> GrayImage {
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

    ImageBuffer::from_fn(in_w as u32, in_h as u32, |x, y| {
        image::Luma([input_padded[[y as usize, x as usize]]])
    })
    .save("padded_input.png")
    .unwrap();

    // Create the output GrayImage.
    let mut out = img.buffer_like();

    // Create a mutable view into the output GrayImage's buffer.
    let output_view = WriteViewGray::from_shape((h, w), out.as_mut()).unwrap();

    // Run the median filter. Use 0.5 percentile => median.
    fast_isotropic_median_filter_simple(input_padded.view(), 0.5, output_view);

    out
}
