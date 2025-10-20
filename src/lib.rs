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
    clippy::unnecessary_cast,
    clippy::cast_lossless
)]

use image::{GenericImage, GenericImageView, ImageBuffer, Luma, Primitive, SubImage};
use rayon;
use std::cmp::{max, min};
use std::fmt::Display;
use std::ops::{AddAssign, Deref, DerefMut, IndexMut, Shl, Shr, SubAssign};
use std::sync::{Arc, Mutex};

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
const MAXIMUM_FILTER_RADIUS: u32 = 100;

// Empirical threshold for switching between quantized 8-bit and full 16-bit
// ordinal images.
const MAXIMUM_QUANTIZED_RADIUS: u32 = 32;

// When set, the last row of solutions for each tile is encoded and forwarded to
// the next tile, avoiding an expensive initialization step. Set up here as a
// constant, to enable easier future debugging if needed.
const FEED_FORWARD: bool = true;

// In this simplified implementation the output tile size is fixed at 64x64
// pixels, but in principle it could go as high as 248x248.
const MAX_OUTPUT_TILE_COLS: u32 = 248;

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
    fn to_u16(self) -> u16 {
        u16::from_ne_bytes([self.dx as u8, self.dy as u8])
    }

    fn from_u16(value: u16) -> Self {
        let [dx, dy] = value.to_ne_bytes();
        PixelOffset {
            dx: dx as i8,
            dy: dy as i8,
        }
    }
}

trait OrdinalType:
    'static
    + Primitive
    + num_traits::PrimInt
    + Shl<Output = Self>
    + Shr<Output = Self>
    + Into<usize>
    + Display
    + AddAssign
    + SubAssign
    + Default
{
    const ZERO: Self;
    const ORDINAL_SHIFT: Self;
    const PIVOT_STEP: Self;

    const BLOCK_SIZE: u32;
    type BlockSized<T: Copy + Default>: IndexMut<usize, Output = T> + Copy + Default;

    fn cast_from_usize(value: usize) -> Self;

    fn cast_to_usize(self) -> usize {
        self.into()
    }

    // Solves for the top left pixel in the ordinal image, placing the exact
    // cardinal solution in cardinal_output(0, 0), and the quantized pivot and count
    // values in *pivot and *count, respectively.
    fn solve_first_pixel<C: Primitive>(
        ordinal_input: ReadViewGray<Self>,
        rank: u16,
        support: i32,
        omnigram: &[PackedCoord],
        inset: &[u8],
        ordinal_to_cardinal_lut: &[C],
        pivot: &mut [Self; MAX_OUTPUT_TILE_COLS as usize],
        count: &mut [u16; MAX_OUTPUT_TILE_COLS as usize],
        cardinal_output: WriteViewGray<C>,
        col: u32,
    );

    // If solutions have been forwarded from previous tile, incorporates them per column.
    fn incorporate_forwarded_solutions(
        omnigram: &[PackedCoord],
        radius: u32,
        threshold: u32,
        col: u32,
        offset_x: i32,
        offset_y: i32,
        piv: Self,
        ct: &mut u16,
    ) -> (/* solution */ Self, /* pivot */ Self);
}

impl OrdinalType for u8 {
    const ZERO: Self = 0;
    const ORDINAL_SHIFT: Self = 6;
    const PIVOT_STEP: Self = 64;

    const BLOCK_SIZE: u32 = 16;
    type BlockSized<T: Copy + Default> = [T; Self::BLOCK_SIZE as usize];

    fn cast_from_usize(value: usize) -> Self {
        if cfg!(debug_assertions) {
            value.try_into().expect("value out of range")
        } else {
            value as Self
        }
    }

    fn solve_first_pixel<C: Primitive>(
        ordinal_input: ReadViewGray<u8>,
        rank: u16,
        _support: i32,
        omnigram: &[PackedCoord],
        inset: &[u8],
        ordinal_to_cardinal_lut: &[C],
        pivot: &mut [Self; MAX_OUTPUT_TILE_COLS as usize],
        count: &mut [u16; MAX_OUTPUT_TILE_COLS as usize],
        mut cardinal_output: WriteViewGray<C>,
        col: u32,
    ) {
        let radius = (ordinal_input.width() - cardinal_output.width()) / 2;

        // Makes a histogram of the top left circular ROI.
        let mut hist = [0u16; 256];
        for y in 0..=2 * radius {
            let inset_v = u32::from(inset[radius.abs_diff(y) as usize]);
            for x in inset_v..=(2 * radius - inset_v) {
                hist[ordinal_input.get_pixel(x + col, y)[0] as usize] += 1;
            }
        }

        // Scans the histogram to find the index of the 'rank'th value.
        let mut ct = 0;
        for i in 0..256 {
            ct += hist[i];
            if ct >= rank {
                pivot[col as usize] = i as u8;
                count[col as usize] = ct - hist[i];
                break;
            }
        }

        println!(
            "DEBUG solve_first_pixel_u8: col={}, radius={}, threshold={}, rank={}, pivot={}, count={}",
            col,
            radius,
            threshold_for_radius(radius),
            rank,
            pivot[col as usize],
            count[col as usize]
        );
        print!("DEBUG omnigram first 10 values: ");
        for i in 0..min(10, omnigram.len()) {
            print!("{} ", omnigram[i].0);
        }
        println!();

        // Finds the exact solution in the omnigram and writes to output.
        // TODO: This is slight overkill. We know the solution is in the
        // next 64 values of the omnigram, so we could find it without the full
        // SearchUpDown logic. Also, we don't need to write the cardinal value to the
        // output, since it was already written by the previous tile.
        let threshold = threshold_for_radius(radius);

        let ordinal_output = search_up_down(
            radius + col,
            radius,
            threshold,
            rank,
            omnigram,
            &mut pivot[col as usize],
            &mut count[col as usize],
        );
        cardinal_output.put_pixel(
            col,
            0,
            Luma([ordinal_to_cardinal_lut[usize::from(ordinal_output)]]),
        );
    }

    fn incorporate_forwarded_solutions(
        omnigram: &[PackedCoord],
        radius: u32,
        threshold: u32,
        col: u32,
        offset_x: i32,
        offset_y: i32,
        piv: Self,
        ct: &mut u16,
    ) -> (/* solution */ Self, /* pivot */ Self) {
        // The pivot is approximate. We need to search the omnigram
        // to find a match for the exact offset, which will tell us the exact
        // pivot value. The exact value is somewhere in [piv .. piv + 63]. As
        // we search, we keep track of the number of non-solution pixels that
        // are within the circular window, and decrement the count for the
        // original quantized pivot to match.
        let target_x = col + radius + offset_x as u32;
        let target_y = radius + offset_y as u32;
        let target_xy = PackedCoord::new(target_x, target_y);

        let mut found = false;
        let mut ind = 0;
        while ind < (1 << Self::ORDINAL_SHIFT) {
            let coords_xy = omnigram[(piv + ind) as usize];
            if coords_xy == target_xy {
                found = true;
                break;
            }
            let [coords_x, coords_y] = coords_xy.xy().map(u32::from);
            let dx = coords_x - (col + radius);
            let dy = coords_y - radius;
            if dx.pow(2) + dy.pow(2) <= threshold {
                *ct -= 1;
            }
            assert!(*ct >= 0);
            ind += 1;
        }
        assert!(found);

        (piv + ind, piv >> Self::ORDINAL_SHIFT)
    }
}

impl OrdinalType for u16 {
    const ZERO: Self = 0;
    const ORDINAL_SHIFT: Self = 0;
    const PIVOT_STEP: Self = 64;

    const BLOCK_SIZE: u32 = 8;
    type BlockSized<T: Copy + Default> = [T; Self::BLOCK_SIZE as usize];

    fn cast_from_usize(value: usize) -> Self {
        if cfg!(debug_assertions) {
            value.try_into().expect("value out of range")
        } else {
            value as Self
        }
    }

    fn solve_first_pixel<C: Primitive>(
        ordinal_input: ReadViewGray<u16>,
        rank: u16,
        support: i32,
        _omnigram: &[PackedCoord],
        inset: &[u8],
        ordinal_to_cardinal_lut: &[C],
        pivot: &mut [Self; MAX_OUTPUT_TILE_COLS as usize],
        count: &mut [u16; MAX_OUTPUT_TILE_COLS as usize],
        mut cardinal_output: WriteViewGray<C>,
        col: u32,
    ) {
        let radius = (ordinal_input.width() - cardinal_output.width()) / 2;

        // Gathers pixels from the top left circular ROI.
        let mut top_left_pixels = Vec::with_capacity(support as usize);
        for y in 0..=2 * radius {
            let inset_v = u32::from(inset[y.abs_diff(radius) as usize]);
            for x in inset_v..=(2 * radius - inset_v) {
                top_left_pixels.push(ordinal_input.get_pixel(x + col, y)[0]);
            }
        }

        // Finds the 'rank'th value in the top left circular ROI, which is the
        // result for this output pixel.
        let rank_idx = usize::from(rank) - 1;
        top_left_pixels.select_nth_unstable(rank_idx);

        cardinal_output.put_pixel(
            col,
            0,
            Luma([ordinal_to_cardinal_lut[usize::from(top_left_pixels[rank_idx])]]),
        );

        // Rounds down to multiple of 64 for SIMD-friendliness.
        let pivot_val = top_left_pixels[rank_idx] & 0xFFC0;

        // Counts the number of pixels in the top left circular ROI that are below
        // the 'rank'th value.
        let mut count_val = 0;
        for i in 0..rank_idx {
            if top_left_pixels[i] < pivot_val {
                count_val += 1;
            }
        }

        pivot[col as usize] = pivot_val;
        count[col as usize] = count_val;
    }

    fn incorporate_forwarded_solutions(
        omnigram: &[PackedCoord],
        radius: u32,
        threshold: u32,
        col: u32,
        _offset_x: i32,
        _offset_y: i32,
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

type Gray<C> = ImageBuffer<Luma<C>, Vec<C>>;
type ReadViewGray<'img, C> = SubImage<&'img Gray<C>>;
type WriteViewGray<'img, C> = SubImage<&'img mut Gray<C>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct PackedCoord(u16);

impl PackedCoord {
    fn new(x: u32, y: u32) -> Self {
        let x = u8::try_from(x).expect("x out of range");
        let y = u8::try_from(y).expect("y out of range");
        PackedCoord(u16::from_ne_bytes([x, y]))
    }

    fn xy(self) -> [u32; 2] {
        self.0.to_ne_bytes().map(u32::from)
    }
}

fn ordinal_transform_simple<C: Primitive + Ord, O: OrdinalType>(
    cardinal_input: ReadViewGray<C>,
    mut ordinal_output: WriteViewGray<O>,
    sorted_values: &mut [C],
    sorted_coords: &mut [PackedCoord],
) {
    let (width, height) = ordinal_output.dimensions();
    debug_assert_eq!(cardinal_input.dimensions(), (width, height));
    let size = (width * height) as usize;
    debug_assert!(sorted_values.len() >= size);
    debug_assert_eq!(sorted_coords.len(), size);

    let mut tuples = cardinal_input
        .pixels()
        .map(|(col, row, pixel)| (pixel[0], PackedCoord::new(col, row)))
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
        ordinal_output.put_pixel(col, row, Luma([O::cast_from_usize(i) >> O::ORDINAL_SHIFT]));
    }
}

// The threshold is used to determine inclusion in the circular window.
// For a pixel at offset (dx, dy) from the center, it is included iff:
//   (dx * dx + dy * dy) <= threshold.
// Radius = 1 is special-cased to avoid a square window shape.
fn threshold_for_radius(radius: u32) -> u32 {
    if radius == 1 {
        1
    } else {
        (radius as f32 + 0.5).powi(2) as u32
    }
}

fn value_in_range(v: PackedCoord, col: u32, row: u32, threshold: u32) -> bool {
    let mut v = v.xy().map(u32::from);
    v[0] -= col;
    v[1] -= row;
    let [dx_sq, dy_sq] = v.map(|v| v.pow(2));
    dx_sq + dy_sq <= threshold
}

fn find_rank<O: OrdinalType>(
    direction: SearchDirection,
    omnigram: &[PackedCoord],
    col: u32,
    row: u32,
    threshold: u32,
    rank: u16,
    count_col_ptr: &mut u16,
    pivot_col_ptr: &mut O,
) -> u16 {
    let mut count_val = *count_col_ptr;
    let mut pivot_val = *pivot_col_ptr << O::ORDINAL_SHIFT;

    println!(
        "DEBUG find_rank: direction={:?}, col={}, row={}, threshold={}, rank={}, initial_count={}, initial_pivot={}, shifted_pivot={}, omnigram_len={}",
        direction,
        col,
        row,
        threshold,
        rank,
        count_val,
        pivot_col_ptr,
        pivot_val,
        omnigram.len()
    );

    match direction {
        SearchDirection::Downward => {
            while count_val >= rank {
                for neg_ind in 1..=O::PIVOT_STEP.cast_to_usize() {
                    let i = pivot_val.cast_to_usize() - neg_ind;
                    if value_in_range(omnigram[i], col, row, threshold) {
                        count_val -= 1;
                        if count_val < rank {
                            println!(
                                "DEBUG: Downward - found solution at idx={}, count_val={}",
                                i, count_val
                            );
                            return i as u16;
                        }
                    }
                }

                pivot_val -= O::PIVOT_STEP;
                println!("DEBUG: Downward - stepped pivot to {}", pivot_val);
                *count_col_ptr = count_val;
                *pivot_col_ptr = pivot_val >> O::ORDINAL_SHIFT;
            }
        }
        SearchDirection::Upward => {
            while count_val < rank {
                for ind in 0..O::PIVOT_STEP.cast_to_usize() {
                    let i = pivot_val.cast_to_usize() + ind;
                    if value_in_range(omnigram[i], col, row, threshold) {
                        count_val += 1;
                        if count_val >= rank {
                            println!(
                                "DEBUG: Upward - found solution at idx={}, count_val={}",
                                i, count_val
                            );
                            return i as u16;
                        }
                    }
                }

                pivot_val += O::PIVOT_STEP;
                println!("DEBUG: Upward - stepped pivot to {}", pivot_val);
                *count_col_ptr = count_val;
                *pivot_col_ptr = pivot_val >> O::ORDINAL_SHIFT;
            }
        }
    }

    println!(
        "DEBUG: find_rank failed - count_val={}, rank={}, pivot_val={}",
        count_val, rank, pivot_val
    );
    panic!("End of FindRank() unexpectedly reached!");
}

fn search_up_down<O: OrdinalType>(
    col: u32,
    row: u32,
    threshold: u32,
    rank: u16,
    omnigram: &[PackedCoord],
    pivot_col_ptr: &mut O,
    count_col_ptr: &mut u16,
) -> u16 {
    find_rank(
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
    )
}

fn update_counts<O: OrdinalType>(
    ordinal_input: ReadViewGray<O>,
    radius: u32,
    row: u32,
    inset: &[u8],
    pivot: &[O],
    count: &mut [u16],
) {
    let output_width = ordinal_input.width() - 2 * radius;
    for col in 0..=(2 * radius) {
        let inset_val = u32::from(inset[u32::abs_diff(col, radius) as usize]);
        for ind in 0..output_width {
            let val_t = ordinal_input.get_pixel(col + ind, row + inset_val)[0];
            let val_b = ordinal_input.get_pixel(col + ind, row + 2 * radius + 1 - inset_val)[0];
            let ind = ind as usize;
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
    radius: u32,
    inset: &[u8],
    pixels_left: &mut [O],
    pixels_right: &mut [O],
) {
    let kernel_width_ceil = (2 * radius + 16) & !15;

    let output_width = ordinal_input.width() - 2 * radius;
    let zeros = [O::ZERO; 256];

    let ordinal_input_full = ordinal_input.inner();
    let (ordinal_input_x, ordinal_input_y) = ordinal_input.offsets();

    // Process pixels in (kBlockSize x kBlockSize) blocks
    for row in (0..kernel_width_ceil).step_by(O::BLOCK_SIZE as usize) {
        let mut pl: O::BlockSized<&[O]> = Default::default();
        let mut pr: O::BlockSized<&[O]> = Default::default();

        // Sets up slices.
        for dy in 0..O::BLOCK_SIZE {
            if row + dy > 2 * radius {
                pl[dy as usize] = &zeros;
                pr[dy as usize] = &zeros;
                continue;
            }
            let dr = (row + dy).abs_diff(radius);
            let inset_v = inset[dr as usize];
            pl[dy as usize] = &ordinal_input_full.as_raw()[usize::from(inset_v)
                + ((row + dy + ordinal_input_y) * ordinal_input_full.width() + ordinal_input_x)
                    as usize
                - 1..];
        }

        // Steps through blocks and shears/transposes into buffers.
        for col in (0..output_width).step_by(O::BLOCK_SIZE as usize) {
            for dy in 0..O::BLOCK_SIZE {
                for dx in 0..O::BLOCK_SIZE {
                    let x = col + dx;
                    let idx = x * kernel_width_ceil + (row + dy);
                    pixels_left[idx as usize] = pl[dy as usize][x as usize];
                    pixels_right[idx as usize] = pr[dy as usize][x as usize];
                }
            }
        }
    }
}

fn solve_first_row<O: OrdinalType, C: Primitive>(
    ordinal_input: ReadViewGray<O>,
    rank: u16,
    support: i32,
    omnigram: &[PackedCoord],
    inset: &[u8],
    ordinal_to_cardinal_lut: &[C],
    pivot: &mut [O; MAX_OUTPUT_TILE_COLS as usize],
    count: &mut [u16; MAX_OUTPUT_TILE_COLS as usize],
    mut cardinal_output: WriteViewGray<C>,
) {
    let output_width = cardinal_output.width();
    assert_eq!(output_width % O::BLOCK_SIZE, 0);

    // Note: for reference, the entire first row could be solved "brute-force"
    // as follows:
    //
    //     for (int col = 0; col < output_width; ++col) {
    //       SolveFirstPixel(ordinal_input, rank, support, omnigram,
    //       inset,
    //                               ordinal_to_cardinal_lut, pivot,
    //                               count, cardinal_output, col);
    //     }

    O::solve_first_pixel(
        ordinal_input.view(0, 0, ordinal_input.width(), ordinal_input.height()),
        rank,
        support,
        omnigram,
        inset,
        ordinal_to_cardinal_lut,
        pivot,
        count,
        cardinal_output.sub_image(0, 0, cardinal_output.width(), cardinal_output.height()),
        0,
    );

    let mut pivot_val = pivot[0];
    let mut count_val = count[0];

    let radius = (ordinal_input.width() - output_width) / 2;
    let threshold = threshold_for_radius(radius);
    let kernel_width_ceil = (2 * radius + 16) & !15;

    // Rearranges the pixels in the top 'kernel_width' rows.
    let mut pixels_left = vec![O::ZERO; (output_width * kernel_width_ceil) as usize];
    let mut pixels_right = vec![O::ZERO; (output_width * kernel_width_ceil) as usize];

    transpose_first_rows(
        ordinal_input,
        radius,
        inset,
        &mut pixels_left,
        &mut pixels_right,
    );

    // Walks across the row, updating pivot and count for each output pixel.
    for col in 1..output_width {
        let pixels_left_ptr = &pixels_left[(col * kernel_width_ceil) as usize..];
        let pixels_right_ptr = &pixels_right[(col * kernel_width_ceil) as usize..];

        for row in 0..=2 * radius as usize {
            if pixels_left_ptr[row] < pivot_val {
                count_val -= 1;
            }
            if pixels_right_ptr[row] < pivot_val {
                count_val += 1;
            }
        }

        pivot[col as usize] = pivot_val;
        count[col as usize] = count_val;

        let ordinal_output = search_up_down(
            col + radius,
            0 + radius,
            threshold,
            rank,
            omnigram,
            &mut pivot[col as usize],
            &mut count[col as usize],
        );

        pivot_val = pivot[col as usize];
        count_val = count[col as usize];
        cardinal_output.put_pixel(
            col,
            0,
            Luma([ordinal_to_cardinal_lut[ordinal_output.cast_to_usize()]]),
        );
    }
}

fn search_up_down_row<O: OrdinalType, C: Primitive>(
    row: u32,
    radius: u32,
    output_width: u32,
    threshold: u32,
    rank: u16,
    omnigram: &[PackedCoord],
    pivot: &mut [O; MAX_OUTPUT_TILE_COLS as usize],
    count: &mut [u16; MAX_OUTPUT_TILE_COLS as usize],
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
            &mut pivot[col as usize],
            &mut count[col as usize],
        );
        // Inverts the ordinal transform for this pixel and writes to output.
        if let Some(ref mut offsets) = last_row_offsets {
            offsets[col as usize] = PixelOffset::from_u16(ordinal_output);
        } else {
            cardinal_output.put_pixel(
                col,
                row,
                Luma([ordinal_to_cardinal_lut[usize::from(ordinal_output)]]),
            );
        }
    }
}

fn fast_isotropic_median_filter_ordinal<O: OrdinalType, C: Primitive>(
    ordinal_input: ReadViewGray<O>,
    percentile: f32,
    support: i32,
    inset: &[u8],
    ordinal_to_cardinal_lut: &[C],
    omnigram: &[PackedCoord],
    first_row_offsets: bool,
    last_row_offsets: bool,
    offsets: &mut [PixelOffset],
    mut cardinal_output: WriteViewGray<C>,
) {
    let (input_width, input_height) = ordinal_input.dimensions();
    let (output_width, output_height) = cardinal_output.dimensions();
    let radius = (input_width - output_width) / 2;

    // Consistency checks.
    assert_eq!(input_width - output_width, input_height - output_height);
    assert!(input_width > output_width);
    assert!(input_height > output_height);
    assert_eq!((input_width - output_width) % 2, 0);
    assert_eq!((input_height - output_height) % 2, 0);
    assert!(percentile >= 0.0);
    assert!(percentile <= 1.0);
    assert!(output_width <= MAX_OUTPUT_TILE_COLS);

    // Note: `rank` is 1-based. E.g. for a 3x3 kernel it will be in [1 .. 9].
    let rank = (percentile * (support - 1) as f32 + 1.5) as u16;

    // Pivots and Counts. The "pivot" for each output column is a brightness
    // threshold close to the previous scanline's output for that column, and
    // the "count" is the number of input pixels within that output pixel's ROI
    // that are strictly below the corresponding 'pivot' value. These arrays are
    // updated as the ROI's sweep from top to bottom of the tile.
    // Note: the arrays are allocated with `alignas` to ensure 32-byte vector
    // alignment, required for certain AVX load and store instructions.
    let mut pivot = [O::default(); MAX_OUTPUT_TILE_COLS as usize];
    let mut count = [0u16; MAX_OUTPUT_TILE_COLS as usize];

    let threshold = threshold_for_radius(radius);

    // If solutions have been forwarded from previous tile, incorporates them.
    if first_row_offsets {
        // Use forwarded solutions from previous tile
        for col in 0..output_width {
            let offset_x = i32::from(offsets[col as usize].dx);
            let offset_y = i32::from(offsets[col as usize].dy);

            let piv = ordinal_input
                .get_pixel(col + radius + offset_x as u32, radius + offset_y as u32)[0];
            let mut ct = rank - 1;

            let (ordinal_solution, pivot_value) = O::incorporate_forwarded_solutions(
                omnigram, radius, threshold, col, offset_x, offset_y, piv, &mut ct,
            );
            cardinal_output.put_pixel(
                col,
                0,
                Luma([ordinal_to_cardinal_lut[ordinal_solution.cast_to_usize()]]),
            );
            count[col as usize] = ct;
            pivot[col as usize] = pivot_value;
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
            cardinal_output.sub_image(0, 0, cardinal_output.width(), cardinal_output.height()),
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
            cardinal_output.sub_image(0, 0, cardinal_output.width(), cardinal_output.height()),
        );
    }

    // If this is not the last tile in the column, finds the offset of the
    // solution for each output pixel in the last row.
    if last_row_offsets {
        for col in 0..output_width {
            let ordv = offsets[col as usize].to_u16();
            let [x, y] = omnigram[ordv as usize].xy();

            let offset_x = x - (col + radius);
            let offset_y = y - (output_height - 1 + radius);

            offsets[col as usize] = PixelOffset {
                dx: offset_x as i8,
                dy: offset_y as i8,
            };
        }
    }
}

fn copy_contents<P>(
    src: SubImage<impl Deref<Target: GenericImageView<Pixel = P>>>,
    mut dst: SubImage<impl DerefMut<Target: GenericImage<Pixel = P> + Sized>>,
) {
    // TODO: Optimize with bulk row copies perhaps.
    for (x, y, pixel) in src.pixels() {
        dst.put_pixel(x, y, pixel);
    }
}

fn process_block<O: OrdinalType, C: Primitive + Ord>(
    input_block: ReadViewGray<C>,
    radius: u32,
    percentile: f32,
    support: i32,
    inset: &[u8],
    out_tile_size_y: usize,
    output_block: WriteViewGray<C>,
) {
    // Multiple of 32 bytes for SIMD friendliness.
    let tile_width_alignment = 16 / std::mem::size_of::<O>();
    let output_block_height = output_block.height() as usize;
    let in_tile_size_y = out_tile_size_y + 2 * radius as usize;

    // If the blocks are not aligned, we need to operate on padded copies.
    let mut input_block_padded;
    let mut output_block_padded;
    let (input_block, mut output_block, output_block_orig) =
        if output_block.width() as usize % tile_width_alignment != 0 {
            let pad = tile_width_alignment - (output_block.width() as usize % tile_width_alignment);
            input_block_padded = Gray::new(input_block.width() + pad as u32, input_block.height());
            output_block_padded =
                ImageBuffer::new(output_block.width() + pad as u32, output_block.height());
            copy_contents(
                input_block,
                input_block_padded.sub_image(
                    0,
                    0,
                    input_block_padded.width(),
                    input_block_padded.height(),
                ),
            );
            (
                input_block_padded.view(
                    0,
                    0,
                    input_block_padded.width(),
                    input_block_padded.height(),
                ),
                output_block_padded.sub_image(
                    0,
                    0,
                    output_block_padded.width(),
                    output_block_padded.height(),
                ),
                Some(output_block),
            )
        } else {
            (input_block, output_block, None)
        };
    let in_tile_size_x = input_block.width() as usize;

    // Allocates buffers for this thread.
    let mut input_ordinal = Gray::<O>::new(in_tile_size_x as u32, in_tile_size_y as u32);

    // Lookup table for inverse ordinal transform.
    let mut ordinal_to_cardinal_lut = vec![C::zero(); input_ordinal.len()];
    let mut pixel_offsets = vec![PixelOffset { dx: 0, dy: 0 }; input_block.width() as usize];

    // Steps down the column of tiles, processing them sequentially.
    let mut row = 0;
    while row < output_block_height {
        let out_tile_height = min(row + out_tile_size_y, output_block_height) - row;
        let in_tile_height = out_tile_height + 2 * radius as usize;
        let input_tile =
            input_block.view(0, row as u32, input_block.width(), in_tile_height as u32);
        let output_tile =
            output_block.sub_image(0, row as u32, output_block.width(), out_tile_height as u32);
        assert_eq!(input_tile.width(), output_tile.width() + 2 * radius);
        assert_eq!(input_tile.height(), output_tile.height() + 2 * radius);
        let mut input_ordinal_cropped =
            input_ordinal.sub_image(0, 0, input_tile.width(), input_tile.height());

        // The sorted_coords array can be thought of as an "omnigram"; any
        // element of the binary histogram of any region of the ordinal image
        // can be instantly extracted from it. Note that the span is padded by
        // kHistPad on either end to allow slight overshoot by the vector
        // inner loop which scans the array with a large stride. We allocate an
        // extra 16 elements (32 bytes) to allow for SIMD alignment.
        let tile_size = input_tile.width() as usize * input_tile.height() as usize;
        let mut sorted_coords = vec![PackedCoord(0); tile_size + 2 * HIST_PAD + 16];

        // For the base pointer of the omnigram, we want to inset by kHistPad, but
        // also align to a multiple of 32 bytes for optimal SIMD performance.
        let mut omnigram = &mut sorted_coords[HIST_PAD..];
        let base = omnigram.as_ptr().align_offset(32);
        omnigram = &mut omnigram[base..][..tile_size];

        ordinal_transform_simple(
            input_tile,
            input_ordinal_cropped.sub_image(
                0,
                0,
                input_ordinal_cropped.width(),
                input_ordinal_cropped.height(),
            ),
            &mut ordinal_to_cardinal_lut,
            omnigram,
        );

        let input_ordinal_cropped = input_ordinal_cropped.view(
            0,
            0,
            input_ordinal_cropped.width(),
            input_ordinal_cropped.height(),
        );

        if FEED_FORWARD {
            fast_isotropic_median_filter_ordinal::<O, C>(
                input_ordinal_cropped,
                percentile,
                support,
                inset,
                &ordinal_to_cardinal_lut,
                omnigram,
                row > 0,
                row + out_tile_size_y < output_block_height,
                &mut pixel_offsets,
                output_tile,
            );
            // If not last tile in row, sets up next tile to overlap one row to
            // process encoded solutions.
            if row + out_tile_size_y < output_block_height {
                row -= 1;
            }
        } else {
            fast_isotropic_median_filter_ordinal::<O, C>(
                input_ordinal_cropped,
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

        row += out_tile_size_y;
    }

    if let Some(output_block_orig) = output_block_orig {
        // CopyContents(output_block.ReadView(), output_block_orig);
        copy_contents(output_block, output_block_orig);
    }
}

// Done up to here

fn fast_isotropic_median_filter_simple_impl<O: OrdinalType, C: Primitive>(
    input: &Gray<C>,
    percentile: f32,
    output: &mut Gray<C>,
) {
    let input_width = input.width() as usize;
    let input_height = input.height() as usize;
    let output_width = output.width() as usize;
    let output_height = output.height() as usize;
    let radius = (input.width() - output.width()) / 2;
    let square_support = (2 * radius + 1).pow(2);

    // Consistency checks
    assert_eq!(input_width - output_width, input_height - output_height);
    assert!(input_width > output_width);
    assert_eq!((input_width - output_width) % 2, 0);
    assert!(radius <= MAXIMUM_FILTER_RADIUS);
    assert!(percentile >= 0.0 && percentile <= 1.0);

    // Initialize inset array
    let mut inset_data = vec![0u8; (radius + 1) as usize];
    let mut support = square_support;
    let threshold = threshold_for_radius(radius);

    for rad in 0..=radius {
        let chord = (threshold - rad.pow(2)).isqrt();
        inset_data[rad as usize] = (radius - chord) as u8;
        support -= 4 * inset_data[rad as usize] as i32;
    }
    assert!(inset_data[radius as usize] > 0);

    // Determine optimal output tile size
    let target_output_tile_size = if radius <= 96 { 64 } else { 56 };
    let mut out_tile_size_x = target_output_tile_size.clamp(32, 256);
    let mut out_tile_size_y = target_output_tile_size.clamp(32, 256);

    if O::ORDINAL_SHIFT > 0 {
        // 8-bit ordinal
        out_tile_size_y = 16384 / (out_tile_size_x + 2 * radius as usize) - 2 * radius as usize;
        out_tile_size_y = min(out_tile_size_y, out_tile_size_x + 16);
    }

    out_tile_size_x = min(out_tile_size_x, 256 - 2 * radius as usize) & !(O::BLOCK_SIZE - 1);

    // Convert images to buffers
    let input_buffer = input.as_raw();
    let output_buffer = Arc::new(Mutex::new(vec![0u8; output_width * output_height]));

    // Loop through columns of tiles using rayon
    let mut col = 0;
    while col < output_width {
        let col_end = min(col + out_tile_size_x, output_width);
        let out_tile_width = col_end - col;
        let in_tile_width = out_tile_width + 2 * radius as usize;

        // Extract input column
        let mut input_column = vec![0u8; in_tile_width * input_height];
        for y in 0..input_height {
            for x in 0..in_tile_width {
                let src_x = col + x;
                if src_x < input_width {
                    input_column[y * in_tile_width + x] = input_buffer[y * input_width + src_x];
                }
            }
        }

        // Loop through vertical blocks
        const TARGET_OUTPUT_PIXELS_PER_BLOCK: usize = 65536;
        let tiles_per_block = max(
            1,
            TARGET_OUTPUT_PIXELS_PER_BLOCK / (out_tile_size_x * out_tile_size_y),
        );
        let rows_per_block =
            out_tile_size_y * tiles_per_block - if FEED_FORWARD { tiles_per_block - 1 } else { 0 };

        let mut block_tasks = Vec::new();

        let mut block_top = 0;
        while block_top < output_height {
            let block_bottom = min(block_top + rows_per_block, output_height);
            let block_height = block_bottom - block_top;
            let in_block_height = min(block_height + 2 * radius as usize, input_height - block_top);

            // Extract input block
            let mut input_block = vec![0u8; in_tile_width * in_block_height];
            for y in 0..in_block_height {
                let src_y = block_top + y;
                if src_y < input_height {
                    for x in 0..in_tile_width {
                        input_block[y * in_tile_width + x] =
                            input_column[src_y * in_tile_width + x];
                    }
                }
            }

            block_tasks.push((
                input_block,
                in_tile_width,
                in_block_height,
                block_top,
                block_height,
                col,
                out_tile_width,
            ));
            block_top += rows_per_block;
        }

        // Process blocks in parallel using rayon::scope
        let inset_ref = &inset_data;
        let output_buffer_ref = &output_buffer;

        rayon::scope(|s| {
            for (input_block, in_width, in_height, b_top, b_height, c, o_width) in block_tasks {
                let output_buf_clone = Arc::clone(output_buffer_ref);
                s.spawn(move |_| {
                    let mut output_block = vec![0u8; o_width * b_height];

                    process_block::<O, C>(
                        &input_block,
                        radius,
                        percentile,
                        support,
                        inset_ref,
                        out_tile_size_y,
                        &mut output_block,
                    );

                    // Copy to output buffer
                    let mut output_lock = output_buf_clone.lock().unwrap();
                    for y in 0..b_height {
                        for x in 0..o_width {
                            let out_y = b_top + y;
                            let out_x = c + x;
                            if out_y < output_height && out_x < output_width {
                                output_lock[out_y * output_width + out_x] =
                                    output_block[y * o_width + x];
                            }
                        }
                    }
                });
            }
        });

        col += out_tile_size_x;
    }

    // Copy output buffer to output image
    let final_output = output_buffer.lock().unwrap();
    for y in 0..output_height {
        for x in 0..output_width {
            output.put_pixel(
                x as u32,
                y as u32,
                Luma([final_output[y * output_width + x]]),
            );
        }
    }
}

fn fast_isotropic_median_filter_simple<C: Primitive>(
    input: &Gray<C>,
    percentile: f32,
    output: &mut Gray<C>,
) {
    let radius = (input.width() - output.width()) / 2;

    if radius <= MAXIMUM_QUANTIZED_RADIUS {
        fast_isotropic_median_filter_simple_impl::<u8, _>(input, percentile, output);
    } else {
        fast_isotropic_median_filter_simple_impl::<u16, _>(input, percentile, output);
    }
}

// FFI to existing C++ implementation
pub mod ffi;
pub use ffi::median_filter_cpp_rs;
