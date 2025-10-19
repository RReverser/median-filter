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

use image::{GenericImage, GenericImageView, GrayImage, ImageBuffer, Luma, Primitive, SubImage};
use rayon;
use std::cmp::{max, min};
use std::ops::IndexMut;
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
const MAX_OUTPUT_TILE_COLS: usize = 248;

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
        pivot: &mut [Self],
        count: &mut [u16],
        cardinal_output: WriteViewGray<C>,
        col: u32,
    );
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
        pivot: &mut [u8],
        count: &mut [u16],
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
        pivot: &mut [u16],
        count: &mut [u16],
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
}

type Gray<C> = ImageBuffer<Luma<C>, Vec<C>>;
type ReadViewGray<'img, C> = SubImage<&'img Gray<C>>;
type WriteViewGray<'img, C> = SubImage<&'img mut Gray<C>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct PackedCoord(u16);

impl PackedCoord {
    fn new(x: u8, y: u8) -> Self {
        PackedCoord(u16::from_ne_bytes([x, y]))
    }

    fn xy(self) -> [u8; 2] {
        self.0.to_ne_bytes()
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
        .map(|(col, row, pixel)| (pixel[0], PackedCoord::new(col as u8, row as u8)))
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
        ordinal_output.put_pixel(
            col as u32,
            row as u32,
            Luma([O::cast_from_usize(i) >> O::ORDINAL_SHIFT]),
        );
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
) -> O {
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
                for neg_ind in (1..=O::PIVOT_STEP.cast_to_usize()).map(O::cast_from_usize) {
                    let i = pivot_val - neg_ind;
                    if value_in_range(omnigram[i.cast_to_usize()], col, row, threshold) {
                        count_val -= 1;
                        if count_val < rank {
                            println!(
                                "DEBUG: Downward - found solution at idx={}, count_val={}",
                                pivot_val - neg_ind,
                                count_val
                            );
                            return i;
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
                for ind in (0..O::PIVOT_STEP.cast_to_usize()).map(O::cast_from_usize) {
                    let i = pivot_val + ind;
                    if value_in_range(omnigram[i.cast_to_usize()], col, row, threshold) {
                        count_val += 1;
                        if count_val >= rank {
                            println!(
                                "DEBUG: Upward - found solution at idx={}, count_val={}",
                                i, count_val
                            );
                            return i;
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
) -> O {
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
    ordinal_input: &Gray<O>,
    radius: u32,
    inset: &[u8],
    pixels_left: &mut [O],
    pixels_right: &mut [O],
) {
    let kernel_width_ceil = (2 * radius + 16) & !15;

    let output_width = ordinal_input.width() - 2 * radius;
    let zeros = [O::ZERO; 256];

    // Process pixels in (kBlockSize x kBlockSize) blocks
    for row in (0..kernel_width_ceil).step_by(O::BLOCK_SIZE as usize) {
        let mut pl: O::BlockSized<&[O]> = Default::default();
        let mut pr: O::BlockSized<&[O]> = Default::default();

        // Sets up slices.
        for dy in 0..O::BLOCK_SIZE {
            if row + dy > 2 * radius {
                pl[dy as usize] = &zeros;
                pr[dy as usize] = &zeros;
            }
            let dr = (row + dy).abs_diff(radius);
            let inset_v = inset[dr as usize];
            pl[dy as usize] = &ordinal_input.as_raw()
                [usize::from(inset_v) + ((row + dy) * ordinal_input.width()) as usize - 1..];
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

// Done up to here

/// Public API: Apply fast isotropic median filter to a grayscale image
pub fn median_filter(img: &GrayImage, radius: u32) -> GrayImage {
    let radius = radius as i32;
    if radius < 1 || radius > MAXIMUM_FILTER_RADIUS {
        panic!("Radius must be in range [1..{}]", MAXIMUM_FILTER_RADIUS);
    }

    let (width, height) = img.dimensions();
    let output_width = width;
    let output_height = height;

    // Create padded input
    let input_width = width + 2 * radius as u32;
    let input_height = height + 2 * radius as u32;
    let mut input_padded = GrayImage::new(input_width, input_height);

    // Copy original image to center of padded image
    for y in 0..height {
        for x in 0..width {
            input_padded.put_pixel(x + radius as u32, y + radius as u32, *img.get_pixel(x, y));
        }
    }

    let mut output = GrayImage::new(output_width, output_height);

    fast_isotropic_median_filter_simple(&input_padded, 0.5, &mut output);

    output
}

fn solve_first_row<O: OrdinalType>(
    ordinal_input: &[O],
    input_width: usize,
    rank: i32,
    support: i32,
    omnigram: &[u16],
    inset: &[u8],
    ordinal_to_cardinal_lut: &[u8],
    pivot: &mut [O],
    count: &mut [u16],
    cardinal_output: &mut [u8],
    output_width: usize,
) {
    let radius = ((input_width - output_width) / 2) as i32;
    let threshold = threshold_for_radius(radius);
    let kernel_width_ceil = ((2 * radius + 16) & !15) as usize;

    // Solve first pixel
    if O::ORDINAL_SHIFT > 0 {
        // u8 path
        let ordinal_u8: Vec<u8> = ordinal_input.iter().map(|x| x.to_usize() as u8).collect();
        let mut pivot_u8 = vec![0u8; output_width];
        solve_first_pixel_u8(
            &ordinal_u8,
            input_width,
            input_width,
            rank,
            support,
            omnigram,
            inset,
            ordinal_to_cardinal_lut,
            &mut pivot_u8,
            count,
            cardinal_output,
            output_width,
            0,
        );
        pivot[0] = O::from_usize(pivot_u8[0] as usize);
    } else {
        // u16 path
        let ordinal_u16: Vec<u16> = ordinal_input.iter().map(|x| x.to_usize() as u16).collect();
        let mut pivot_u16 = vec![0u16; output_width];
        solve_first_pixel_u16(
            &ordinal_u16,
            input_width,
            input_width,
            rank,
            support,
            omnigram,
            inset,
            ordinal_to_cardinal_lut,
            &mut pivot_u16,
            count,
            cardinal_output,
            output_width,
            0,
        );
        pivot[0] = O::from_usize(pivot_u16[0] as usize);
    }

    let mut pivot_val = pivot[0];
    let mut count_val = count[0];

    // Transpose first rows for efficient stepping
    let mut pixels_left = vec![O::default(); output_width * kernel_width_ceil];
    let mut pixels_right = vec![O::default(); output_width * kernel_width_ceil];

    transpose_first_rows(
        ordinal_input,
        input_width,
        radius,
        inset,
        &mut pixels_left,
        &mut pixels_right,
        output_width,
    );

    // Walk across the row
    for col in 1..output_width {
        let pixels_left_offset = col * kernel_width_ceil;
        let pixels_right_offset = col * kernel_width_ceil;

        for row in 0..=2 * radius as usize {
            if pixels_left[pixels_left_offset + row].to_usize() < pivot_val.to_usize() {
                count_val = count_val.saturating_sub(1);
            }
            if pixels_right[pixels_right_offset + row].to_usize() < pivot_val.to_usize() {
                count_val += 1;
            }
        }

        pivot[col] = pivot_val;
        count[col] = count_val;

        let ordinal_output = search_up_down(
            col as i32 + radius,
            radius,
            threshold,
            rank,
            omnigram,
            &mut pivot[col],
            &mut count[col],
        );

        pivot_val = pivot[col];
        count_val = count[col];
        cardinal_output[col] = ordinal_to_cardinal_lut[ordinal_output as usize];
    }
}

fn fast_isotropic_median_filter_ordinal<O: OrdinalType>(
    ordinal_input: &[O],
    input_width: usize,
    input_height: usize,
    percentile: f32,
    support: i32,
    inset: &[u8],
    ordinal_to_cardinal_lut: &[u8],
    omnigram: &[u16],
    first_row_offsets: bool,
    last_row_offsets: bool,
    offsets: &mut [PixelOffset],
    cardinal_output: &mut [u8],
    output_width: usize,
    output_height: usize,
) {
    let radius = ((input_width - output_width) / 2) as i32;

    assert_eq!(input_width - output_width, input_height - output_height);
    assert!(input_width > output_width);
    assert!(input_height > output_height);
    assert_eq!((input_width - output_width) % 2, 0);
    assert_eq!((input_height - output_height) % 2, 0);
    assert!(percentile >= 0.0 && percentile <= 1.0);
    assert!(output_width <= MAX_OUTPUT_TILE_COLS);

    let rank = (percentile * (support - 1) as f32 + 1.5) as i32;

    let mut pivot = vec![O::default(); MAX_OUTPUT_TILE_COLS];
    let mut count = vec![0u16; MAX_OUTPUT_TILE_COLS];

    let threshold = threshold_for_radius(radius);

    // Handle first row
    if first_row_offsets {
        // Use forwarded solutions from previous tile
        for col in 0..output_width {
            let offset_x = offsets[col].dx as i32;
            let offset_y = offsets[col].dy as i32;

            let coord_x = (col as i32 + radius + offset_x) as usize;
            let coord_y = (radius + offset_y) as usize;
            let mut piv =
                ordinal_input[coord_y * input_width + coord_x].to_usize() << O::ORDINAL_SHIFT;
            let mut ct = rank - 1;

            if O::ORDINAL_SHIFT > 0 {
                // 8-bit ordinal
                pivot[col] = O::from_usize(piv >> O::ORDINAL_SHIFT);

                // Search omnigram to find exact match
                let target_x = col as i32 + radius + offset_x;
                let target_y = radius + offset_y;
                let target_xy = ((target_y as u16) << 8) | (target_x as u16);

                let mut found = false;
                for ind in 0..(1 << O::ORDINAL_SHIFT) {
                    let coords_xy = omnigram[piv + ind];
                    if coords_xy == target_xy {
                        cardinal_output[col] = ordinal_to_cardinal_lut[piv + ind];
                        found = true;
                        break;
                    }
                    let coords_x = (coords_xy & 0xFF) as i32;
                    let coords_y = (coords_xy >> 8) as i32;
                    let dx = coords_x - (col as i32 + radius);
                    let dy = coords_y - radius;
                    if dx * dx + dy * dy <= threshold {
                        ct -= 1;
                    }
                    assert!(ct >= 0);
                }
                assert!(found);
                count[col] = ct as u16;
            } else {
                // 16-bit ordinal
                cardinal_output[col] = ordinal_to_cardinal_lut[piv];

                // Align to 64-element boundary
                if piv < 0x8000 {
                    while (piv & 63) != 0 {
                        let hval = omnigram[piv];
                        piv += 1;
                        let dx = (hval & 0xFF) as i32 - col as i32 - radius;
                        let dy = (hval >> 8) as i32 - radius;
                        if dx * dx + dy * dy <= threshold {
                            ct += 1;
                        }
                    }
                } else {
                    while (piv & 63) != 0 {
                        piv -= 1;
                        let hval = omnigram[piv];
                        let dx = (hval & 0xFF) as i32 - col as i32 - radius;
                        let dy = (hval >> 8) as i32 - radius;
                        if dx * dx + dy * dy <= threshold {
                            ct -= 1;
                        }
                    }
                }
                pivot[col] = O::from_usize(piv);
                count[col] = ct as u16;
            }
        }
    } else {
        solve_first_row(
            ordinal_input,
            input_width,
            rank,
            support,
            omnigram,
            inset,
            ordinal_to_cardinal_lut,
            &mut pivot,
            &mut count,
            cardinal_output,
            output_width,
        );
    }

    // Process remaining rows
    for row in 1..output_height {
        update_counts(
            ordinal_input,
            input_width,
            radius,
            row,
            inset,
            &pivot,
            &mut count,
            output_width,
        );

        let encode = last_row_offsets && row == output_height - 1;

        if encode {
            // Temporarily store ordinal values in last_row_offsets
            for col in 0..output_width {
                let ordinal_output = search_up_down(
                    col as i32 + radius,
                    row as i32 + radius,
                    threshold,
                    rank,
                    omnigram,
                    &mut pivot[col],
                    &mut count[col],
                );

                // Store as bytes in PixelOffset
                let bytes = ordinal_output.to_le_bytes();
                if last_row_offsets {
                    offsets[col].dx = bytes[0] as i8;
                    offsets[col].dy = bytes[1] as i8;
                }
            }
        } else {
            for col in 0..output_width {
                let ordinal_output = search_up_down(
                    col as i32 + radius,
                    row as i32 + radius,
                    threshold,
                    rank,
                    omnigram,
                    &mut pivot[col],
                    &mut count[col],
                );
                cardinal_output[row * output_width + col] =
                    ordinal_to_cardinal_lut[ordinal_output as usize];
            }
        }
    }

    // Convert stored ordinal values to offsets
    if last_row_offsets {
        for col in 0..output_width {
            // Reconstruct ordinal value from bytes
            let ordv = ((offsets[col].dy as u8 as u16) << 8) | (offsets[col].dx as u8 as u16);
            let hv = omnigram[ordv as usize];
            let x = (hv & 0xFF) as i32;
            let y = (hv >> 8) as i32;

            let offset_x = x - (col as i32 + radius);
            let offset_y = y - (output_height as i32 - 1 + radius);

            offsets[col].dx = offset_x as i8;
            offsets[col].dy = offset_y as i8;
        }
    }
}

fn process_block<O: OrdinalType>(
    input_block: &[u8],
    input_block_width: usize,
    input_block_height: usize,
    radius: u32,
    percentile: f32,
    support: i32,
    inset: &[u8],
    out_tile_size_y: usize,
    output_block: &mut [u8],
    output_block_width: usize,
    output_block_height: usize,
) {
    let in_tile_size_x = input_block_width;

    // Check if padding is needed
    let needs_padding = output_block_width % O::TILE_WIDTH_ALIGNMENT != 0;

    let (actual_input_block, actual_output_block_width, actual_input_width) = if needs_padding {
        let pad = O::TILE_WIDTH_ALIGNMENT - (output_block_width % O::TILE_WIDTH_ALIGNMENT);
        let mut padded_input = vec![0u8; (input_block_width + pad) * input_block_height];
        for y in 0..input_block_height {
            for x in 0..input_block_width {
                padded_input[y * (input_block_width + pad) + x] =
                    input_block[y * input_block_width + x];
            }
        }
        (
            padded_input,
            output_block_width + pad,
            input_block_width + pad,
        )
    } else {
        (input_block.to_vec(), output_block_width, input_block_width)
    };

    let mut padded_output = vec![0u8; actual_output_block_width * output_block_height];
    let mut pixel_offsets = vec![PixelOffset { dx: 0, dy: 0 }; actual_input_width];

    // Step down the column of tiles
    let mut row = 0;
    while row < output_block_height {
        let out_tile_height = min(row + out_tile_size_y, output_block_height) - row;
        let in_tile_height = out_tile_height + 2 * radius as usize;

        // Extract input tile
        let mut input_tile = vec![0u8; actual_input_width * in_tile_height];
        for y in 0..in_tile_height {
            let src_y = row + y;
            if src_y < input_block_height {
                for x in 0..actual_input_width {
                    input_tile[y * actual_input_width + x] =
                        actual_input_block[src_y * actual_input_width + x];
                }
            }
        }

        // Ordinal transform
        let tile_size = actual_input_width * in_tile_height;
        let mut input_ordinal = vec![O::default(); tile_size];
        let mut ordinal_to_cardinal_lut = vec![0u8; tile_size];
        let mut sorted_coords_buffer = vec![0u16; tile_size + 2 * HIST_PAD + 16];

        // Align omnigram to 32 bytes
        let base_offset = HIST_PAD;
        let alignment_offset = (32 - ((base_offset * 2) % 32)) / 2;
        let omnigram_start = base_offset + alignment_offset;

        ordinal_transform_simple(
            &input_tile,
            actual_input_width,
            in_tile_height,
            &mut input_ordinal,
            &mut ordinal_to_cardinal_lut,
            &mut sorted_coords_buffer[omnigram_start..omnigram_start + tile_size],
        );

        let omnigram = &sorted_coords_buffer[omnigram_start..omnigram_start + tile_size];

        // Extract output tile buffer
        let mut output_tile = vec![0u8; actual_output_block_width * out_tile_height];

        if FEED_FORWARD {
            fast_isotropic_median_filter_ordinal::<O>(
                &input_ordinal,
                actual_input_width,
                in_tile_height,
                percentile,
                support,
                inset,
                &ordinal_to_cardinal_lut,
                omnigram,
                row > 0,
                row + out_tile_size_y < output_block_height,
                &mut pixel_offsets,
                &mut output_tile,
                actual_output_block_width,
                out_tile_height,
            );
        } else {
            fast_isotropic_median_filter_ordinal::<O>(
                &input_ordinal,
                actual_input_width,
                in_tile_height,
                percentile,
                support,
                inset,
                &ordinal_to_cardinal_lut,
                omnigram,
                false,
                false,
                &mut pixel_offsets,
                &mut output_tile,
                actual_output_block_width,
                out_tile_height,
            );
        }

        // Copy output tile to padded output
        for y in 0..out_tile_height {
            for x in 0..actual_output_block_width {
                let out_y = row + y;
                if out_y < output_block_height {
                    padded_output[out_y * actual_output_block_width + x] =
                        output_tile[y * actual_output_block_width + x];
                }
            }
        }

        row += out_tile_size_y;
        if FEED_FORWARD && row < output_block_height {
            row -= 1; // Overlap one row
        }
    }

    // Copy from padded output back to actual output (removing padding)
    if needs_padding {
        for y in 0..output_block_height {
            for x in 0..output_block_width {
                output_block[y * output_block_width + x] =
                    padded_output[y * actual_output_block_width + x];
            }
        }
    } else {
        output_block.copy_from_slice(&padded_output);
    }
}

fn fast_isotropic_median_filter_simple_impl<O: OrdinalType>(
    input: &GrayImage,
    percentile: f32,
    output: &mut GrayImage,
) {
    let input_width = input.width() as usize;
    let input_height = input.height() as usize;
    let output_width = output.width() as usize;
    let output_height = output.height() as usize;
    let radius = ((input_width - output_width) / 2) as i32;
    let square_support = (2 * radius + 1) * (2 * radius + 1);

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
        let chord = ((threshold - rad * rad) as f32).sqrt() as i32;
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

    out_tile_size_x =
        min(out_tile_size_x, 256 - 2 * radius as usize) & !(O::TILE_WIDTH_ALIGNMENT - 1);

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

                    process_block::<O>(
                        &input_block,
                        in_width,
                        in_height,
                        radius,
                        percentile,
                        support,
                        inset_ref,
                        out_tile_size_y,
                        &mut output_block,
                        o_width,
                        b_height,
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

fn fast_isotropic_median_filter_simple<O: OrdinalType>(
    input: &GrayImage,
    percentile: f32,
    output: &mut GrayImage,
) {
    let input_width = input.width() as i32;
    let output_width = output.width() as i32;
    let radius = (input_width - output_width) / 2;

    if radius <= MAXIMUM_QUANTIZED_RADIUS {
        fast_isotropic_median_filter_simple_impl::<u8>(input, percentile, output);
    } else {
        fast_isotropic_median_filter_simple_impl::<u16>(input, percentile, output);
    }
}

// FFI to existing C++ implementation
pub mod ffi;
pub use ffi::median_filter_cpp_rs;
use std::fmt::Display;
use std::ops::{AddAssign, Index, Shl, Shr, SubAssign};
