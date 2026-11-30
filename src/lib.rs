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

//! The fast isotropic median filter is built on several techniques working
//! together. First, tiles of the input 16-bit image are reversibly transformed
//! to an "ordinal" space where each pixel value is unique. A lookup table is
//! created which specifies where each ordinal value can be found within the
//! tile. From this, the binary histogram of each circular window within the tile
//! can be dynamically computed. After the solution is computed for a given
//! output pixel, the circular window is "slid" down one pixel, and the histogram
//! search direction and distance updated. (For instance, suppose the value 'p'
//! is 50th of 99 values in a circular window. When we slide the window down one
//! pixel we might find that 'p' is now 45th of the 99 values in the new window,
//! so we must search the histogram upward to find 5 more values.) This window-
//! sliding and updating can be processed efficiently for several adjacent
//! columns at once. Finally, the ordinal transform is reversed to produce the
//! final output for that tile.

#![warn(
    trivial_casts,
    trivial_numeric_casts,
    clippy::pedantic,
    clippy::nursery,
    unused_qualifications
)]
#![expect(
    clippy::needless_pass_by_value, // ndarray views are already ref-like
    clippy::expl_impl_clone_on_copy, // triggers inside Soars derived code
)]

/// FFI to the existing C++ implementation
#[cfg(feature = "test")]
pub mod ffi;

use arrayvec::ArrayVec;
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
use std::iter::{once, zip};
use std::ops::{AddAssign, SubAssign};
use voracious_radix_sort::{SortKey, famished_sort_by_key};
use wide::{i16x16, u8x32, u32x8};

#[expect(clippy::cast_possible_truncation)]
const fn count_ones(x: u64) -> u16 {
    x.count_ones() as u16
}

/// Returns the bit position of the one-based `n`th set bit in `mask`.
// TODO: use https://crates.io/crates/has_fast_pdep to skip on AMD.
#[cfg(target_feature = "bmi2")]
#[expect(clippy::cast_possible_truncation)]
fn nth_bit_pos_pdep(mask: u64, n: u16) -> u16 {
    unsafe { std::arch::x86_64::_pdep_u64(1 << (n - 1), mask) }.trailing_zeros() as u16
}

/// Returns the bit position of the one-based `n`th set bit in `mask`.
// TODO: replace with better polyfill, look at https://github.com/zwegner/zp7.
#[cfg(not(target_feature = "bmi2"))]
fn nth_bit_pos_pdep(mask: u64, n: u16) -> u16 {
    let mut count = n;
    for i in 0..64 {
        count -= ((mask >> i) & 1) as u16;
        if count == 0 {
            return i;
        }
    }
    0
}

/// Stores the radius-derived geometry shared by all filter tiles.
struct CircularKernel {
    radius: usize,
    /// Squared-distance cutoff used to include pixels in the support.
    threshold: usize,
    /// Number of pixels included in one circular window.
    support: usize,
    /// Horizontal offsets that trim each row of the bounding square, top to
    /// bottom, to the circular support.
    insets: ArrayVec<u8, { 2 * Self::MAXIMUM_RADIUS + 1 }>,
}

impl CircularKernel {
    /// Maximum radius supported by the inset array.
    const MAXIMUM_RADIUS: usize = 100;

    /// Returns the distance between the window's outermost coordinates.
    const fn diameter(&self) -> usize {
        2 * self.radius
    }

    /// Builds circular support geometry for `radius`.
    ///
    /// Computes the distance threshold, per-row insets, and total support count.
    fn new(radius: usize) -> Self {
        debug_assert!(radius <= Self::MAXIMUM_RADIUS);
        let threshold = Self::threshold_for_radius(radius);
        let window_width = 2 * radius + 1;

        // Trims each row of the bounding square to a circular shape.
        let insets: ArrayVec<_, _> = (0..window_width)
            .map(|row| {
                let half_chord = (threshold - row.abs_diff(radius).pow(2)).isqrt();
                #[expect(clippy::cast_possible_truncation)]
                {
                    (radius - half_chord) as u8
                }
            })
            .collect();

        // The kernel shouldn't be a perfect square!
        debug_assert!(insets.first().is_some_and(|&inset| inset > 0));

        let support = insets
            .iter()
            .map(|&inset| window_width - 2 * usize::from(inset))
            .sum();

        Self {
            radius,
            threshold,
            support,
            insets,
        }
    }

    /// Iterates over each row's inclusive horizontal span through the circle.
    ///
    /// Each item contains the row index and the first and last included columns.
    fn row_spans(&self) -> impl Iterator<Item = (usize, std::ops::RangeInclusive<usize>)> + '_ {
        let diameter = self.diameter();
        self.insets.iter().enumerate().map(move |(row, &inset)| {
            let inset = usize::from(inset);
            (row, inset..=diameter - inset)
        })
    }

    /// Creates the circular window centered on an output pixel in the tile.
    fn region_at_output(&self, col: usize, row: usize) -> CircularRegion<'_> {
        CircularRegion {
            kernel: self,
            center: PackedCoord::new(col + self.radius, row + self.radius),
        }
    }

    /// Computes the squared-distance threshold for a circular kernel `radius`.
    ///
    /// The threshold determines inclusion in the circular window. A pixel at
    /// offset `(dx, dy)` is included when `dx * dx + dy * dy <= threshold`.
    /// Radius 1 is special-cased to avoid a square window shape.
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
}

/// Stores a tile-local x/y coordinate in two bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Zeroable)]
#[repr(transparent)]
struct PackedCoord(u16);

impl PackedCoord {
    /// Packs byte-sized tile coordinates into one `u16`.
    #[expect(clippy::cast_possible_truncation)]
    fn new(x: usize, y: usize) -> Self {
        Self(u16::from_ne_bytes([x, y].map(|v| {
            debug_assert!(u8::try_from(v).is_ok(), "coordinate out of range");
            v as u8
        })))
    }

    /// Returns the packed coordinate as `[x, y]` bytes.
    const fn xy(self) -> [u8; 2] {
        self.0.to_ne_bytes()
    }

    /// Returns the signed offset from this coordinate to `target`.
    const fn offset_to(self, target: Self) -> PixelOffset {
        let [center_x, center_y] = self.xy();
        let [target_x, target_y] = target.xy();
        PixelOffset {
            dx: target_x.cast_signed().wrapping_sub_unsigned(center_x),
            dy: target_y.cast_signed().wrapping_sub_unsigned(center_y),
        }
    }
}

/// Stores the source-pixel offset forwarded between vertically adjacent tiles.
#[derive(Clone, Copy, Debug)]
struct PixelOffset {
    dx: i8,
    dy: i8,
}

impl PixelOffset {
    /// Applies this offset to a tile-local center coordinate.
    fn apply_to(self, center: PackedCoord) -> PackedCoord {
        let [center_x, center_y] = center.xy().map(usize::from);
        PackedCoord::new(
            center_x.wrapping_add_signed(isize::from(self.dx)),
            center_y.wrapping_add_signed(isize::from(self.dy)),
        )
    }
}

/// A circular kernel translated to one tile-local output position.
#[derive(Clone, Copy)]
struct CircularRegion<'a> {
    /// Kernel geometry defining the region's shape.
    kernel: &'a CircularKernel,
    /// Tile-local center of the output window.
    center: PackedCoord,
}

impl<'a> CircularRegion<'a> {
    /// Iterates over the region's rows and their inclusive tile-coordinate spans.
    fn row_spans(self) -> impl Iterator<Item = (usize, std::ops::RangeInclusive<usize>)> + 'a {
        let [center_col, center_row] = self.center.xy().map(usize::from);
        let origin_col = center_col - self.kernel.radius;
        let origin_row = center_row - self.kernel.radius;

        self.kernel.row_spans().map(move |(row, span)| {
            (
                origin_row + row,
                origin_col + *span.start()..=origin_col + *span.end(),
            )
        })
    }

    /// Converts a center-relative offset to a tile-local coordinate.
    fn coordinate_at_offset(self, offset: PixelOffset) -> PackedCoord {
        offset.apply_to(self.center)
    }

    /// Converts a tile-local source coordinate to a center-relative offset.
    const fn offset_to(self, source: PackedCoord) -> PixelOffset {
        self.center.offset_to(source)
    }
}

/// Associates a cardinal pixel value with its source coordinate.
#[derive(Debug, Clone, Copy, Zeroable, PartialEq, Eq, PartialOrd, Ord)]
#[repr(C, align(4))]
struct OmnigramItem<C> {
    pixel: C,
    coord: PackedCoord,
}

unsafe impl<C: OrdinalType> Pod for OmnigramItem<C> {}

/// Defines the fixed layout shared by ordinal item blocks and pivot searches.
struct OrdinalBlockLayout;

impl OrdinalBlockLayout {
    /// Number of ordinal values stored in each block.
    const ORDINALS_PER_BLOCK: u16 = 64;
}

/// Stores one SIMD-sized range of ordinal items.
#[derive(Clone, Copy, Zeroable)]
#[repr(C, align(256))]
struct OmnigramItemBlock<C>([OmnigramItem<C>; OrdinalBlockLayout::ORDINALS_PER_BLOCK as usize]);

unsafe impl<C: OrdinalType> Pod for OmnigramItemBlock<C> {}

impl<C: OrdinalType> OmnigramItemBlock<C> {
    /// Returns a bitmask of items inside the circular window centered at `(col, row)`.
    ///
    /// Bit `i` is set when item `i` lies within the squared-distance `threshold`.
    #[expect(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    fn cmp(&self, region: CircularRegion<'_>) -> u64 {
        let arr = self.0.map(|item| item.coord.xy().map(i16::from));
        let arr: [i16x16; (OrdinalBlockLayout::ORDINALS_PER_BLOCK as usize * 2) / 16] =
            bytemuck::must_cast(arr);

        let [col, row] = region.center.xy().map(u32::from);
        let center = u32x8::splat((row << 16) | col);
        let center: i16x16 = bytemuck::must_cast(center);

        let diffs = arr.map(|vec| vec - center);
        let dist_sqs = diffs.map(|vec| vec.dot(vec));
        let dist_sqs: [i32; OrdinalBlockLayout::ORDINALS_PER_BLOCK as usize] =
            bytemuck::must_cast(dist_sqs);

        // SIMD has greater-than but not less-than, so we do greater-then in
        // the vector here and bulk-invert all bits below.
        let threshold = region.kernel.threshold as i32;
        !Self::bitmask(dist_sqs.map(|dist_sq| dist_sq > threshold))
    }

    /// Returns the position of the item located at `target`, if any.
    #[expect(clippy::cast_possible_truncation)]
    fn position(&self, target: PackedCoord) -> Option<u16> {
        let matches = Self::bitmask(self.0.map(|item| item.coord == target));
        (matches != 0).then(|| matches.trailing_zeros() as u16)
    }

    /// Packs per-item flags into a bitmask with bit `i` set when `flags[i]` is.
    fn bitmask(flags: [bool; OrdinalBlockLayout::ORDINALS_PER_BLOCK as usize]) -> u64 {
        // This weird-looking pattern is to trigger autovectorized simd
        // comparison which produces -1 for true and 0 for false.
        // If we just did i8::from(bool), then extra instruction would
        // be generated to convert -1 / 0xFF to 1.
        let flags = flags.map(|flag| -i8::from(flag));

        // As far as I can tell, there's no autovectorization support for
        // movemasks, so we'll have to do some manual SIMD here.
        let flags: [u8x32; OrdinalBlockLayout::ORDINALS_PER_BLOCK as usize / 32] =
            bytemuck::must_cast(flags);
        bytemuck::must_cast(flags.map(u8x32::to_bitmask))
    }
}

/// Stores cardinal pixels in sorted ordinal blocks with inverse coordinates.
#[derive(TransparentWrapper)]
#[repr(transparent)]
struct Omnigram<C>([OmnigramItemBlock<C>]);

impl<C: OrdinalType> Omnigram<C> {
    /// Views the block storage as a contiguous slice of ordinal items.
    const fn flat(&self) -> &[OmnigramItem<C>] {
        bytemuck::must_cast_slice(&self.0)
    }

    /// Splits the ordinal blocks at `block_index`.
    const fn split_at(
        &self,
        block_index: usize,
    ) -> (&[OmnigramItemBlock<C>], &[OmnigramItemBlock<C>]) {
        self.0.split_at(block_index)
    }

    /// Returns the circular-window membership mask for one ordinal block.
    fn compare_block(&self, block_index: usize, region: CircularRegion<'_>) -> u64 {
        self.0[block_index].cmp(region)
    }

    /// Maps an encoded ordinal back to its cardinal pixel value.
    fn pixel<O: OrdinalType>(&self, ordinal: O) -> C {
        self.flat()[ordinal.cast_to_usize()].pixel
    }

    /// Returns the source coordinate associated with an exact ordinal.
    fn coord(&self, ordinal: u16) -> PackedCoord {
        self.flat()[usize::from(ordinal)].coord
    }

    /// Finds `target` in the ordinal blocks starting at `ordinal`'s block.
    ///
    /// `ordinal` is expected to be block-aligned. Returns the exact ordinal
    /// and its containing block if that coordinate appears in the remaining
    /// blocks.
    fn locate_coord_from(
        &self,
        ordinal: u16,
        target: PackedCoord,
    ) -> Option<(u16, &OmnigramItemBlock<C>)> {
        let (_, blocks) = self.split_at(usize::from(
            ordinal / OrdinalBlockLayout::ORDINALS_PER_BLOCK,
        ));
        let block_starts =
            (ordinal..=u16::MAX).step_by(OrdinalBlockLayout::ORDINALS_PER_BLOCK.into());

        zip(block_starts, blocks)
            .find_map(|(block_start, block)| Some((block_start + block.position(target)?, block)))
    }
}

impl<C: OrdinalType> Omnigram<C> {
    /// Builds an ordinal image and inverse lookup from a cardinal tile.
    ///
    /// Equal-valued pixels are ranked in raster order. Any order would give
    /// the same median within one tile, but a solution forwarded to the next
    /// tile must keep its rank there, so overlapping tiles have to agree on
    /// the relative order of the pixels they share.
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
    fn transform<O: OrdinalType>(
        cardinal_input: ReadViewGray<C>,
        mut ordinal_output: WriteViewGray<O>,
    ) -> Box<Self> {
        debug_assert_eq!(cardinal_input.dim(), ordinal_output.dim());

        let mut output = bytemuck::allocation::zeroed_slice_box(
            cardinal_input
                .len()
                .div_ceil(OrdinalBlockLayout::ORDINALS_PER_BLOCK.into()),
        );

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

        // The sort must be stable to keep equal pixels in raster order.
        famished_sort_by_key(tuples, |item| item.pixel);

        debug_assert!(tuples.len() <= usize::from(u16::MAX) + 1);

        for (item, i) in tuples.iter().zip(0..=u16::MAX) {
            let [col, row] = item.coord.xy().map(usize::from);
            ordinal_output[[row, col]] = O::cast_from_u16(i);
        }

        Self::wrap_box(output)
    }
}

/// Tracks an ordinal threshold and the number of window values below it.
#[derive(Default, Debug, Clone, Copy, Soars)]
struct Pivot<O: OrdinalType> {
    /// Ordinal threshold that approximates the window's ranked value.
    value: O,
    /// Number of window values strictly below `value`.
    count: u16,
}

/// Selects a traversal direction for searching the compound histogram.
///
/// The `FindRank()` implementation is templated by this direction.
#[derive(Clone, Copy, Debug, PartialEq)]
enum SearchDirection {
    Upward,
    Downward,
}

impl<O: OrdinalType> PivotRefMut<'_, O> {
    /// Moves the pivot toward `rank` and returns the matching ordinal value.
    ///
    /// Searches whole blocks in the required direction, updating the cached
    /// aligned pivot and count when it finds the block containing the result.
    #[tracing::instrument(level = "debug", skip_all, fields(O = type_name::<O>()))]
    fn search_up_down<C: OrdinalType>(
        self,
        region: CircularRegion<'_>,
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

        debug_assert!(pivot_val.is_multiple_of(OrdinalBlockLayout::ORDINALS_PER_BLOCK));

        let (lo, hi) = omnigram.split_at(usize::from(
            pivot_val / OrdinalBlockLayout::ORDINALS_PER_BLOCK,
        ));

        match direction {
            SearchDirection::Downward => {
                for chunk in lo.iter().rev() {
                    let cmp = chunk.cmp(region);

                    let cmp_count = count_ones(cmp);

                    if cmp_count > count_val - rank {
                        // The solution is in this chunk, store the aligned pivot and iterate through elements.

                        *self.value = O::cast_from_u16(pivot_val);
                        *self.count = count_val;

                        return pivot_val
                            - (nth_bit_pos_pdep(cmp.reverse_bits(), count_val - rank + 1) + 1);
                    }

                    pivot_val -= OrdinalBlockLayout::ORDINALS_PER_BLOCK;
                    count_val -= cmp_count;
                }
            }
            SearchDirection::Upward => {
                for chunk in hi {
                    let cmp = chunk.cmp(region);

                    let cmp_count = count_ones(cmp);

                    if cmp_count >= rank - count_val {
                        // The solution is in this chunk, store the aligned pivot and iterate through elements.

                        *self.value = O::cast_from_u16(pivot_val);
                        *self.count = count_val;

                        return pivot_val + nth_bit_pos_pdep(cmp, rank - count_val);
                    }

                    pivot_val += OrdinalBlockLayout::ORDINALS_PER_BLOCK;
                    count_val += cmp_count;
                }
            }
        }

        pivot_val
    }
}

impl<O: OrdinalType> Pivot<O> {
    /// Updates below-pivot counts while circular windows advance one row.
    ///
    /// Adds entering pixels and removes leaving pixels for each output column.
    ///
    /// `ordinal_input` starts at the top row of the windows being left.
    #[tracing::instrument(level = "debug", skip_all, fields(O = type_name::<O>()))]
    fn update_counts(
        ordinal_input: ReadViewGray<O>,
        kernel: &CircularKernel,
        pivot: &mut Soa<Self>,
    ) {
        let pivot_len = pivot.len();
        let pivot = pivot.slices_mut();

        // The circle is symmetric, so its row spans double as column spans.
        for (columns, (_, span)) in ordinal_input
            .axis_windows(Axis(1), pivot_len)
            .into_iter()
            .zip(kernel.row_spans())
        {
            let leaving = columns.row(*span.start()).to_slice().unwrap();
            let entering = columns.row(*span.end() + 1).to_slice().unwrap();

            // Note: avoiding Soa's iter_mut because it doesn't get optimised well by LLVM.
            // Iterating over native slices works 15-18% better.
            for (count, value, leaving, entering) in
                izip!(&mut *pivot.count, &*pivot.value, leaving, entering)
            {
                *count = count
                    .wrapping_add_signed(i16::from(entering < value) - i16::from(leaving < value));
            }
        }
    }
}

/// Defines storage conversions and window operations for ordinal encodings.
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
    + SortKey
{
    /// Required output-width multiple for this ordinal encoding.
    const BLOCK_SIZE: usize;

    /// Number of low-order bits discarded by this ordinal encoding.
    const ORDINAL_SHIFT: usize = 0;

    /// Converts an exact 16-bit ordinal to this encoding.
    fn cast_from_u16(value: u16) -> Self;

    /// Converts this encoded ordinal to its exact 16-bit scale.
    fn cast_to_u16(self) -> u16;

    /// Converts this encoded ordinal to an index into the `Omnigram`.
    fn cast_to_usize(self) -> usize {
        usize::from(self.cast_to_u16())
    }

    /// Finds the first window's ranked value and initializes its pivot state.
    ///
    /// Places the exact cardinal solution in `cardinal_output(0, 0)` and the
    /// quantized pivot and count values in `pivot` and `count`.
    fn solve_first_pixel<C: OrdinalType>(
        ordinal_input: ReadViewGray<Self>,
        rank: u16,
        omnigram: &Omnigram<C>,
        region: CircularRegion<'_>,
    ) -> (u16, Pivot<Self>);

    /// Incorporates solutions forwarded from the previous tile per column.
    ///
    /// Reconstructs each exact solution and aligns its pivot and count state.
    fn incorporate_forwarded_solutions<C: OrdinalType>(
        omnigram: &Omnigram<C>,
        region: CircularRegion<'_>,
        target: PackedCoord,
        piv: Self,
        ct: &mut u16,
    ) -> (/* solution */ u16, /* pivot */ Self);

    /// Selects the output tile height for a tile width and kernel radius.
    ///
    /// Quantized `u8` ordinal tiles are limited to 16,384 input pixels.
    fn out_tile_size_y(x: usize, _kernel: &CircularKernel) -> usize {
        x
    }
}

impl OrdinalType for u8 {
    const BLOCK_SIZE: usize = 16;
    const ORDINAL_SHIFT: usize = 6;

    /// Encodes a 16-bit ordinal at the 64-value quantization granularity.
    #[expect(clippy::cast_possible_truncation)]
    fn cast_from_u16(mut value: u16) -> Self {
        value >>= Self::ORDINAL_SHIFT;
        if cfg!(debug_assertions) {
            value
                .try_into()
                .map_err(|_| value)
                .expect("value out of range")
        } else {
            value as Self
        }
    }

    /// Expands the quantized ordinal to its aligned 16-bit value.
    fn cast_to_u16(self) -> u16 {
        u16::from(self) << Self::ORDINAL_SHIFT
    }

    /// Finds the first window's ranked value and initializes its pivot state.
    ///
    /// Returns the exact ordinal with the quantized pivot and below-pivot count.
    #[tracing::instrument(level = "debug", skip_all, fields(Self = type_name::<Self>()))]
    fn solve_first_pixel<C: OrdinalType>(
        ordinal_input: ReadViewGray<Self>,
        rank: u16,
        omnigram: &Omnigram<C>,
        region: CircularRegion<'_>,
    ) -> (u16, Pivot<Self>) {
        // Makes a histogram of the top left circular ROI.
        let mut hist = [0u16; 256];
        for (y, span) in region.row_spans() {
            let row = ordinal_input.row(y);

            for &value in row.slice_move(s![span]) {
                hist[usize::from(value)] += 1;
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
        // debug_assert_eq!(threshold, unsafe {
        //     ffi::threshold_for_radius(radius.to_i32().unwrap())
        //         .to_usize()
        //         .unwrap()
        // });

        let ordinal_output = PivotRefMut {
            value: &mut pivot.value,
            count: &mut pivot.count,
        }
        .search_up_down(region, rank, omnigram);

        (ordinal_output, pivot)
    }

    /// Resolves a forwarded quantized solution against its source coordinate.
    ///
    /// Returns the exact ordinal and the corrected quantized pivot count.
    #[tracing::instrument(level = "debug", skip_all, fields(Self = type_name::<Self>()))]
    fn incorporate_forwarded_solutions<C: OrdinalType>(
        omnigram: &Omnigram<C>,
        region: CircularRegion<'_>,
        target: PackedCoord,
        piv: Self,
        ct: &mut u16,
    ) -> (/* solution */ u16, /* pivot */ Self) {
        let solution = piv;
        let piv = piv.cast_to_u16();

        // The pivot is approximate. We need to search the omnigram
        // to find a match for the exact coordinate, which will tell us the exact
        // pivot value. The exact value is somewhere in [piv .. piv + 63]. As
        // we search, we keep track of the number of non-solution pixels that
        // are within the circular window, and decrement the count for the
        // original quantized pivot to match.
        debug_assert!(piv.is_multiple_of(OrdinalBlockLayout::ORDINALS_PER_BLOCK));

        let (ordinal, block) = omnigram
            .locate_coord_from(piv, target)
            .unwrap_or_else(|| unreachable!());
        let ordinal_in_block = ordinal % OrdinalBlockLayout::ORDINALS_PER_BLOCK;
        *ct -= count_ones(block.cmp(region) & !(u64::MAX << ordinal_in_block));
        (ordinal, solution)
    }

    /// Limits tile height for the quantized `u8` ordinal image.
    ///
    /// Each input tile can contain at most 16,384 pixels.
    fn out_tile_size_y(x: usize, kernel: &CircularKernel) -> usize {
        // Empirical restriction to near-square.
        min(16384 / (x + kernel.diameter()) - kernel.diameter(), x + 16)
    }
}

impl OrdinalType for u16 {
    const BLOCK_SIZE: usize = 8;

    /// Preserves an exact 16-bit ordinal.
    fn cast_from_u16(value: u16) -> Self {
        value
    }

    /// Returns this exact 16-bit ordinal.
    fn cast_to_u16(self) -> u16 {
        self
    }

    /// Finds the first window's ranked value and initializes its pivot state.
    ///
    /// Returns the exact ordinal with a 64-value-aligned pivot and count.
    #[tracing::instrument(level = "debug", skip_all, fields(Self = type_name::<Self>()))]
    fn solve_first_pixel<C: OrdinalType>(
        ordinal_input: ReadViewGray<Self>,
        rank: u16,
        _omnigram: &Omnigram<C>,
        region: CircularRegion<'_>,
    ) -> (Self, Pivot<Self>) {
        // Gathers pixels from the top left circular ROI.
        let mut top_left_pixels = region
            .row_spans()
            .flat_map(|(y, span)| ordinal_input.row(y).slice_move(s![span]))
            .copied()
            .collect::<Vec<_>>();

        // Finds the 'rank'th value in the top left circular ROI, which is the
        // result for this output pixel.
        let rank_idx = usize::from(rank) - 1;
        let (smaller, &mut pivot, _) = top_left_pixels.select_nth_unstable(rank_idx);

        let ordinal_output = pivot;

        // Rounds down to multiple of 64 for SIMD-friendliness.
        let pivot_val = pivot - pivot % OrdinalBlockLayout::ORDINALS_PER_BLOCK;

        // Counts the number of pixels in the top left circular ROI that are below
        // the aligned pivot.
        #[expect(clippy::cast_possible_truncation)]
        let count = smaller.iter().filter(|&&p| p < pivot_val).count() as Self;

        (
            ordinal_output,
            Pivot {
                value: pivot_val,
                count,
            },
        )
    }

    /// Incorporates a forwarded exact solution into the next tile's pivot state.
    ///
    /// Returns the original solution with an aligned pivot and corrected count.
    #[tracing::instrument(level = "debug", skip_all, fields(Self = type_name::<Self>()))]
    fn incorporate_forwarded_solutions<C: OrdinalType>(
        omnigram: &Omnigram<C>,
        region: CircularRegion<'_>,
        _target: PackedCoord,
        piv: Self,
        ct: &mut u16,
    ) -> (/* solution */ Self, /* pivot */ Self) {
        // 16-bit ordinal image.
        // We've found the solution for this pixel, so we can write it to the
        // output immediately.
        let solution = piv;

        // Sets the pivot to an 64-element-aligned value.
        let in_range = omnigram.compare_block(
            usize::from(piv / OrdinalBlockLayout::ORDINALS_PER_BLOCK),
            region,
        );
        let hi_mask = u64::MAX << (piv % OrdinalBlockLayout::ORDINALS_PER_BLOCK);

        let end_piv = if piv < 0x8000 {
            // Upward: align piv to next multiple of 64
            // Note: `in_range` is `-1` when in range, so we need to subtract the sum for SIMD-efficient counting.
            // Already aligned: nothing to scan (the mask would otherwise cover the whole block).
            if !piv.is_multiple_of(OrdinalBlockLayout::ORDINALS_PER_BLOCK) {
                let hi = in_range & hi_mask;
                *ct += count_ones(hi);
            }
            piv.next_multiple_of(OrdinalBlockLayout::ORDINALS_PER_BLOCK)
        } else {
            // Downward: align piv to previous multiple of 64
            // Note: `in_range` is `-1` when in range, so we need to add the sum for SIMD-efficient counting.
            let lo = in_range & !hi_mask;
            *ct -= count_ones(lo);
            piv - piv % OrdinalBlockLayout::ORDINALS_PER_BLOCK
        };

        (solution, end_piv)
    }
}

/// Holds the kernel, rank, and inverse map used to scan an ordinal tile.
struct OrdinalFilter<'a, C> {
    /// Circular geometry used to scan this tile.
    kernel: &'a CircularKernel,
    /// One-based position of the requested value within the window support.
    rank: u16,
    /// Sorted pixels and coordinates used to map ordinals back to source data.
    omnigram: &'a Omnigram<C>,
}

impl<'a, C: OrdinalType> OrdinalFilter<'a, C> {
    /// Prepares row buffers for the first horizontal window sweep.
    ///
    /// The first output row steps the circular kernel horizontally, adding
    /// pixels on the right and removing pixels on the left. Transposing these
    /// pixels makes them contiguous for SIMD processing:
    ///
    /// ```text
    ///           * * * * * A B C D E F G H                     A A A A A A A A
    ///       * * * * * * * * * A B C D E F G H                 B B B B B B B B
    ///     * * * * * * * * * * * A B C D E F G H               C C C C C C C C
    ///     * * * * * * * * * * * A B C D E F G H     ------>   D D D D D D D D
    ///   * * * * * * * * * * * * * A B C D E F G H   ------>   E E E E E E E E
    ///   * * * * * * * * * * * * * A B C D E F G H             F F F F F F F F
    ///   * * * * * * * * * * * * * A B C D E F G H             G G G G G G G G
    ///   * * * * * * * * * * * * * A B C D E F G H             H H H H H H H H
    /// ```
    #[tracing::instrument(level = "debug", skip_all, fields(O = type_name::<O>()))]
    fn transpose_first_rows<O: OrdinalType>(
        &self,
        ordinal_input: ReadViewGray<O>,
    ) -> (Gray<O>, Gray<O>) {
        let kernel_width_ceil = (self.kernel.diameter() + 1).next_multiple_of(16);

        let output_width = ordinal_input.ncols() - self.kernel.diameter();
        let region = self.kernel.region_at_output(0, 0);

        // The last output column only ever reads the left pixels of its predecessor.
        let left_width = output_width - 1;
        let mut pixels_left = Gray::<O>::zeros((left_width, kernel_width_ceil));
        let mut pixels_right = Gray::<O>::zeros((output_width, kernel_width_ceil));

        for ((y, span), mut pixels_left, mut pixels_right) in izip!(
            region.row_spans(),
            pixels_left.columns_mut(),
            pixels_right.columns_mut(),
        ) {
            let row = ordinal_input.row(y);
            let (left_start, right_start) = span.into_inner();

            // Shears/transposes the row into the buffers.
            pixels_left.assign(&row.slice(s![left_start..left_start + left_width]));
            pixels_right.assign(&row.slice(s![right_start..right_start + output_width]));
        }

        (pixels_left, pixels_right)
    }

    /// Produces the first output row and initializes each column's pivot state.
    ///
    /// Later rows reuse those pivots as the circular window moves downward.
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
    fn solve_first_row<O: OrdinalType>(
        &self,
        ordinal_input: ReadViewGray<O>,
        cardinal_output: &mut [C],
    ) -> Soa<Pivot<O>> {
        debug_assert!(cardinal_output.len().is_multiple_of(O::BLOCK_SIZE));

        let (first_output, rest_output) = cardinal_output
            .split_first_mut()
            .expect("output tile is empty");

        let first_region = self.kernel.region_at_output(0, 0);
        let (ordinal_output, mut cur_pivot) =
            O::solve_first_pixel(ordinal_input, self.rank, self.omnigram, first_region);

        *first_output = self.omnigram.pixel(ordinal_output);

        // Rearranges the pixels in the top 'kernel_width' rows.
        let (pixels_left, pixels_right) = self.transpose_first_rows(ordinal_input);

        // Walks across the row, updating pivot and count for each output pixel:
        // each step drops the previous column's left pixels and adds its own
        // right pixels.
        let first_pivot = once(cur_pivot);
        let steps = izip!(
            1..,
            rest_output,
            pixels_left.rows(),
            pixels_right.rows().into_iter().skip(1),
        )
        .map(|(col, cardinal_output, pixels_left, pixels_right)| {
            let pixels_left = pixels_left.to_slice().unwrap();
            let pixels_right = pixels_right.to_slice().unwrap();

            let count_diff = zip(pixels_left, pixels_right)
                .map(|(left, right)| {
                    i16::from(*right < cur_pivot.value) - i16::from(*left < cur_pivot.value)
                })
                .sum::<i16>();

            cur_pivot.count = cur_pivot.count.wrapping_add_signed(count_diff);

            let region = self.kernel.region_at_output(col, 0);
            let ordinal_output = PivotRefMut {
                value: &mut cur_pivot.value,
                count: &mut cur_pivot.count,
            }
            .search_up_down(region, self.rank, self.omnigram);

            *cardinal_output = self.omnigram.pixel(ordinal_output);

            cur_pivot
        });

        first_pivot.chain(steps).collect()
    }

    /// Creates scan state for the requested percentile of the kernel support.
    ///
    /// Converts the percentile into a one-based rank within the circular window.
    fn new(kernel: &'a CircularKernel, percentile: f32, omnigram: &'a Omnigram<C>) -> Self {
        debug_assert!((0.0..=1.0).contains(&percentile));

        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        let rank = percentile.mul_add((kernel.support - 1) as f32, 1.5) as u16;

        Self {
            kernel,
            rank,
            omnigram,
        }
    }

    /// Produces cardinal values for an ordinal tile and maintains its edge offsets.
    ///
    /// Non-empty `offsets` hold the first row's solutions as forwarded by the
    /// previous tile. When `has_next_tile` is set, the last row is not written
    /// to the output but forwarded through `offsets` instead; otherwise
    /// `offsets` are left empty.
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
    fn apply<O: OrdinalType>(
        self,
        ordinal_input: ReadViewGray<O>,
        has_next_tile: bool,
        offsets: &mut ForwardedOffsets,
        mut cardinal_output: WriteViewGray<C>,
    ) {
        let (input_height, input_width) = ordinal_input.dim();
        let (output_height, output_width) = cardinal_output.dim();
        // Consistency checks.
        debug_assert_eq!(input_width - output_width, input_height - output_height);
        debug_assert!((input_width - output_width).is_multiple_of(2));
        debug_assert!((input_height - output_height).is_multiple_of(2));
        debug_assert!(output_width <= MedianFilter::MAX_OUTPUT_TILE_COLS);

        let mut output_rows = cardinal_output.rows_mut().into_iter();
        let first_output_row = output_rows.next().expect("output tile is empty");

        // Pivots and Counts. The "pivot" for each output column is a brightness
        // threshold close to the previous scanline's output for that column, and
        // the "count" is the number of input pixels within that output pixel's ROI
        // that are strictly below the corresponding 'pivot' value. These arrays are
        // updated as the ROI's sweep from top to bottom of the tile.

        // If solutions have been forwarded from previous tile, incorporates them.
        let mut pivot = if offsets.is_empty() {
            self.solve_first_row(ordinal_input, first_output_row.into_slice().unwrap())
        } else {
            let _span = tracing::debug_span!("incorporate_all_forwarded_solutions").entered();

            izip!(0.., first_output_row, offsets.drain(..))
                .map(|(col, cardinal_dst, offset)| {
                    let region = self.kernel.region_at_output(col, 0);
                    let target = region.coordinate_at_offset(offset);
                    let [target_x, target_y] = target.xy().map(usize::from);
                    let piv = ordinal_input[[target_y, target_x]];

                    let mut ct = self.rank - 1;

                    let (ordinal_solution, pivot_value) = O::incorporate_forwarded_solutions(
                        self.omnigram,
                        region,
                        target,
                        piv,
                        &mut ct,
                    );
                    *cardinal_dst = self.omnigram.pixel(ordinal_solution);
                    Pivot {
                        value: pivot_value,
                        count: ct,
                    }
                })
                .collect::<Soa<_>>()
        };

        debug_assert_eq!(pivot.len(), output_width);
        debug_assert!(pivot.len().is_multiple_of(O::BLOCK_SIZE));

        // Every row after the first slides the windows down by one pixel, so
        // it reads the rows of the windows above it plus one more.
        let mut rows = zip(
            1..,
            ordinal_input.axis_windows(Axis(0), self.kernel.diameter() + 2),
        );
        let main_row_count = output_height - 1 - usize::from(has_next_tile);

        {
            let _span = tracing::debug_span!("process_main_rows").entered();
            for ((row, ordinal_input), cardinal_output) in
                zip(rows.by_ref().take(main_row_count), output_rows)
            {
                let solutions = self.solve_row(ordinal_input, row, &mut pivot);
                for (cardinal_output, (_, ordinal)) in zip(cardinal_output, solutions) {
                    *cardinal_output = self.omnigram.pixel(ordinal);
                }
            }
        }

        // If this is not the last tile in the column, finds the offset of the
        // solution for each output pixel in the last row.
        if has_next_tile {
            let _span = tracing::debug_span!("process_last_row_offsets").entered();
            let (row, ordinal_input) = rows.next().expect("tile has no row to forward");
            let solutions = self.solve_row(ordinal_input, row, &mut pivot);
            offsets.extend(
                solutions.map(|(region, ordinal)| region.offset_to(self.omnigram.coord(ordinal))),
            );
        }
    }

    /// Advances pivot state and solves each column in output row `row`.
    ///
    /// Updates entering and leaving pixel counts up front, then lazily yields
    /// each column's window along with its ranked ordinal. `ordinal_input`
    /// starts at the top row of the previous output row's windows.
    fn solve_row<O: OrdinalType>(
        &self,
        ordinal_input: ReadViewGray<O>,
        row: usize,
        pivot: &mut Soa<Pivot<O>>,
    ) -> impl Iterator<Item = (CircularRegion<'a>, u16)> {
        Pivot::update_counts(ordinal_input, self.kernel, pivot);

        zip(0.., pivot.iter_mut()).map(move |(col, pivot)| {
            let region = self.kernel.region_at_output(col, row);
            (
                region,
                pivot.search_up_down(region, self.rank, self.omnigram),
            )
        })
    }
}

/// Source-pixel offsets of one row of solutions forwarded to the next tile.
type ForwardedOffsets = ArrayVec<PixelOffset, { MedianFilter::MAX_OUTPUT_TILE_COLS }>;

/// Applies the median filter using shared circular-kernel geometry.
struct MedianFilter {
    kernel: CircularKernel,
}

impl MedianFilter {
    /// Empirical threshold for switching between quantized 8-bit and full 16-bit ordinal images.
    const MAXIMUM_QUANTIZED_RADIUS: usize = 32;

    /// When set, the last row of solutions for each tile is encoded and forwarded to
    /// the next tile, avoiding an expensive initialization step.
    const FEED_FORWARD: bool = true;

    /// In this simplified implementation the output tile size is fixed at 64x64
    /// pixels, but in principle it could go as high as 248x248.
    const MAX_OUTPUT_TILE_COLS: usize = 248;

    /// Target number of output pixels processed in one Rayon block.
    const TARGET_OUTPUT_PIXELS_PER_BLOCK: usize = 65536;

    /// Creates a filter configured for `radius`.
    fn new(radius: usize) -> Self {
        Self {
            kernel: CircularKernel::new(radius),
        }
    }

    /// Processes an output block as a sequence of overlapping tiles.
    ///
    /// Pads misaligned widths and forwards the shared edge row between tiles.
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
    fn process_block<O: OrdinalType, C: OrdinalType>(
        &self,
        input_block: &ArrayRef2<C>,
        out_tile_size_y: usize,
        output_block: &mut ArrayRef2<C>,
    ) {
        // Multiple of 32 bytes for SIMD friendliness.
        let tile_width_alignment = 32 / size_of::<O>();
        let output_block_height = output_block.nrows();
        let in_tile_size_y = out_tile_size_y + self.kernel.diameter();

        // If the blocks are not aligned, we need to operate on padded copies.
        let mut input_block_padded;
        let mut output_block_padded;
        let (input_block, output_block, output_block_orig) =
            if output_block.ncols().is_multiple_of(tile_width_alignment) {
                (input_block, output_block, None)
            } else {
                let _span = tracing::debug_span!("pad_inputs_outputs").entered();
                let pad = output_block.ncols().next_multiple_of(tile_width_alignment)
                    - output_block.ncols();
                input_block_padded = Gray::zeros((input_block.nrows(), input_block.ncols() + pad));
                input_block_padded
                    .slice_mut(s![.., ..input_block.ncols()])
                    .assign(input_block);
                output_block_padded =
                    Gray::zeros((output_block.nrows(), output_block.ncols() + pad));
                (
                    &*input_block_padded,
                    &mut *output_block_padded,
                    Some(output_block),
                )
            };
        let in_tile_size_x = input_block.ncols();

        // Allocates buffers for this thread.
        let mut input_ordinal = Gray::<O>::zeros((in_tile_size_y, in_tile_size_x));

        // Solutions forwarded from each tile's last row to the next tile.
        let mut pixel_offsets = ForwardedOffsets::new();

        // Steps down the column of tiles, processing them sequentially.
        {
            let _span = tracing::debug_span!("process_tiles").entered();
            let mut row = 0;
            while row < output_block_height {
                let out_tile_height = min(out_tile_size_y, output_block_height - row);
                let in_tile_height = out_tile_height + self.kernel.diameter();
                let has_next_tile =
                    Self::FEED_FORWARD && row + out_tile_size_y < output_block_height;
                let input_tile = input_block.slice(s![row..row + in_tile_height, ..]);
                let output_tile = output_block.slice_mut(s![row..row + out_tile_height, ..]);
                debug_assert_eq!(
                    input_tile.ncols(),
                    output_tile.ncols() + self.kernel.diameter()
                );
                let mut input_ordinal_cropped =
                    input_ordinal.slice_mut(s![..input_tile.nrows(), ..input_tile.ncols()]);

                let omnigram = Omnigram::transform(input_tile, input_ordinal_cropped.view_mut());

                OrdinalFilter::new(&self.kernel, 0.5, &omnigram).apply::<O>(
                    input_ordinal_cropped.view(),
                    has_next_tile,
                    &mut pixel_offsets,
                    output_tile,
                );

                // If not last tile in column, sets up next tile to overlap one row
                // to process encoded solutions.
                row += out_tile_size_y - usize::from(has_next_tile);
            }
        }

        if let Some(output_block_orig) = output_block_orig {
            let _span = tracing::debug_span!("unpad_outputs").entered();
            let ncols = output_block_orig.ncols();
            output_block_orig.assign(&output_block.slice(s![.., ..ncols]));
        }
    }

    /// Selects tile dimensions and filters the image using ordinal type `O`.
    ///
    /// Splits columns and rows into Rayon blocks sized for the configured kernel.
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
    fn apply_array_impl<O: OrdinalType, C: OrdinalType>(
        &self,
        input: ReadViewGray<C>,
        mut output: WriteViewGray<C>,
    ) {
        // Multiple of 32 bytes for SIMD friendliness.
        let tile_width_alignment = 32 / size_of::<O>();
        let (input_height, input_width) = input.dim();
        let (output_height, output_width) = output.dim();
        // Consistency checks.
        debug_assert_eq!(input_width - output_width, input_height - output_height);
        debug_assert!((input_width - output_width).is_multiple_of(2));
        debug_assert!(self.kernel.radius <= CircularKernel::MAXIMUM_RADIUS);

        // Determine optimal output tile size
        let target_output_tile_size = if self.kernel.radius <= 96 { 64 } else { 56 };
        let mut out_tile_size_x = target_output_tile_size.clamp(32, 256);
        let out_tile_size_y = O::out_tile_size_y(out_tile_size_x, &self.kernel);

        out_tile_size_x =
            min(out_tile_size_x, 256 - self.kernel.diameter()) & !(tile_width_alignment - 1);
        let in_tile_size_x = out_tile_size_x + self.kernel.diameter();

        // Tile widths, padded to ensure alignment.
        let out_tile_width = out_tile_size_x.next_multiple_of(tile_width_alignment);
        let in_tile_width = out_tile_width + self.kernel.diameter();

        // Loops through vertical blocks of tiles, rather than entire columns. (The
        // finer granularity helps load-balance the work across threads.)
        let tiles_per_block = max(
            1,
            Self::TARGET_OUTPUT_PIXELS_PER_BLOCK / (out_tile_size_x * out_tile_size_y),
        );
        let rows_per_block = out_tile_size_y * tiles_per_block
            - if Self::FEED_FORWARD {
                tiles_per_block - 1
            } else {
                0
            };
        // Loops through columns of tiles.
        output
            .axis_chunks_iter_mut(Axis(1), out_tile_size_x)
            .into_par_iter()
            .enumerate()
            .for_each(move |(i, mut output_column)| {
                // let row_span = &tracing::debug_span!("process_output_column");
                // let _row_span_entered = row_span.enter();

                let col = i * out_tile_size_x;
                let input_column =
                    input.slice(s![.., col..(col + in_tile_size_x).min(input_width)]);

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
                                ..(block_top + rows_per_block + self.kernel.diameter())
                                    .min(input_column.nrows()),
                            ..in_tile_width.min(input_column.ncols())
                        ]);

                        self.process_block::<O, C>(
                            &input_block,
                            out_tile_size_y,
                            &mut *output_block,
                        );
                    });
            });
    }

    /// Chooses the compact or exact ordinal representation for the image radius.
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>()))]
    fn apply_array<C: OrdinalType>(&self, input: ReadViewGray<C>, output: WriteViewGray<C>) {
        if self.kernel.radius <= Self::MAXIMUM_QUANTIZED_RADIUS {
            self.apply_array_impl::<u8, _>(input, output);
        } else {
            self.apply_array_impl::<u16, _>(input, output);
        }
    }
}

impl MedianFilter {
    /// Pads an image, applies the filter, and returns an image of the original size.
    ///
    /// Uses a zero-filled border and the 0.5 percentile to select the median.
    #[tracing::instrument(level = "debug", skip_all, fields(O = type_name::<O>()))]
    fn apply<O: OrdinalType>(
        &self,
        img: &ImageBuffer<Luma<O>, Vec<O>>,
    ) -> ImageBuffer<Luma<O>, Vec<O>> {
        let (w, h) = img.dimensions();
        let w = w as usize;
        let h = h as usize;
        // Create a padded input array with zeros.
        let in_w = w + self.kernel.diameter();
        let in_h = h + self.kernel.diameter();
        let mut input_padded = Gray::zeros((in_h, in_w));

        // Copy the image into the center of the padded array.
        let input_view = ReadViewGray::from_shape((h, w), img.as_raw()).unwrap();
        input_padded
            .slice_mut(s![
                self.kernel.radius..self.kernel.radius + h,
                self.kernel.radius..self.kernel.radius + w
            ])
            .assign(&input_view);

        // Create the output GrayImage.
        let mut out = img.buffer_like();

        // Create a mutable view into the output GrayImage's buffer.
        let output_view = WriteViewGray::from_shape((h, w), out.as_mut()).unwrap();

        self.apply_array(input_padded.view(), output_view);

        out
    }
}

/// Applies a circular-window median filter with zero padding at image edges.
///
/// A `radius` of zero returns an unchanged copy of the input image.
#[must_use]
#[expect(private_bounds)] // the panics here are unreachable
pub fn median_filter<O: OrdinalType>(
    img: &ImageBuffer<Luma<O>, Vec<O>>,
    radius: u32,
) -> ImageBuffer<Luma<O>, Vec<O>> {
    if radius == 0 {
        return img.clone();
    }

    MedianFilter::new(radius as usize).apply(img)
}
