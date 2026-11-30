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
    clippy::expl_impl_clone_on_copy, // triggers inside Soars derived code
)]

/// FFI to the existing C++ implementation
#[cfg(feature = "test")]
pub mod ffi;

use arrayvec::ArrayVec;
use bytemuck::{Pod, TransparentWrapper, TransparentWrapperAlloc, Zeroable};
use image::{GenericImageView, ImageBuffer, Luma};
use itertools::izip;
use num_traits::PrimInt;
use rayon::prelude::*;
use soa_rs::{Soa, Soars};
use std::any::type_name;
use std::cmp::{max, min};
use std::fmt::{Debug, Display};
use std::iter::{once, zip};
use std::ops::{AddAssign, Range, SubAssign};
use std::slice::ChunksExact;
use std::sync::Mutex;
use wide::{i16x16, u8x32, u32x8};

#[expect(clippy::cast_possible_truncation)]
const fn count_ones(x: u64) -> u16 {
    x.count_ones() as u16
}

/// Returns the bit position of the one-based `n`th set bit in `mask`.
// TODO: use https://crates.io/crates/has_fast_pdep to skip on AMD.
#[inline]
#[cfg(target_feature = "bmi2")]
#[expect(clippy::cast_possible_truncation)]
fn nth_bit_pos_pdep(mask: u64, n: u16) -> u16 {
    unsafe { std::arch::x86_64::_pdep_u64(1 << (n - 1), mask) }.trailing_zeros() as u16
}

/// Returns the bit position of the one-based `n`th set bit in `mask`.
// TODO: replace with better polyfill, look at https://github.com/zwegner/zp7.
#[inline]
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

/// Borrows a rectangle of a row-major image, each row of which is a slice.
#[derive(Clone, Copy)]
struct View<'a, T> {
    /// The image's pixels from the rectangle's first one onwards.
    data: &'a [T],
    /// Distance in `data` between the starts of consecutive rows.
    stride: usize,
    rows: usize,
    cols: usize,
}

impl<'a, T: Copy> View<'a, T> {
    /// Views all of `data` as rows of `cols` pixels.
    const fn new(data: &'a [T], cols: usize) -> Self {
        Self {
            data,
            stride: cols,
            rows: data.len() / cols,
            cols,
        }
    }

    /// Returns row `y` of the rectangle.
    fn row(self, y: usize) -> &'a [T] {
        debug_assert!(y < self.rows);
        &self.data[y * self.stride..][..self.cols]
    }

    /// Iterates over the rectangle's rows from top to bottom.
    fn rows(self) -> impl Iterator<Item = &'a [T]> {
        (0..self.rows).map(move |y| self.row(y))
    }

    /// Narrows the view to the given rows and columns.
    fn sub(self, rows: Range<usize>, cols: Range<usize>) -> Self {
        assert!(rows.end <= self.rows && cols.end <= self.cols);
        Self {
            data: &self.data[rows.start * self.stride + cols.start..],
            stride: self.stride,
            rows: rows.len(),
            cols: cols.len(),
        }
    }

    /// Iterates over every run of `rows` consecutive rows, from top to bottom.
    fn row_windows(self, rows: usize) -> impl Iterator<Item = Self> {
        (rows..=self.rows).map(move |end| self.sub(end - rows..end, 0..self.cols))
    }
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
    #[inline]
    fn row_spans(&self) -> impl Iterator<Item = (usize, std::ops::RangeInclusive<usize>)> + '_ {
        let diameter = self.diameter();
        self.insets.iter().enumerate().map(move |(row, &inset)| {
            let inset = usize::from(inset);
            (row, inset..=diameter - inset)
        })
    }

    /// Creates the circular window centered on an output pixel in the tile.
    #[inline]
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

/// What a counting sort of a tile by pixel bytes needs, from one read of it.
struct RadixPlan {
    /// For each byte of the pixel value, the position of the first item with
    /// each value of that byte once sorted by it.
    positions: [[u32; 256]; 2],
    /// The byte to sort by first.
    first_byte: usize,
    /// The more significant byte to sort by next, if that is still needed.
    second_byte: Option<usize>,
}

impl RadixPlan {
    fn new<C: OrdinalType>(tile: View<C>) -> Self {
        // Counts the values of every byte. Each of four neighbours counts
        // into its own table, as neighbours are often equal and would
        // otherwise wait on each other's counter.
        let mut counts = [[[0u32; 256]; 4]; 2];
        let mut low_repeats_high = true;
        let mut count = |lane: usize, pixel: C| {
            for (byte, counts) in counts[..C::RADIX_BYTES].iter_mut().enumerate() {
                counts[lane][pixel.radix_byte(byte)] += 1;
            }
            low_repeats_high &= pixel.radix_byte(0) == pixel.radix_byte(C::RADIX_BYTES - 1);
        };
        for pixels in tile.rows() {
            let (quads, rest) = pixels.as_chunks::<4>();
            for quad in quads {
                for (lane, &pixel) in quad.iter().enumerate() {
                    count(lane, pixel);
                }
            }
            for &pixel in rest {
                count(0, pixel);
            }
        }

        // Turns the counts into positions, and drops the bytes that cannot
        // change the order: one that is the same in every pixel, and a low
        // byte that only repeats the high one, as in 8-bit images widened to
        // 16 bits.
        let len = tile.rows * tile.cols;
        let mut positions = [[0u32; 256]; 2];
        let mut sorted_bytes = ArrayVec::<usize, 2>::new();
        for (byte, (positions, counts)) in
            zip(&mut positions, &counts[..C::RADIX_BYTES]).enumerate()
        {
            let mut position = 0;
            let mut is_constant = false;
            for (value, start) in positions.iter_mut().enumerate() {
                let count: u32 = counts.iter().map(|lane| lane[value]).sum();
                is_constant |= count as usize == len;
                *start = position;
                position += count;
            }
            let repeats_high = byte == 0 && C::RADIX_BYTES > 1 && low_repeats_high;
            if !(is_constant || repeats_high) {
                sorted_bytes.push(byte);
            }
        }

        Self {
            positions,
            // Even if every pixel is equal, one pass has to place the items.
            first_byte: sorted_bytes.first().copied().unwrap_or(0),
            second_byte: sorted_bytes.get(1).copied(),
        }
    }
}

/// Takes the next free position of each item's bucket, for a few items that
/// are placed in order.
///
/// `positions` holds the next position per bucket and `buckets` the bucket of
/// each item. Each item is offset by the number of earlier items of the group
/// in the same bucket, which keeps the counter reads independent of each
/// other: neighbouring pixels often share a bucket, and reading a counter the
/// previous item has just bumped would chain them.
#[inline]
fn next_positions<const N: usize>(positions: &mut [u32; 256], buckets: [usize; N]) -> [usize; N] {
    let mut places = [0; N];
    for (lane, place) in places.iter_mut().enumerate() {
        let earlier = buckets[..lane]
            .iter()
            .filter(|&&other| other == buckets[lane])
            .count();
        *place = positions[buckets[lane]] as usize + earlier;
    }
    // In item order, so that the last item of a bucket leaves its counter.
    for (bucket, place) in zip(buckets, places) {
        #[expect(clippy::cast_possible_truncation)]
        {
            positions[bucket] = place as u32 + 1;
        }
    }
    places
}

/// Stores a tile-local x/y coordinate in two bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Zeroable)]
#[repr(transparent)]
struct PackedCoord(u16);

impl PackedCoord {
    /// Packs byte-sized tile coordinates into one `u16`.
    #[inline]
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
    #[inline]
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
    #[inline]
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

    /// Iterates over the runs of `image` pixels covered by each row of the region.
    fn rows<'i, T: Copy>(self, image: View<'i, T>) -> impl Iterator<Item = &'i [T]> + 'i
    where
        'a: 'i,
    {
        self.row_spans().map(move |(y, span)| &image.row(y)[span])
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

    /// Splits the blocks into those below `ordinal` and those from its block on.
    const fn split_at_ordinal(
        &self,
        ordinal: u16,
    ) -> (&[OmnigramItemBlock<C>], &[OmnigramItemBlock<C>]) {
        self.0
            .split_at((ordinal / OrdinalBlockLayout::ORDINALS_PER_BLOCK) as usize)
    }

    /// Returns the block holding `ordinal` and the ordinal's position within it.
    fn block_of(&self, ordinal: u16) -> (&OmnigramItemBlock<C>, u16) {
        (
            &self.0[usize::from(ordinal / OrdinalBlockLayout::ORDINALS_PER_BLOCK)],
            ordinal % OrdinalBlockLayout::ORDINALS_PER_BLOCK,
        )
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
        let (_, blocks) = self.split_at_ordinal(ordinal);
        let block_starts =
            (ordinal..=u16::MAX).step_by(OrdinalBlockLayout::ORDINALS_PER_BLOCK.into());

        zip(block_starts, blocks)
            .find_map(|(block_start, block)| Some((block_start + block.position(target)?, block)))
    }

    /// Builds an ordinal image and inverse lookup from a cardinal tile.
    ///
    /// Equal-valued pixels are ranked in raster order. Any order would give
    /// the same median within one tile, but a solution forwarded to the next
    /// tile must keep its rank there, so overlapping tiles have to agree on
    /// the relative order of the pixels they share.
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
    fn transform<O: OrdinalType>(
        cardinal_input: View<C>,
        ordinal_output: &mut [O],
        scratch: &mut Vec<OmnigramItem<C>>,
    ) -> Box<Self> {
        let cols = cardinal_input.cols;
        let len = ordinal_output.len();
        debug_assert_eq!(cardinal_input.rows * cols, len);
        debug_assert!(len <= usize::from(u16::MAX) + 1);

        let mut output = bytemuck::allocation::zeroed_slice_box(
            len.div_ceil(OrdinalBlockLayout::ORDINALS_PER_BLOCK.into()),
        );

        let tuples: &mut [OmnigramItem<C>] = &mut bytemuck::must_cast_slice_mut(&mut output)[..len];

        // Sorts by counting, one byte of the pixel value at a time from the
        // least significant. Every pass keeps equal bytes in the order it
        // reads them, so equal pixels end up in raster order.
        let RadixPlan {
            mut positions,
            first_byte,
            second_byte,
        } = RadixPlan::new(cardinal_input);

        #[expect(clippy::cast_possible_truncation)]
        let ordinal = |position: usize| O::cast_from_u16(position as u16);

        // The first pass reads the image in raster order, so it can write
        // the ordinal image sequentially. With a second pass to come, those
        // ordinals are provisional and the items go to the scratch buffer.
        if second_byte.is_some() {
            scratch.clear();
            scratch.resize(len, Zeroable::zeroed());
        }
        let first_pass_items = if second_byte.is_some() {
            &mut scratch[..]
        } else {
            &mut *tuples
        };
        let first_positions = &mut positions[first_byte];
        for (y, (pixels, ordinals)) in
            zip(cardinal_input.rows(), ordinal_output.chunks_exact_mut(cols)).enumerate()
        {
            let mut place = |x: usize, pixel: C, position: usize, ordinal_output: &mut O| {
                let coord = PackedCoord::new(x, y);
                first_pass_items[position] = OmnigramItem { pixel, coord };
                *ordinal_output = ordinal(position);
            };
            let (quads, rest) = pixels.as_chunks::<4>();
            let (ordinal_quads, ordinal_rest) = ordinals.as_chunks_mut::<4>();
            for (quad_index, (quad, ordinals)) in zip(quads, ordinal_quads).enumerate() {
                let positions = next_positions(
                    first_positions,
                    quad.map(|pixel| pixel.radix_byte(first_byte)),
                );
                for (lane, (&pixel, position, ordinal)) in
                    izip!(quad, positions, ordinals).enumerate()
                {
                    place(4 * quad_index + lane, pixel, position, ordinal);
                }
            }
            for (x, (&pixel, ordinal)) in zip(4 * quads.len().., zip(rest, ordinal_rest)) {
                let [position] = next_positions(first_positions, [pixel.radix_byte(first_byte)]);
                place(x, pixel, position, ordinal);
            }
        }

        if let Some(second_byte) = second_byte {
            let second_positions = &mut positions[second_byte];
            let mut place = |item: OmnigramItem<C>, position: usize| {
                let [col, row] = item.coord.xy().map(usize::from);
                tuples[position] = item;
                ordinal_output[row * cols + col] = ordinal(position);
            };
            let (quads, rest) = scratch.as_chunks::<4>();
            for quad in quads {
                let positions = next_positions(
                    second_positions,
                    quad.map(|item| item.pixel.radix_byte(second_byte)),
                );
                for (&item, position) in zip(quad, positions) {
                    place(item, position);
                }
            }
            for &item in rest {
                let [position] =
                    next_positions(second_positions, [item.pixel.radix_byte(second_byte)]);
                place(item, position);
            }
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

        let (lo, hi) = omnigram.split_at_ordinal(pivot_val);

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
    /// Borrows the fields the same way a `Soa<Pivot>` element does.
    const fn as_mut(&mut self) -> PivotRefMut<'_, O> {
        PivotRefMut {
            value: &mut self.value,
            count: &mut self.count,
        }
    }

    /// Updates below-pivot counts while circular windows advance one row.
    ///
    /// Adds entering pixels and removes leaving pixels for each output column.
    ///
    /// `ordinal_input` starts at the top row of the windows being left.
    #[tracing::instrument(level = "debug", skip_all, fields(O = type_name::<O>()))]
    fn update_counts(ordinal_input: View<O>, kernel: &CircularKernel, pivot: &mut Soa<Self>) {
        let pivot_len = pivot.len();
        let pivot = pivot.slices_mut();

        // The circle is symmetric, so its row spans double as column spans.
        for (col, span) in kernel.row_spans() {
            let leaving = &ordinal_input.row(*span.start())[col..][..pivot_len];
            let entering = &ordinal_input.row(*span.end() + 1)[col..][..pivot_len];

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
{
    /// Required output-width multiple for this ordinal encoding.
    const BLOCK_SIZE: usize;

    /// Number of bytes in a value of this type when it is sorted as a pixel.
    const RADIX_BYTES: usize = size_of::<Self>();

    /// Returns the byte of this pixel value with the given significance,
    /// counting from the least significant.
    fn radix_byte(self, significance: usize) -> usize;

    /// Required output-block-width multiple: 32 bytes for SIMD friendliness.
    const TILE_WIDTH_ALIGNMENT: usize = 32 / size_of::<Self>();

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
        ordinal_input: View<Self>,
        rank: u16,
        omnigram: &Omnigram<C>,
        region: CircularRegion<'_>,
    ) -> (u16, Pivot<Self>);

    /// Rebuilds a column's solution and pivot state from a forwarded pixel.
    ///
    /// `solution` is this encoding's ordinal for the pixel at `target`, which
    /// the previous tile found to be the `rank`th value of `region`. Returns
    /// its exact ordinal with an aligned pivot and matching count.
    fn incorporate_forwarded_solution<C: OrdinalType>(
        solution: Self,
        target: PackedCoord,
        rank: u16,
        omnigram: &Omnigram<C>,
        region: CircularRegion<'_>,
    ) -> (u16, Pivot<Self>);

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

    fn radix_byte(self, _significance: usize) -> usize {
        usize::from(self)
    }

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
        ordinal_input: View<Self>,
        rank: u16,
        omnigram: &Omnigram<C>,
        region: CircularRegion<'_>,
    ) -> (u16, Pivot<Self>) {
        // Makes a histogram of the top left circular ROI.
        let mut hist = [0u16; 256];
        for &value in region.rows(ordinal_input).flatten() {
            hist[usize::from(value)] += 1;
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

        let ordinal_output = pivot.as_mut().search_up_down(region, rank, omnigram);

        (ordinal_output, pivot)
    }

    /// Resolves a forwarded quantized solution against its source coordinate.
    ///
    /// Returns the exact ordinal and the corrected quantized pivot count.
    #[tracing::instrument(level = "debug", skip_all, fields(Self = type_name::<Self>()))]
    fn incorporate_forwarded_solution<C: OrdinalType>(
        solution: Self,
        target: PackedCoord,
        rank: u16,
        omnigram: &Omnigram<C>,
        region: CircularRegion<'_>,
    ) -> (u16, Pivot<Self>) {
        // The quantized ordinal is already a block-aligned pivot, but only
        // approximates the solution: the exact ordinal is somewhere in the
        // pivot's block, and is found by searching the omnigram for the
        // forwarded coordinate.
        let (ordinal, block) = omnigram
            .locate_coord_from(solution.cast_to_u16(), target)
            .unwrap_or_else(|| unreachable!());

        // The window values below the pivot are those below the solution,
        // less the ones that share its block.
        let ordinal_in_block = ordinal % OrdinalBlockLayout::ORDINALS_PER_BLOCK;
        let below_in_block = block.cmp(region) & !(u64::MAX << ordinal_in_block);

        (
            ordinal,
            Pivot {
                value: solution,
                count: rank - 1 - count_ones(below_in_block),
            },
        )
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

    fn radix_byte(self, significance: usize) -> usize {
        usize::from(self.to_le_bytes()[significance])
    }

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
        ordinal_input: View<Self>,
        rank: u16,
        _omnigram: &Omnigram<C>,
        region: CircularRegion<'_>,
    ) -> (Self, Pivot<Self>) {
        // Gathers pixels from the top left circular ROI.
        let mut top_left_pixels = region.rows(ordinal_input).collect::<Vec<_>>().concat();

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
    fn incorporate_forwarded_solution<C: OrdinalType>(
        solution: Self,
        _target: PackedCoord,
        rank: u16,
        omnigram: &Omnigram<C>,
        region: CircularRegion<'_>,
    ) -> (Self, Pivot<Self>) {
        // The ordinal is exact, so it is the solution; all that's left is to
        // move the pivot to a block boundary for SIMD-friendliness.
        let below_solution = rank - 1;
        let (block, ordinal_in_block) = omnigram.block_of(solution);
        let block_start = solution - ordinal_in_block;
        let members = block.cmp(region);
        let from_solution = u64::MAX << ordinal_in_block;

        let pivot = if ordinal_in_block > 0 && solution < 0x8000 {
            // Upward: aligns to the next block, taking in the solution and
            // the window values above it in this block.
            Pivot {
                value: block_start + OrdinalBlockLayout::ORDINALS_PER_BLOCK,
                count: below_solution + count_ones(members & from_solution),
            }
        } else {
            // Downward: aligns to the start of this block, dropping the window
            // values below the solution in it. An already aligned solution
            // stays in place, as there is nothing below it to drop.
            Pivot {
                value: block_start,
                count: below_solution - count_ones(members & !from_solution),
            }
        };

        (solution, pivot)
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
        ordinal_input: View<O>,
    ) -> (usize, Vec<O>, Vec<O>) {
        // Padded with zeros, which count equally on both sides, so that
        // sums over the transposed rows need no scalar remainder.
        let kernel_width_ceil = (self.kernel.diameter() + 1).next_multiple_of(16);

        let output_width = ordinal_input.cols - self.kernel.diameter();
        let region = self.kernel.region_at_output(0, 0);

        // The last output column only ever reads the left pixels of its predecessor.
        let left_width = output_width - 1;
        let mut pixels_left = bytemuck::zeroed_vec::<O>(left_width * kernel_width_ceil);
        let mut pixels_right = bytemuck::zeroed_vec::<O>(output_width * kernel_width_ceil);

        for (kernel_row, (y, span)) in region.row_spans().enumerate() {
            let row = ordinal_input.row(y);
            let (left_start, right_start) = span.into_inner();

            // Shears/transposes the row into the buffers.
            for (pixels, dst) in [
                (&row[left_start..][..left_width], &mut pixels_left),
                (&row[right_start..][..output_width], &mut pixels_right),
            ] {
                for (&pixel, dst) in zip(pixels, dst.chunks_exact_mut(kernel_width_ceil)) {
                    dst[kernel_row] = pixel;
                }
            }
        }

        (kernel_width_ceil, pixels_left, pixels_right)
    }

    /// Produces the first output row and initializes each column's pivot state.
    ///
    /// Later rows reuse those pivots as the circular window moves downward.
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
    fn solve_first_row<O: OrdinalType>(
        &self,
        ordinal_input: View<O>,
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
        let (kernel_width, pixels_left, pixels_right) = self.transpose_first_rows(ordinal_input);

        // Walks across the row, updating pivot and count for each output pixel:
        // each step drops the previous column's left pixels and adds its own
        // right pixels.
        let first_pivot = once(cur_pivot);
        let steps = izip!(
            1..,
            rest_output,
            pixels_left.chunks_exact(kernel_width),
            pixels_right.chunks_exact(kernel_width).skip(1),
        )
        .map(|(col, cardinal_output, pixels_left, pixels_right)| {
            let count_diff = zip(pixels_left, pixels_right)
                .map(|(left, right)| {
                    i16::from(*right < cur_pivot.value) - i16::from(*left < cur_pivot.value)
                })
                .sum::<i16>();

            cur_pivot.count = cur_pivot.count.wrapping_add_signed(count_diff);

            let region = self.kernel.region_at_output(col, 0);
            let ordinal_output =
                cur_pivot
                    .as_mut()
                    .search_up_down(region, self.rank, self.omnigram);

            *cardinal_output = self.omnigram.pixel(ordinal_output);

            cur_pivot
        });

        first_pivot.chain(steps).collect()
    }

    /// Produces the first output row and each column's pivot state from the
    /// solutions the previous tile forwarded for its overlapping last row.
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
    fn resume_first_row<O: OrdinalType>(
        &self,
        ordinal_input: View<O>,
        offsets: impl Iterator<Item = PixelOffset>,
        cardinal_output: &mut [C],
    ) -> Soa<Pivot<O>> {
        izip!(0.., cardinal_output, offsets)
            .map(|(col, cardinal_output, offset)| {
                let region = self.kernel.region_at_output(col, 0);
                let target = offset.apply_to(region.center);
                let [target_x, target_y] = target.xy().map(usize::from);

                let (ordinal_output, pivot) = O::incorporate_forwarded_solution(
                    ordinal_input.row(target_y)[target_x],
                    target,
                    self.rank,
                    self.omnigram,
                    region,
                );

                *cardinal_output = self.omnigram.pixel(ordinal_output);

                pivot
            })
            .collect()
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
    /// `cardinal_output` holds the output rows back to back, each narrower than
    /// the input by the kernel diameter.
    ///
    /// Non-empty `offsets` hold the first row's solutions as forwarded by the
    /// previous tile. When `has_next_tile` is set, the last row is not written
    /// to the output but forwarded through `offsets` instead; otherwise
    /// `offsets` are left empty.
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
    fn apply<O: OrdinalType>(
        self,
        ordinal_input: View<O>,
        has_next_tile: bool,
        offsets: &mut ForwardedOffsets,
        cardinal_output: &mut [C],
    ) {
        let output_width = ordinal_input.cols - self.kernel.diameter();
        let output_height = ordinal_input.rows - self.kernel.diameter();
        // Consistency checks.
        debug_assert_eq!(cardinal_output.len(), output_width * output_height);
        debug_assert!(output_width <= MedianFilter::MAX_OUTPUT_TILE_COLS);

        let mut output_rows = cardinal_output.chunks_exact_mut(output_width);
        let first_output_row = output_rows.next().expect("output tile is empty");

        // Pivots and Counts. The "pivot" for each output column is a brightness
        // threshold close to the previous scanline's output for that column, and
        // the "count" is the number of input pixels within that output pixel's ROI
        // that are strictly below the corresponding 'pivot' value. These arrays are
        // updated as the ROI's sweep from top to bottom of the tile.
        let mut pivot = if offsets.is_empty() {
            self.solve_first_row(ordinal_input, first_output_row)
        } else {
            self.resume_first_row(ordinal_input, offsets.drain(..), first_output_row)
        };

        debug_assert_eq!(pivot.len(), output_width);
        debug_assert!(pivot.len().is_multiple_of(O::BLOCK_SIZE));

        // Every row after the first slides the windows down by one pixel, so
        // it reads the rows of the windows above it plus one more.
        let mut rows = zip(1.., ordinal_input.row_windows(self.kernel.diameter() + 2));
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
            offsets
                .extend(solutions.map(|(region, ordinal)| {
                    region.center.offset_to(self.omnigram.coord(ordinal))
                }));
        }
    }

    /// Advances pivot state and solves each column in output row `row`.
    ///
    /// Updates entering and leaving pixel counts up front, then lazily yields
    /// each column's window along with its ranked ordinal. `ordinal_input`
    /// starts at the top row of the previous output row's windows.
    fn solve_row<O: OrdinalType>(
        &self,
        ordinal_input: View<O>,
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

/// Output tile and block dimensions chosen for a kernel and ordinal type.
struct TileLayout {
    /// Width of one column of output tiles.
    tile_cols: usize,
    /// Height of one output tile.
    tile_rows: usize,
    /// Number of output rows covered by one block of vertically adjacent tiles.
    block_rows: usize,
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

    /// Selects tile and block dimensions for ordinal type `O`.
    fn tile_layout<O: OrdinalType>(&self) -> TileLayout {
        debug_assert!(self.kernel.radius <= CircularKernel::MAXIMUM_RADIUS);

        // Determine optimal output tile size
        let target_tile_size = if self.kernel.radius <= 96 { 64 } else { 56 };
        let tile_rows = O::out_tile_size_y(target_tile_size, &self.kernel);

        // Input tiles must fit byte-sized coordinates.
        let tile_cols = min(target_tile_size, 256 - self.kernel.diameter());
        let tile_cols = tile_cols - tile_cols % O::TILE_WIDTH_ALIGNMENT;

        // Blocks are stacks of tiles rather than entire columns. (The finer
        // granularity helps load-balance the work across threads.)
        let tiles_per_block = max(
            1,
            Self::TARGET_OUTPUT_PIXELS_PER_BLOCK / (tile_cols * tile_rows),
        );
        // Tiles that feed solutions forward overlap by one output row.
        let overlap = usize::from(Self::FEED_FORWARD);
        let block_rows = tiles_per_block * (tile_rows - overlap) + overlap;

        TileLayout {
            tile_cols,
            tile_rows,
            block_rows,
        }
    }

    /// Processes a block whose output width is a multiple of
    /// `O::TILE_WIDTH_ALIGNMENT` as a sequence of overlapping tiles.
    ///
    /// Passes each tile's finished rows to `write_rows`, along with the index
    /// of the first of them within the block. The shared edge row is forwarded
    /// between vertically adjacent tiles.
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
    fn process_tiles<O: OrdinalType, C: OrdinalType>(
        &self,
        input_block: View<C>,
        tile_rows: usize,
        mut write_rows: impl FnMut(usize, ChunksExact<C>),
    ) {
        let diameter = self.kernel.diameter();
        let input_cols = input_block.cols;
        let output_cols = input_cols - diameter;
        let output_block_height = input_block.rows - diameter;

        // Allocates buffers for this thread.
        let mut input_ordinal = bytemuck::zeroed_vec::<O>((tile_rows + diameter) * input_cols);
        let mut output_tile = bytemuck::zeroed_vec::<C>(tile_rows * output_cols);
        let mut sort_scratch = Vec::new();

        // Solutions forwarded from each tile's last row to the next tile.
        let mut pixel_offsets = ForwardedOffsets::new();

        // Steps down the column of tiles, processing them sequentially.
        let mut row = 0;
        while row < output_block_height {
            let out_tile_height = min(tile_rows, output_block_height - row);
            let in_tile_height = out_tile_height + diameter;
            let has_next_tile = Self::FEED_FORWARD && row + tile_rows < output_block_height;

            let input_tile = input_block.sub(row..row + in_tile_height, 0..input_cols);
            let input_ordinal = &mut input_ordinal[..in_tile_height * input_cols];
            let output_tile = &mut output_tile[..out_tile_height * output_cols];

            let omnigram = Omnigram::transform(input_tile, input_ordinal, &mut sort_scratch);

            OrdinalFilter::new(&self.kernel, 0.5, &omnigram).apply::<O>(
                View::new(input_ordinal, input_cols),
                has_next_tile,
                &mut pixel_offsets,
                output_tile,
            );

            // If not last tile in column, its last row is left to the next tile,
            // which overlaps it to process the encoded solutions.
            let written_rows = out_tile_height - usize::from(has_next_tile);
            write_rows(
                row,
                output_tile[..written_rows * output_cols].chunks_exact(output_cols),
            );
            row += written_rows;
        }
    }

    /// Processes a block of any width.
    ///
    /// Passes finished rows to `write_rows` as [`Self::process_tiles`] does.
    /// The rows may be wider than the block, with extra columns to be ignored.
    fn process_block<O: OrdinalType, C: OrdinalType>(
        &self,
        input_block: View<C>,
        tile_rows: usize,
        write_rows: impl FnMut(usize, ChunksExact<C>),
    ) {
        let diameter = self.kernel.diameter();
        let padded_input_cols =
            (input_block.cols - diameter).next_multiple_of(O::TILE_WIDTH_ALIGNMENT) + diameter;

        if padded_input_cols == input_block.cols {
            return self.process_tiles::<O, C>(input_block, tile_rows, write_rows);
        }

        // Tiles need SIMD-aligned widths, so pads the input with zeros.
        let mut input_padded = bytemuck::zeroed_vec(input_block.rows * padded_input_cols);
        for (src, dst) in zip(
            input_block.rows(),
            input_padded.chunks_exact_mut(padded_input_cols),
        ) {
            dst[..src.len()].copy_from_slice(src);
        }
        let input_padded = View::new(&input_padded, padded_input_cols);
        self.process_tiles::<O, C>(input_padded, tile_rows, write_rows);
    }

    /// Filters `input` into `output` using ordinal type `O`.
    ///
    /// Splits the output into columns of tiles, and each column into blocks of
    /// tiles. Blocks are filtered in parallel, and copy each tile into place
    /// as soon as it is finished.
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
    fn apply_array_impl<O: OrdinalType, C: OrdinalType>(&self, input: View<C>, output: &mut [C]) {
        let diameter = self.kernel.diameter();
        let (rows, cols) = (input.rows - diameter, input.cols - diameter);
        debug_assert_eq!(output.len(), rows * cols);

        let TileLayout {
            tile_cols,
            tile_rows,
            block_rows,
        } = self.tile_layout::<O>();

        // Blocks only take the lock to copy finished rows out.
        let output = Mutex::new(output);

        (0..cols)
            .into_par_iter()
            .step_by(tile_cols)
            .flat_map(|left| {
                (0..rows)
                    .into_par_iter()
                    .step_by(block_rows)
                    .map(move |top| (left, top))
            })
            .for_each(|(left, top)| {
                let block_cols = min(tile_cols, cols - left);
                let block_rows = min(block_rows, rows - top);

                // Every output region reads the same region of the padded
                // input, extended by the kernel diameter.
                let input_block = input.sub(
                    top..top + block_rows + diameter,
                    left..left + block_cols + diameter,
                );

                self.process_block::<O, C>(input_block, tile_rows, |first_row, tile_rows| {
                    let mut output = output.lock().expect("another block panicked");
                    let output_rows = output.chunks_exact_mut(cols).skip(top + first_row);
                    for (src, dst) in zip(tile_rows, output_rows) {
                        dst[left..][..block_cols].copy_from_slice(&src[..block_cols]);
                    }
                    drop(output);
                });
            });
    }

    /// Chooses the compact or exact ordinal representation for the image radius.
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>()))]
    fn apply_array<C: OrdinalType>(&self, input: View<C>, output: &mut [C]) {
        if self.kernel.radius <= Self::MAXIMUM_QUANTIZED_RADIUS {
            self.apply_array_impl::<u8, _>(input, output);
        } else {
            self.apply_array_impl::<u16, _>(input, output);
        }
    }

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
        let radius = self.kernel.radius;
        let mut out = img.buffer_like();

        if w == 0 || h == 0 {
            return out;
        }

        // Copy the image into the center of a zero-padded input array.
        let input_cols = w + self.kernel.diameter();
        let mut input_padded = bytemuck::zeroed_vec((h + self.kernel.diameter()) * input_cols);
        for (src, dst) in zip(
            img.chunks_exact(w),
            input_padded.chunks_exact_mut(input_cols).skip(radius),
        ) {
            dst[radius..][..w].copy_from_slice(src);
        }

        self.apply_array(View::new(&input_padded, input_cols), &mut out);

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
