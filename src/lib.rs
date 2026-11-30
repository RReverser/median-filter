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

/// FFI to the existing C++ implementation
#[cfg(feature = "test")]
pub mod ffi;

use arrayvec::ArrayVec;
use bytemuck::{Pod, TransparentWrapper, Zeroable};
use image::{GenericImageView, ImageBuffer, Luma};
use itertools::izip;
use rayon::prelude::*;
use std::any::type_name;
use std::cmp::{max, min};
use std::fmt::Debug;
use std::iter::{once, zip};
use std::ops::{Add, IndexMut, Range, RangeInclusive, Sub};
use wide::{i8x64, i16x16, i32x8, u32x8};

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
        // Not `chunks_exact`: the last row's chunk ends with the image, which
        // is short of a full stride when the rectangle starts mid-row.
        self.data
            .chunks(self.stride)
            .take(self.rows)
            .map(move |row| &row[..self.cols])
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
    insets: ArrayVec<u8, { Self::MAXIMUM_WINDOW }>,
}

impl CircularKernel {
    /// Maximum radius supported by the inset array.
    const MAXIMUM_RADIUS: usize = 100;

    /// Most rows or columns a window can span.
    const MAXIMUM_WINDOW: usize = 2 * Self::MAXIMUM_RADIUS + 1;

    /// Most pixels a window can cover: its whole bounding square.
    const MAXIMUM_SUPPORT: usize = Self::MAXIMUM_WINDOW.pow(2);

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

        // The bounding square, less what each row loses on both sides.
        let trimmed: usize = insets.iter().map(|&inset| usize::from(inset)).sum();
        let support = window_width.pow(2) - 2 * trimmed;

        Self {
            radius,
            threshold,
            support,
            insets,
        }
    }

    /// Iterates over each row's inclusive horizontal span through the circle.
    #[inline]
    fn row_spans(&self) -> impl Iterator<Item = KernelSpan> + '_ {
        let diameter = self.diameter();
        self.insets.iter().enumerate().map(move |(offset, &inset)| {
            let inset = usize::from(inset);
            KernelSpan {
                offset,
                extent: inset..=diameter - inset,
            }
        })
    }

    /// Creates the circular window centered on an output pixel in the tile.
    #[inline]
    fn region_at_output(&self, output: Vec2<usize>) -> CircularRegion<'_> {
        CircularRegion {
            kernel: self,
            center: TileCoord((output + Vec2([self.radius; 2])).to_bytes()),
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

/// One line of pixels through the circle.
///
/// The circle is symmetric, so this describes a row as well as a column.
struct KernelSpan {
    /// Which line this is, counting from the window's top or left edge.
    offset: usize,
    /// The first and last positions along the line that are in the circle.
    extent: RangeInclusive<usize>,
}

/// Returns the smallest range covering both.
#[inline]
fn merge_ranges(a: &RangeInclusive<usize>, b: &RangeInclusive<usize>) -> RangeInclusive<usize> {
    min(*a.start(), *b.start())..=max(*a.end(), *b.end())
}

/// Most pixels an input tile can have: each needs its own 16-bit ordinal.
const MAX_TILE_PIXELS: usize = 1 << 16;

/// Buffers a worker thread reuses from block to block.
///
/// All of them are arrays, so their lengths are part of the type, and they
/// are allocated together.
#[derive(Zeroable)]
#[zeroable(bound = "O: Zeroable")]
struct BlockScratch<O, C: OrdinalType> {
    /// Buffers for turning a tile into its ordinal form.
    tile: TileScratch<O, C>,
    /// Buffers for solving the ordinal tile.
    filter: FilterScratch<O>,
}

/// Buffers for `Omnigram::transform`.
#[derive(Zeroable)]
#[zeroable(bound = "O: Zeroable")]
struct TileScratch<O, C: OrdinalType> {
    /// The current tile's ordinal image, row by row.
    ordinal_image: [O; MAX_TILE_PIXELS],
    /// The current tile's omnigram.
    omnigram: [OmnigramItemBlock<C>; MAX_TILE_PIXELS / OrdinalBlockLayout::BLOCK_LEN],
    /// How many pixels of the tile being sorted have each value, kept zero
    /// between sorts.
    ///
    /// Each of four neighbouring pixels counts into its own lane. Neighbouring
    /// pixels are often equal, and sharing one counter would make each of
    /// them wait for the previous one's update.
    sort_counts: C::PerValue<[u32; 4]>,
    /// The next free position for each pixel value that occurs.
    sort_positions: C::PerValue<u32>,
}

/// Takes the next free position of each item's value, for a few items that
/// are placed in order.
///
/// A plain loop would read a value's position, bump it, and move on. But
/// neighbouring pixels are often equal, and then each read has to wait for
/// the previous item's write to the same entry. So this reads all positions
/// first and only then writes them back, accounting for repeats within the
/// group by hand.
#[inline]
fn next_positions<const N: usize>(
    positions: &mut impl IndexMut<usize, Output = u32>,
    values: [usize; N],
) -> [usize; N] {
    // Reads only: an item goes after the earlier items of the group that
    // share its value, which `positions` does not know about yet.
    let places = std::array::from_fn(|lane| {
        let value = values[lane];
        let earlier = values[..lane]
            .iter()
            .filter(|&&other| other == value)
            .count();
        positions[value] as usize + earlier
    });
    // Writes only, in item order, so that a repeated value ends up one past
    // its last item.
    for (value, place) in zip(values, places) {
        #[expect(clippy::cast_possible_truncation)]
        {
            positions[value] = place as u32 + 1;
        }
    }
    places
}

/// A pair of numbers along the two image axes, as `[x, y]`.
#[derive(Clone, Copy, PartialEq, Debug, Zeroable)]
#[repr(transparent)]
struct Vec2<T>([T; 2]);

impl<T> Vec2<T> {
    /// Applies `f` to both numbers.
    #[inline]
    fn map<U>(self, f: impl FnMut(T) -> U) -> Vec2<U> {
        Vec2(self.0.map(f))
    }
}

impl<T: Add<Output = T>> Add for Vec2<T> {
    type Output = Self;

    #[inline]
    fn add(self, other: Self) -> Self {
        let (Self([x, y]), Self([other_x, other_y])) = (self, other);
        Self([x + other_x, y + other_y])
    }
}

impl<T: Sub<Output = T>> Sub for Vec2<T> {
    type Output = Self;

    #[inline]
    fn sub(self, other: Self) -> Self {
        let (Self([x, y]), Self([other_x, other_y])) = (self, other);
        Self([x - other_x, y - other_y])
    }
}

impl Vec2<usize> {
    /// Narrows both numbers to bytes, which input tile limits keep
    /// tile-local positions within.
    #[inline]
    #[expect(clippy::cast_possible_truncation)]
    fn to_bytes(self) -> Vec2<u8> {
        self.map(|axis| {
            debug_assert!(u8::try_from(axis).is_ok(), "coordinate out of range");
            axis as u8
        })
    }
}

/// The position of a pixel within its input tile.
#[derive(Clone, Copy, PartialEq, Zeroable)]
#[repr(transparent)]
struct TileCoord(Vec2<u8>);

/// The position of a pixel within a window, counted from the top left corner
/// of the window's bounding square.
///
/// This is how solutions are forwarded between vertically adjacent tiles.
#[derive(Clone, Copy)]
struct PixelOffset(Vec2<u8>);

/// A circular kernel translated to one tile-local output position.
#[derive(Clone, Copy)]
struct CircularRegion<'a> {
    /// Kernel geometry defining the region's shape.
    kernel: &'a CircularKernel,
    /// Tile-local center of the output window.
    center: TileCoord,
}

impl<'a> CircularRegion<'a> {
    /// Iterates over the runs of `image` pixels covered by each row of the region.
    fn rows<'i, T: Copy>(self, image: View<'i, T>) -> impl Iterator<Item = &'i [T]> + 'i
    where
        'a: 'i,
    {
        let Vec2([left, top]) = self.corner();
        let width = self.kernel.diameter() + 1;
        let bounds = image.sub(top..top + width, left..left + width);
        zip(bounds.rows(), self.kernel.row_spans()).map(|(row, span)| &row[span.extent])
    }

    /// Returns the top left corner of the region's bounding square.
    #[inline]
    fn corner(self) -> Vec2<usize> {
        self.center
            .0
            .map(|axis| usize::from(axis) - self.kernel.radius)
    }

    /// Returns where in this window the pixel at `coord` is.
    #[inline]
    fn offset_of(self, coord: TileCoord) -> PixelOffset {
        PixelOffset((coord.0.map(usize::from) - self.corner()).to_bytes())
    }

    /// Returns the pixel at `offset` in this window.
    #[inline]
    fn coord_at(self, offset: PixelOffset) -> TileCoord {
        TileCoord((self.corner() + offset.0.map(usize::from)).to_bytes())
    }
}

/// Associates a cardinal pixel value with its source coordinate.
#[derive(Clone, Copy, Zeroable)]
#[repr(C, align(4))]
struct OmnigramItem<C> {
    pixel: C,
    coord: TileCoord,
}

unsafe impl<C: OrdinalType> Pod for OmnigramItem<C> {}

/// Defines the fixed layout shared by ordinal item blocks and pivot searches.
struct OrdinalBlockLayout;

impl OrdinalBlockLayout {
    /// Number of ordinal values stored in each block.
    const ORDINALS_PER_BLOCK: u16 = 64;

    /// Number of items stored in each block.
    const BLOCK_LEN: usize = Self::ORDINALS_PER_BLOCK as usize;
}

/// Stores one SIMD-sized range of ordinal items.
#[derive(Clone, Copy, Zeroable)]
#[repr(C, align(256))]
struct OmnigramItemBlock<C>([OmnigramItem<C>; OrdinalBlockLayout::BLOCK_LEN]);

unsafe impl<C: OrdinalType> Pod for OmnigramItemBlock<C> {}

impl<C: OrdinalType> OmnigramItemBlock<C> {
    /// Returns a bitmask of items inside the circular window centered at `(col, row)`.
    ///
    /// Bit `i` is set when item `i` lies within the squared-distance `threshold`.
    #[expect(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    fn cmp(&self, region: CircularRegion<'_>) -> u64 {
        let arr = self.0.map(|item| item.coord.0.map(i16::from).0);
        let arr: [i16x16; (OrdinalBlockLayout::BLOCK_LEN * 2) / 16] = bytemuck::must_cast(arr);

        let Vec2([col, row]) = region.center.0.map(u32::from);
        let center = u32x8::splat((row << 16) | col);
        let center = i16x16::from_ne_bytes(center.to_ne_bytes());

        let diffs = arr.map(|vec| vec - center);
        let dist_sqs = diffs.map(|vec| vec.dot(vec));

        // SIMD has greater-than but not less-than, so we do greater-then in
        // the vector here and bulk-invert all bits below.
        let threshold = region.kernel.threshold as i32;
        let outside = if cfg!(target_feature = "avx512vl") {
            // With mask registers, each group of eight items compares
            // straight into its bits; narrowing to bytes first would move
            // every mask into a vector and back. Lowest items first.
            let threshold = i32x8::splat(threshold);
            dist_sqs.iter().rev().fold(0, |mask, dist_sqs| {
                mask << 8 | u64::from(dist_sqs.simd_gt(threshold).to_bitmask())
            })
        } else {
            // Without them, it is cheaper to narrow all the comparisons to
            // bytes and take two 32-bit masks than eight 8-bit ones.
            let dist_sqs: [i32; OrdinalBlockLayout::BLOCK_LEN] = bytemuck::must_cast(dist_sqs);
            Self::bitmask(dist_sqs.map(|dist_sq| dist_sq > threshold))
        };
        !outside
    }

    /// Returns the position of the item located at `target`, if any.
    #[expect(clippy::cast_possible_truncation)]
    fn position(&self, target: TileCoord) -> Option<u16> {
        let matches = Self::bitmask(self.0.map(|item| item.coord == target));
        (matches != 0).then(|| matches.trailing_zeros() as u16)
    }

    /// Packs per-item flags into a bitmask with bit `i` set when `flags[i]` is.
    fn bitmask(flags: [bool; OrdinalBlockLayout::BLOCK_LEN]) -> u64 {
        // This weird-looking pattern is to trigger autovectorized simd
        // comparison which produces -1 for true and 0 for false.
        // If we just did i8::from(bool), then extra instruction would
        // be generated to convert -1 / 0xFF to 1.
        let flags = flags.map(|flag| -i8::from(flag));

        // As far as I can tell, there's no autovectorization support for
        // movemasks, so we'll have to do some manual SIMD here.
        i8x64::from_ne_bytes(bytemuck::must_cast(flags)).to_bitmask()
    }
}

/// Where an ordinal sits in the omnigram.
struct OrdinalInBlock<'a, C> {
    /// The block holding the ordinal.
    block: &'a OmnigramItemBlock<C>,
    /// The ordinal of the block's first item.
    block_start: u16,
    /// The ordinal's position within the block.
    index: u16,
}

/// A tile in ordinal form.
struct OrdinalTile<'s, O, C> {
    /// Maps ordinals back to pixel values and coordinates.
    omnigram: &'s Omnigram<C>,
    /// The tile's pixels replaced by their ordinals.
    image: View<'s, O>,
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
    fn block_of(&self, ordinal: u16) -> OrdinalInBlock<'_, C> {
        let index = ordinal % OrdinalBlockLayout::ORDINALS_PER_BLOCK;
        OrdinalInBlock {
            block: &self.0[usize::from(ordinal / OrdinalBlockLayout::ORDINALS_PER_BLOCK)],
            block_start: ordinal - index,
            index,
        }
    }

    /// Maps an encoded ordinal back to its cardinal pixel value.
    fn pixel<O: OrdinalType>(&self, ordinal: O) -> C {
        self.flat()[ordinal.cast_to_usize()].pixel
    }

    /// Returns the source coordinate associated with an exact ordinal.
    fn coord(&self, ordinal: u16) -> TileCoord {
        self.flat()[usize::from(ordinal)].coord
    }

    /// Finds `target` in the ordinal blocks starting at `ordinal`'s block.
    ///
    /// `ordinal` is expected to be block-aligned. Returns where the item
    /// with that coordinate is, if it appears in the remaining blocks.
    fn locate_coord_from(&self, ordinal: u16, target: TileCoord) -> Option<OrdinalInBlock<'_, C>> {
        let (_, blocks) = self.split_at_ordinal(ordinal);
        let block_starts = (ordinal..=u16::MAX).step_by(OrdinalBlockLayout::BLOCK_LEN);

        zip(block_starts, blocks).find_map(|(block_start, block)| {
            Some(OrdinalInBlock {
                block,
                block_start,
                index: block.position(target)?,
            })
        })
    }

    /// Builds an ordinal image and inverse lookup from a cardinal tile.
    ///
    /// Equal-valued pixels are ranked in raster order. Any order would give
    /// the same median within one tile, but a solution forwarded to the next
    /// tile must keep its rank there, so overlapping tiles have to agree on
    /// the relative order of the pixels they share.
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
    fn transform<'s, O: OrdinalType>(
        cardinal_input: View<C>,
        scratch: &'s mut TileScratch<O, C>,
    ) -> OrdinalTile<'s, O, C> {
        let cols = cardinal_input.cols;
        let len = cardinal_input.rows * cols;
        debug_assert!(len <= usize::from(u16::MAX) + 1);

        let TileScratch {
            ordinal_image,
            omnigram,
            sort_counts: counts,
            sort_positions: positions,
        } = scratch;

        // Every pixel gets an ordinal below, so stale contents don't matter.
        let ordinal_image = &mut ordinal_image[..len];

        // The items fill whole blocks, the last of which is padded with zeros.
        let omnigram = &mut omnigram[..len.div_ceil(OrdinalBlockLayout::BLOCK_LEN)];
        let tuples = bytemuck::must_cast_slice_mut::<_, OmnigramItem<C>>(omnigram);
        bytemuck::fill_zeroes(&mut tuples[len..]);

        // Sorts by counting: tallies every pixel value, turns the tallies
        // into the position of the first item with each value, then places
        // the items in raster order. Equal pixels thus stay in raster order.

        // Counts the pixels with each value, noting which values occur at all
        // where the type finds that worthwhile.
        let mut seen = [C::UNSEEN_VALUES; 4];
        let mut count = |lane: usize, pixel: C| {
            counts[pixel.pixel_value()][lane] += 1;
            pixel.mark_seen(&mut seen[lane]);
        };
        for pixels in cardinal_input.rows() {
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

        // Only the values that may occur need positions, and their counts
        // zeroed again for the next tile.
        let [first, rest @ ..] = seen;
        let seen = rest
            .iter()
            .fold(first, |seen, lane| merge_ranges(&seen, lane));
        let mut position = 0;
        let counts = &mut counts[seen.clone()];
        for (counts, start) in zip(&*counts, &mut positions[seen]) {
            *start = position;
            position += counts.iter().sum::<u32>();
        }
        bytemuck::fill_zeroes(counts);

        // Places the items, writing the ordinal image along the way.
        for (y, (pixels, ordinals)) in
            zip(cardinal_input.rows(), ordinal_image.chunks_exact_mut(cols)).enumerate()
        {
            let mut place = |x: usize, pixel: C, position: usize, ordinal: &mut O| {
                let coord = TileCoord(Vec2([x, y]).to_bytes());
                tuples[position] = OmnigramItem { pixel, coord };
                #[expect(clippy::cast_possible_truncation)]
                {
                    *ordinal = O::cast_from_u16(position as u16);
                }
            };
            let (quads, rest) = pixels.as_chunks::<4>();
            let (ordinal_quads, ordinal_rest) = ordinals.as_chunks_mut::<4>();
            for (quad_index, (quad, ordinals)) in zip(quads, ordinal_quads).enumerate() {
                let places = next_positions(positions, quad.map(C::pixel_value));
                for (lane, (&pixel, position, ordinal)) in izip!(quad, places, ordinals).enumerate()
                {
                    place(4 * quad_index + lane, pixel, position, ordinal);
                }
            }
            for (x, (&pixel, ordinal)) in zip(4 * quads.len().., zip(rest, ordinal_rest)) {
                let [position] = next_positions(positions, [pixel.pixel_value()]);
                place(x, pixel, position, ordinal);
            }
        }

        OrdinalTile {
            omnigram: Self::wrap_ref(omnigram),
            image: View::new(ordinal_image, cols),
        }
    }
}

/// Tracks an ordinal threshold and the number of window values below it.
#[derive(Default, Debug, Clone, Copy)]
struct Pivot<O: OrdinalType> {
    /// Ordinal threshold that approximates the window's ranked value.
    value: O,
    /// Number of window values strictly below `value`.
    count: u16,
}

/// The solution for one output pixel, with the pivot it leaves its column.
struct SolvedColumn<O: OrdinalType> {
    /// Exact ordinal of the window's ranked value.
    ordinal: u16,
    /// Block-aligned pivot state for solving the pixel below.
    pivot: Pivot<O>,
}

/// The solution for one output pixel.
struct SolvedPixel<'a> {
    /// The pixel's window.
    region: CircularRegion<'a>,
    /// Exact ordinal of the window's ranked value.
    ordinal: u16,
}

/// Selects a traversal direction for searching the compound histogram.
///
/// The `FindRank()` implementation is templated by this direction.
#[derive(Clone, Copy, Debug, PartialEq)]
enum SearchDirection {
    Upward,
    Downward,
}

/// One column's pivot, borrowed from wherever its fields are stored.
struct PivotMut<'a, O> {
    value: &'a mut O,
    count: &'a mut u16,
}

/// Buffers for `OrdinalFilter::apply`.
#[derive(Zeroable)]
struct FilterScratch<O> {
    /// Pivot value of each output column.
    pivot_values: [O; MedianFilter::MAX_OUTPUT_TILE_COLS],
    /// Pivot count of each output column.
    pivot_counts: [u16; MedianFilter::MAX_OUTPUT_TILE_COLS],
    /// Buffers for solving a first row from scratch.
    first_row: FirstRowScratch<O>,
}

/// The pixels of one kernel row that change when a window steps right.
#[derive(Clone, Copy, Zeroable)]
struct StepPixels<O> {
    /// The pixel that leaves the window on its left edge.
    left: O,
    /// The pixel that enters the window on its right edge.
    right: O,
}

impl<O: OrdinalType> StepPixels<O> {
    /// Returns how this step changes the number of the window's pixels in
    /// this kernel row that are below `pivot`.
    #[inline]
    fn count_change(&self, pivot: O) -> i16 {
        i16::from(self.right < pivot) - i16::from(self.left < pivot)
    }
}

/// Buffers for `OrdinalFilter::solve_first_row`.
#[derive(Zeroable)]
struct FirstRowScratch<O> {
    /// For each step right along the first output row, the pixels that
    /// change, one kernel row after another.
    transposed: [StepPixels<O>; MAX_TRANSPOSED_PIXELS],
    /// Pixels of the first window, for selecting its ranked value.
    first_window: [O; CircularKernel::MAXIMUM_SUPPORT],
}

/// Rows of transposed pixels are padded to this many pixels.
const TRANSPOSED_ROW_ALIGNMENT: usize = 16;

/// Most pixels `OrdinalFilter::transpose_first_rows` can move to one side.
///
/// Each output column takes a padded row of at most `diameter + 16` pixels,
/// and there are at most `256 - diameter` output columns; the product peaks
/// where the two are equal.
const MAX_TRANSPOSED_PIXELS: usize = (256 + TRANSPOSED_ROW_ALIGNMENT).pow(2) / 4;

/// Pivots of a tile's output columns, with values and counts kept apart so
/// that updating the counts vectorises.
struct Pivots<'a, O> {
    values: &'a mut [O],
    counts: &'a mut [u16],
}

impl<O: OrdinalType> Pivots<'_, O> {
    /// Sets every column's pivot.
    fn store(&mut self, pivots: impl Iterator<Item = Pivot<O>>) {
        let stored = izip!(&mut *self.values, &mut *self.counts, pivots)
            .map(|(value, count, pivot)| (*value, *count) = (pivot.value, pivot.count))
            .count();
        debug_assert_eq!(stored, self.values.len());
    }

    fn iter_mut(&mut self) -> impl Iterator<Item = PivotMut<'_, O>> {
        zip(&mut *self.values, &mut *self.counts).map(|(value, count)| PivotMut { value, count })
    }

    /// Updates below-pivot counts while circular windows advance one row.
    ///
    /// Adds entering pixels and removes leaving pixels for each output column.
    ///
    /// `ordinal_input` starts at the top row of the windows being left.
    #[tracing::instrument(level = "debug", skip_all, fields(O = type_name::<O>()))]
    fn update_counts(&mut self, ordinal_input: View<O>, kernel: &CircularKernel) {
        let pivot_len = self.values.len();

        // The circle is symmetric, so its row spans double as column spans.
        for KernelSpan {
            offset: col,
            extent,
        } in kernel.row_spans()
        {
            let leaving = &ordinal_input.row(*extent.start())[col..][..pivot_len];
            let entering = &ordinal_input.row(*extent.end() + 1)[col..][..pivot_len];

            for (count, value, leaving, entering) in
                izip!(&mut *self.counts, &*self.values, leaving, entering)
            {
                *count = count
                    .wrapping_add_signed(i16::from(entering < value) - i16::from(leaving < value));
            }
        }
    }
}

impl<O: OrdinalType> PivotMut<'_, O> {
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
    /// Borrows the fields the same way a column of `Pivots` does.
    const fn as_mut(&mut self) -> PivotMut<'_, O> {
        PivotMut {
            value: &mut self.value,
            count: &mut self.count,
        }
    }
}

/// Defines storage conversions and window operations for ordinal encodings.
trait OrdinalType: 'static + Pod + Default + image::Primitive + Sync + Send {
    /// Number of distinct values of this type when it holds a pixel.
    const PIXEL_VALUES: usize = 1 << (8 * size_of::<Self>());

    /// Returns this pixel value as an index below `PIXEL_VALUES`.
    fn pixel_value(self) -> usize;

    /// An array with one `T` per possible pixel value.
    type PerValue<T: Zeroable>: Zeroable
        + IndexMut<usize, Output = T>
        + IndexMut<RangeInclusive<usize>, Output = [T]>;

    /// The pixel values a tile is taken to use before any pixel is seen:
    /// none for a type that tracks them with `mark_seen`, all for a type
    /// with too few values for that to pay off.
    const UNSEEN_VALUES: RangeInclusive<usize>;

    /// Widens `seen` to include this pixel value, if this type tracks them.
    fn mark_seen(self, seen: &mut RangeInclusive<usize>);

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
        window: &mut [Self; CircularKernel::MAXIMUM_SUPPORT],
    ) -> SolvedColumn<Self>;

    /// Rebuilds a column's solution and pivot state from a forwarded pixel.
    ///
    /// `solution` is this encoding's ordinal for the pixel at `target`, which
    /// the previous tile found to be the `rank`th value of `region`. Returns
    /// its exact ordinal with an aligned pivot and matching count.
    fn incorporate_forwarded_solution<C: OrdinalType>(
        solution: Self,
        target: TileCoord,
        rank: u16,
        omnigram: &Omnigram<C>,
        region: CircularRegion<'_>,
    ) -> SolvedColumn<Self>;

    /// Selects the output tile height for a tile width and kernel radius.
    ///
    /// Quantized `u8` ordinal tiles are limited to 16,384 input pixels.
    fn out_tile_size_y(x: usize, _kernel: &CircularKernel) -> usize {
        x
    }
}

impl OrdinalType for u8 {
    const ORDINAL_SHIFT: usize = 6;

    #[inline]
    fn pixel_value(self) -> usize {
        usize::from(self)
    }

    type PerValue<T: Zeroable> = [T; Self::PIXEL_VALUES];

    const UNSEEN_VALUES: RangeInclusive<usize> = 0..=Self::PIXEL_VALUES - 1;

    #[inline]
    fn mark_seen(self, _seen: &mut RangeInclusive<usize>) {}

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
        _window: &mut [Self; CircularKernel::MAXIMUM_SUPPORT],
    ) -> SolvedColumn<Self> {
        // Makes a histogram of the top left circular ROI.
        let mut hist = [0u16; 256];
        for &value in region.rows(ordinal_input).flatten() {
            hist[usize::from(value)] += 1;
        }

        // Scans the histogram to find the index of the 'rank'th value.
        let mut upto = 0;
        let pivot = zip(0.., hist)
            .find_map(|(value, in_bin)| {
                let count = upto;
                upto += in_bin;
                (upto >= rank).then_some(Pivot { value, count })
            })
            .unwrap_or_default();

        // A quantized value covers exactly one block of the omnigram, so the
        // exact solution is the window's member of the pivot's block that
        // makes up the rest of the rank.
        let OrdinalInBlock {
            block, block_start, ..
        } = omnigram.block_of(pivot.value.cast_to_u16());
        let ordinal = block_start + nth_bit_pos_pdep(block.cmp(region), rank - pivot.count);

        SolvedColumn { ordinal, pivot }
    }

    /// Resolves a forwarded quantized solution against its source coordinate.
    ///
    /// Returns the exact ordinal and the corrected quantized pivot count.
    #[tracing::instrument(level = "debug", skip_all, fields(Self = type_name::<Self>()))]
    fn incorporate_forwarded_solution<C: OrdinalType>(
        solution: Self,
        target: TileCoord,
        rank: u16,
        omnigram: &Omnigram<C>,
        region: CircularRegion<'_>,
    ) -> SolvedColumn<Self> {
        // The quantized ordinal is already a block-aligned pivot, but only
        // approximates the solution: the exact ordinal is somewhere in the
        // pivot's block, and is found by searching the omnigram for the
        // forwarded coordinate.
        let OrdinalInBlock {
            block,
            block_start,
            index,
        } = omnigram
            .locate_coord_from(solution.cast_to_u16(), target)
            .unwrap_or_else(|| unreachable!());

        // The window values below the pivot are those below the solution,
        // less the ones that share its block.
        let below_in_block = block.cmp(region) & !(u64::MAX << index);

        SolvedColumn {
            ordinal: block_start + index,
            pivot: Pivot {
                value: solution,
                count: rank - 1 - count_ones(below_in_block),
            },
        }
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
    #[inline]
    fn pixel_value(self) -> usize {
        usize::from(self)
    }

    type PerValue<T: Zeroable> = [T; Self::PIXEL_VALUES];

    // Empty, and widens to the first value merged into it.
    const UNSEEN_VALUES: RangeInclusive<usize> = RangeInclusive::new(usize::MAX, 0);

    #[inline]
    fn mark_seen(self, seen: &mut RangeInclusive<usize>) {
        let value = self.pixel_value();
        *seen = merge_ranges(seen, &(value..=value));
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
        window: &mut [Self; CircularKernel::MAXIMUM_SUPPORT],
    ) -> SolvedColumn<Self> {
        // Gathers pixels from the top left circular ROI.
        let pixels = region.rows(ordinal_input).flatten();
        let len = zip(&mut *window, pixels)
            .map(|(dst, &pixel)| *dst = pixel)
            .count();
        let top_left_pixels = &mut window[..len];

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

        SolvedColumn {
            ordinal: ordinal_output,
            pivot: Pivot {
                value: pivot_val,
                count,
            },
        }
    }

    /// Incorporates a forwarded exact solution into the next tile's pivot state.
    ///
    /// Returns the original solution with an aligned pivot and corrected count.
    #[tracing::instrument(level = "debug", skip_all, fields(Self = type_name::<Self>()))]
    fn incorporate_forwarded_solution<C: OrdinalType>(
        solution: Self,
        _target: TileCoord,
        rank: u16,
        omnigram: &Omnigram<C>,
        region: CircularRegion<'_>,
    ) -> SolvedColumn<Self> {
        // The ordinal is exact, so it is the solution; all that's left is to
        // move the pivot to a block boundary for SIMD-friendliness.
        let below_solution = rank - 1;
        let OrdinalInBlock {
            block,
            block_start,
            index: ordinal_in_block,
        } = omnigram.block_of(solution);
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

        SolvedColumn {
            ordinal: solution,
            pivot,
        }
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
    fn transpose_first_rows<'s, O: OrdinalType>(
        &self,
        ordinal_input: View<O>,
        transposed: &'s mut [StepPixels<O>; MAX_TRANSPOSED_PIXELS],
    ) -> impl Iterator<Item = &'s [StepPixels<O>]> {
        // Padded with zeros, which count equally on both sides, so that
        // sums over the transposed rows need no scalar remainder.
        let kernel_width_ceil =
            (self.kernel.diameter() + 1).next_multiple_of(TRANSPOSED_ROW_ALIGNMENT);

        // One step per output column after the first.
        let steps = ordinal_input.cols - self.kernel.diameter() - 1;
        let transposed = &mut transposed[..steps * kernel_width_ceil];
        bytemuck::fill_zeroes(transposed);

        // The first window sits in the tile's corner, so the kernel's rows and
        // spans are the tile's.
        for (row, span) in zip(ordinal_input.rows(), self.kernel.row_spans()) {
            let (left_start, right_start) = span.extent.into_inner();

            // Each step drops the previous window's left pixel in this row
            // and takes in its own right pixel.
            let left = &row[left_start..][..steps];
            let right = &row[right_start + 1..][..steps];

            // Shears/transposes the row into the buffer.
            for (&left, &right, dst) in
                izip!(left, right, transposed.chunks_exact_mut(kernel_width_ceil))
            {
                dst[span.offset] = StepPixels { left, right };
            }
        }

        transposed.chunks_exact(kernel_width_ceil)
    }

    /// Produces the first output row and initializes each column's pivot state.
    ///
    /// Later rows reuse those pivots as the circular window moves downward.
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
    fn solve_first_row<O: OrdinalType>(
        &self,
        ordinal_input: View<O>,
        cardinal_output: &mut [C],
        pivots: &mut Pivots<'_, O>,
        scratch: &mut FirstRowScratch<O>,
    ) {
        let FirstRowScratch {
            transposed,
            first_window,
        } = scratch;

        let (first_output, rest_output) = cardinal_output
            .split_first_mut()
            .expect("output tile is empty");

        let first_region = self.kernel.region_at_output(Vec2([0, 0]));
        let SolvedColumn {
            ordinal: ordinal_output,
            pivot: mut cur_pivot,
        } = O::solve_first_pixel(
            ordinal_input,
            self.rank,
            self.omnigram,
            first_region,
            first_window,
        );

        *first_output = self.omnigram.pixel(ordinal_output);

        // Rearranges the pixels in the top 'kernel_width' rows.
        let transposed = self.transpose_first_rows(ordinal_input, transposed);

        // Walks across the row, updating pivot and count for each output pixel:
        // each step drops the previous column's left pixels and adds its own
        // right pixels.
        let first_pivot = once(cur_pivot);
        let steps =
            izip!(1.., rest_output, transposed).map(|(col, cardinal_output, transposed)| {
                let count_diff = transposed
                    .iter()
                    .map(|pixels| pixels.count_change(cur_pivot.value))
                    .sum::<i16>();

                cur_pivot.count = cur_pivot.count.wrapping_add_signed(count_diff);

                let region = self.kernel.region_at_output(Vec2([col, 0]));
                let ordinal_output =
                    cur_pivot
                        .as_mut()
                        .search_up_down(region, self.rank, self.omnigram);

                *cardinal_output = self.omnigram.pixel(ordinal_output);

                cur_pivot
            });

        pivots.store(first_pivot.chain(steps));
    }

    /// Produces the first output row and each column's pivot state from the
    /// solutions the previous tile forwarded for its overlapping last row.
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
    fn resume_first_row<O: OrdinalType>(
        &self,
        ordinal_input: View<O>,
        offsets: impl Iterator<Item = PixelOffset>,
        cardinal_output: &mut [C],
        pivots: &mut Pivots<'_, O>,
    ) {
        let resumed = izip!(0.., cardinal_output, offsets).map(|(col, cardinal_output, offset)| {
            let region = self.kernel.region_at_output(Vec2([col, 0]));
            let target = region.coord_at(offset);
            let Vec2([target_x, target_y]) = target.0.map(usize::from);

            let SolvedColumn {
                ordinal: ordinal_output,
                pivot,
            } = O::incorporate_forwarded_solution(
                ordinal_input.row(target_y)[target_x],
                target,
                self.rank,
                self.omnigram,
                region,
            );

            *cardinal_output = self.omnigram.pixel(ordinal_output);

            pivot
        });

        pivots.store(resumed);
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
    /// `cardinal_output` holds the output rows, each narrower than the input by
    /// the kernel diameter.
    ///
    /// Non-empty `offsets` hold the first row's solutions as forwarded by the
    /// previous tile. When `has_next_tile` is set, the input extends one row
    /// further down, and that row's solutions are forwarded through `offsets`
    /// instead of being written; otherwise `offsets` are left empty.
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
    fn apply<O: OrdinalType>(
        self,
        ordinal_input: View<O>,
        has_next_tile: bool,
        offsets: &mut ForwardedOffsets,
        cardinal_output: &mut [&mut [C]],
        scratch: &mut FilterScratch<O>,
    ) {
        let output_width = ordinal_input.cols - self.kernel.diameter();
        // Consistency checks.
        debug_assert_eq!(
            ordinal_input.rows,
            cardinal_output.len() + usize::from(has_next_tile) + self.kernel.diameter()
        );
        debug_assert!(output_width <= MedianFilter::MAX_OUTPUT_TILE_COLS);

        let mut output_rows = cardinal_output.iter_mut().map(|row| &mut **row);
        let first_output_row = output_rows.next().expect("output tile is empty");
        debug_assert_eq!(first_output_row.len(), output_width);

        // Pivots and Counts. The "pivot" for each output column is a brightness
        // threshold close to the previous scanline's output for that column, and
        // the "count" is the number of input pixels within that output pixel's ROI
        // that are strictly below the corresponding 'pivot' value. These arrays are
        // updated as the ROI's sweep from top to bottom of the tile.
        let mut pivot = Pivots {
            values: &mut scratch.pivot_values[..output_width],
            counts: &mut scratch.pivot_counts[..output_width],
        };
        if offsets.is_empty() {
            let scratch = &mut scratch.first_row;
            self.solve_first_row(ordinal_input, first_output_row, &mut pivot, scratch);
        } else {
            let offsets = offsets.drain(..);
            self.resume_first_row(ordinal_input, offsets, first_output_row, &mut pivot);
        }

        // Every row after the first slides the windows down by one pixel, so
        // it reads the rows of the windows above it plus one more.
        let mut rows = zip(1.., ordinal_input.row_windows(self.kernel.diameter() + 2));

        {
            let _span = tracing::debug_span!("process_main_rows").entered();
            // Output rows first: once they run out, the next window is left
            // for the forwarded row below.
            for (cardinal_output, (row, ordinal_input)) in zip(output_rows, rows.by_ref()) {
                let solutions = self.solve_row(ordinal_input, row, &mut pivot);
                for (cardinal_output, solved) in zip(cardinal_output, solutions) {
                    *cardinal_output = self.omnigram.pixel(solved.ordinal);
                }
            }
        }

        // If this is not the last tile in the column, finds the offset of the
        // solution for each pixel of the row below, the next tile's first.
        if has_next_tile {
            let _span = tracing::debug_span!("process_last_row_offsets").entered();
            let (row, ordinal_input) = rows.next().expect("tile has no row to forward");
            let solutions = self.solve_row(ordinal_input, row, &mut pivot);
            offsets.extend(solutions.map(|SolvedPixel { region, ordinal }| {
                region.offset_of(self.omnigram.coord(ordinal))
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
        pivot: &mut Pivots<'_, O>,
    ) -> impl Iterator<Item = SolvedPixel<'a>> {
        pivot.update_counts(ordinal_input, self.kernel);

        zip(0.., pivot.iter_mut()).map(move |(col, pivot)| {
            let region = self.kernel.region_at_output(Vec2([col, row]));
            SolvedPixel {
                region,
                ordinal: pivot.search_up_down(region, self.rank, self.omnigram),
            }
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
    /// Number of output rows one tile solves, including the one it may
    /// forward to the next tile instead of writing.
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
        // A tile that feeds solutions forward leaves its last row to the next.
        let block_rows = tiles_per_block * (tile_rows - usize::from(Self::FEED_FORWARD));

        TileLayout {
            tile_cols,
            tile_rows,
            block_rows,
        }
    }

    /// Processes a block as a sequence of overlapping tiles.
    ///
    /// Writes into `output_rows`, the block's part of each output row. The
    /// shared edge row is forwarded between vertically adjacent tiles.
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
    fn process_block<O: OrdinalType, C: OrdinalType>(
        &self,
        input_block: View<C>,
        tile_rows: usize,
        output_rows: &mut [&mut [C]],
        scratch: &mut BlockScratch<O, C>,
    ) {
        let diameter = self.kernel.diameter();
        debug_assert_eq!(input_block.rows, output_rows.len() + diameter);

        // Solutions forwarded from each tile to the next: a tile also solves
        // the first row of the tile below it, which starts from those.
        let mut pixel_offsets = ForwardedOffsets::new();
        let overlap = usize::from(Self::FEED_FORWARD);

        // Steps down the column of tiles, processing them sequentially.
        let written_rows = tile_rows - overlap;
        let block_rows = output_rows.len();
        for (top, output_tile) in zip(
            (0..).step_by(written_rows),
            output_rows.chunks_mut(written_rows),
        ) {
            let has_next_tile = Self::FEED_FORWARD && top + written_rows < block_rows;
            let solved_rows = output_tile.len() + usize::from(has_next_tile);

            let input_tile =
                input_block.sub(top..top + solved_rows + diameter, 0..input_block.cols);
            let tile = Omnigram::transform(input_tile, &mut scratch.tile);

            OrdinalFilter::new(&self.kernel, 0.5, tile.omnigram).apply::<O>(
                tile.image,
                has_next_tile,
                &mut pixel_offsets,
                output_tile,
                &mut scratch.filter,
            );
        }
    }

    /// Filters `input` into `output` using ordinal type `O`.
    ///
    /// Splits the output into bands of rows, and each band into blocks of
    /// tiles side by side. Both levels run in parallel, and every block
    /// writes straight into its part of the output.
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
    fn apply_array_impl<O: OrdinalType, C: OrdinalType>(&self, input: View<C>, output: &mut [C]) {
        let diameter = self.kernel.diameter();
        let cols = input.cols - diameter;
        debug_assert_eq!(output.len(), (input.rows - diameter) * cols);

        let TileLayout {
            tile_cols,
            tile_rows,
            block_rows,
        } = self.tile_layout::<O>();

        output
            .par_chunks_mut(block_rows * cols)
            .enumerate()
            .for_each_init(
                // Each block's piece of every row in a band, block after
                // block; kept between bands for its allocation.
                Vec::<&mut [C]>::new,
                |pieces, (band, output_band)| {
                    let top = band * block_rows;
                    let rows = output_band.len() / cols;

                    pieces.clear();
                    pieces.resize_with(cols.div_ceil(tile_cols) * rows, Default::default);
                    for (row, output_row) in output_band.chunks_exact_mut(cols).enumerate() {
                        for (block, piece) in output_row.chunks_mut(tile_cols).enumerate() {
                            pieces[block * rows + row] = piece;
                        }
                    }

                    pieces.par_chunks_mut(rows).enumerate().for_each_init(
                        bytemuck::zeroed_box::<BlockScratch<O, C>>,
                        |scratch, (block, output_rows)| {
                            let left = block * tile_cols;
                            // Every output region reads the same region of the
                            // padded input, extended by the kernel diameter.
                            let width = min(tile_cols, cols - left);
                            let input_block = input
                                .sub(top..top + rows + diameter, left..left + width + diameter);
                            self.process_block::<O, C>(
                                input_block,
                                tile_rows,
                                output_rows,
                                scratch,
                            );
                        },
                    );
                },
            );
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
