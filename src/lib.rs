// Copyright 2025-2026 Ingvar Stepanyan
// Copyright 2025 Google LLC
//
// Ported to Rust from Google's C++ implementation and modified by
// Ingvar Stepanyan.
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

//! A fast circular-window median filter for 8- and 16-bit grayscale images,
//! implementing Ben Weiss's [Fast Isotropic Median Filtering] (SIGGRAPH 2025).
//!
//! ```no_run
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let image = image::open("photo.png")?.to_luma8(); // or `to_luma16`
//! let filtered = median_filter::median_filter(&image, 25)?;
//! filtered.save("filtered.png")?;
//! # Ok(())
//! # }
//! ```
//!
//! # How it works
//!
//! The image is split into tiles, which are filtered in parallel. Each tile's
//! pixels are sorted, which reversibly transforms the tile to an "ordinal"
//! space, where every pixel value is unique, and gives the list of the tile's
//! coordinates in order of value. A window's histogram is then a bitmask over
//! that list, set where a coordinate falls inside the window, and the median
//! is where the count of set bits reaches half the window's area.
//!
//! Rather than count from the start for every output pixel, the window slides
//! down a row at a time, and the search starts from the previous median: only
//! the pixels that leave and enter the window change its rank. For instance,
//! if it was 50th of the 99 values in one window and is 45th in the next, the
//! search continues upward through the list for 5 more. Several adjacent
//! columns are processed together this way. Finally, the ordinals are
//! transformed back into pixel values.
//!
//! [Fast Isotropic Median Filtering]: https://doi.org/10.1145/3721238.3730763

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

/// JavaScript bindings
#[cfg(target_arch = "wasm32")]
pub mod wasm;

use bytemuck::{Pod, Zeroable};
use image::{GenericImageView, ImageBuffer, Luma};
use itertools::izip;
use rayon::prelude::*;
use std::any::type_name;
use std::cmp::{max, min};
use std::error::Error;
use std::fmt::{self, Debug};
use std::iter::{once, zip};
use std::marker::PhantomData;
use std::ops::{Add, IndexMut, Range, RangeFull, RangeInclusive, Sub};
use std::ptr::NonNull;
use wide::{i16x32, u8x64, u16x8, u16x16, u16x32};

#[expect(clippy::cast_possible_truncation)]
const fn count_ones(x: u64) -> u16 {
    x.count_ones() as u16
}

/// How to find the position of a mask's `n`th set bit on this processor.
///
/// One `pdep` where the processor has a fast one. Zen 1 and 2 report BMI2,
/// but run `pdep` in microcode for up to hundreds of cycles, so they, and
/// targets without BMI2, take `nth_bit_pos_broadword` instead. The
/// processor is asked once per filter, and the answer passed down by value.
#[derive(Clone, Copy)]
struct BitSelect {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    fast_pdep: bool,
}

impl BitSelect {
    /// Asks the processor which way is faster.
    #[cfg_attr(
        not(all(target_arch = "x86_64", target_feature = "bmi2")),
        allow(
            clippy::missing_const_for_fn,
            reason = "there is nothing to ask without BMI2"
        )
    )]
    fn detect() -> Self {
        Self {
            #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
            fast_pdep: Self::has_fast_pdep(),
        }
    }

    /// Whether this processor runs `pdep` in hardware rather than microcode.
    ///
    /// Microcode runs it on AMD's family 17h, which is Zen, Zen+ and Zen 2,
    /// and on Hygon's family 18h, Dhyana, which licenses Zen. AMD's later
    /// families and every other vendor's processors with BMI2 run it in
    /// hardware.
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    fn has_fast_pdep() -> bool {
        use std::arch::x86_64::__cpuid;

        // Leaf 0 names the vendor in `ebx`, `edx` and `ecx`, in that order.
        let leaf = __cpuid(0);
        let vendor: [u8; 12] = bytemuck::must_cast([leaf.ebx, leaf.edx, leaf.ecx]);
        let microcoded = match &vendor {
            b"AuthenticAMD" => 0x17,
            b"HygonGenuine" => 0x18,
            _ => return true,
        };

        // Leaf 1 gives the family in `eax`: bits 8 to 11, plus bits 20 to 27
        // when bits 8 to 11 read 0xF, as on every AMD and Hygon processor
        // since family 0Fh.
        let signature = __cpuid(1).eax;
        let base = signature >> 8 & 0xF;
        let family = if base == 0xF {
            base + (signature >> 20 & 0xFF)
        } else {
            base
        };
        family != microcoded
    }

    /// Returns the bit position of the one-based `n`th set bit in `mask`.
    #[inline]
    #[cfg_attr(
        not(all(target_arch = "x86_64", target_feature = "bmi2")),
        allow(clippy::unused_self, reason = "there is only one way without BMI2")
    )]
    fn nth(self, mask: u64, n: u16) -> u16 {
        debug_assert!((1..=mask.count_ones()).contains(&u32::from(n)));
        #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
        if self.fast_pdep {
            // SAFETY: the `cfg` above guarantees BMI2.
            let bit = unsafe { std::arch::x86_64::_pdep_u64(1 << (n - 1), mask) };
            #[expect(
                clippy::cast_possible_truncation,
                reason = "a bit position is below 64"
            )]
            return bit.trailing_zeros() as u16;
        }
        nth_bit_pos_broadword(mask, n)
    }
}

/// Returns the bit position of the one-based `n`th set bit in `mask`,
/// without `pdep` or a population count instruction, and without branches.
///
/// Vigna's broadword select ("Broadword implementation of rank/select
/// queries", 2008): adds up the set bits of each byte, and of each byte
/// with those below it, in one register; finds the byte holding the bit by
/// comparing all eight sums at once; then looks the bit up within it.
#[inline]
#[expect(clippy::cast_possible_truncation, reason = "positions are below 64")]
const fn nth_bit_pos_broadword(mask: u64, n: u16) -> u16 {
    /// One in every byte.
    const BYTE_ONES: u64 = u64::from_ne_bytes([1; 8]);
    /// For each byte value and each rank below 8, the position of the set
    /// bit with that rank, counting from zero.
    const IN_BYTE: [[u8; 8]; 256] = {
        let mut table = [[0; 8]; 256];
        let mut byte = 0;
        while byte < 256 {
            let mut rank = 0;
            let mut bit: u8 = 0;
            while bit < 8 {
                if byte >> bit & 1 == 1 {
                    table[byte][rank] = bit;
                    rank += 1;
                }
                bit += 1;
            }
            byte += 1;
        }
        table
    };

    let rank = n as u64 - 1;
    // Set bits per pair, nibble and byte of `mask`.
    let pairs = mask - ((mask >> 1) & 0x5555_5555_5555_5555);
    let nibbles = (pairs & 0x3333_3333_3333_3333) + ((pairs >> 2) & 0x3333_3333_3333_3333);
    let bytes = (nibbles + (nibbles >> 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    // Byte `i` of this holds the set bits of bytes `0..=i`.
    let sums = bytes.wrapping_mul(BYTE_ONES);
    // The top bit of byte `i` is set where those number at most `rank`: the
    // bytes wholly below the one sought.
    let below = (((rank * BYTE_ONES) | (BYTE_ONES << 7)) - sums) & (BYTE_ONES << 7);
    // Eight times how many there are: the sought byte's first bit.
    let shift = ((below >> 7).wrapping_mul(BYTE_ONES) >> 53) & !7;
    // The rank within that byte, below 8 since the byte holds the bit.
    let in_byte = rank - ((sums << 8) >> shift & 0xFF);
    shift as u16 + IN_BYTE[(mask >> shift & 0xFF) as usize][in_byte as usize & 7] as u16
}

/// Borrows a rectangle of a row-major image, each row of which is a slice.
#[derive(Clone, Copy)]
struct View<'a, T> {
    /// The image's pixels from the rectangle's first one to its last: empty
    /// without rows, and otherwise `(rows - 1) * stride + cols` long, with
    /// `cols <= stride`. Every row below `rows` therefore lies within it.
    data: &'a [T],
    /// Distance in `data` between the starts of consecutive rows.
    stride: usize,
    rows: usize,
    cols: usize,
}

impl<'a, T: Copy> View<'a, T> {
    /// Views all of `data` as rows of `cols` pixels.
    fn new(data: &'a [T], cols: usize) -> Self {
        let rows = data.len() / cols;
        Self {
            data: &data[..rows * cols],
            stride: cols,
            rows,
            cols,
        }
    }

    /// Returns row `y` of the rectangle.
    fn row(self, y: usize) -> &'a [T] {
        assert!(y < self.rows);
        let start = y * self.stride;
        // SAFETY: `data` holds every row below `rows` in full.
        unsafe { self.data.get_unchecked(start..start + self.cols) }
    }

    /// Iterates over the rectangle's rows from top to bottom.
    fn rows(self) -> impl ExactSizeIterator<Item = &'a [T]> {
        (0..self.rows).map(move |y| self.row(y))
    }

    /// Narrows the view to the given rows and columns.
    fn sub(self, rows: Range<usize>, cols: Range<usize>) -> Self {
        assert!(rows.start <= rows.end);
        assert!(rows.end <= self.rows);
        assert!(cols.start <= cols.end);
        assert!(cols.end <= self.cols);
        let start = rows.start * self.stride + cols.start;
        let len = if rows.is_empty() {
            0
        } else {
            (rows.len() - 1) * self.stride + cols.len()
        };
        Self {
            data: &self.data[start..][..len],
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

/// A rectangle of an image surrounded by a border of zeros, as if the image
/// had been copied into the middle of a larger zeroed one.
///
/// Positions are those in that larger image.
#[derive(Clone, Copy)]
struct PaddedView<'a, T> {
    image: View<'a, T>,
    /// Width of the zero border on every side.
    border: usize,
    top: usize,
    left: usize,
    rows: usize,
    cols: usize,
}

/// A row of a `PaddedView`: `before` zeros, then pixels of the image, then
/// zeros up to the rectangle's width.
#[derive(Clone, Copy)]
struct PaddedRow<'a, T> {
    before: usize,
    pixels: &'a [T],
}

impl<'a, T: Copy> PaddedView<'a, T> {
    /// Views all of `image` with a border of `border` zeros.
    const fn new(image: View<'a, T>, border: usize) -> Self {
        Self {
            image,
            border,
            top: 0,
            left: 0,
            rows: image.rows + 2 * border,
            cols: image.cols + 2 * border,
        }
    }

    /// Narrows the view to the given rows and columns.
    fn sub(self, rows: Range<usize>, cols: Range<usize>) -> Self {
        assert!(rows.start <= rows.end);
        assert!(rows.end <= self.rows);
        assert!(cols.start <= cols.end);
        assert!(cols.end <= self.cols);
        Self {
            top: self.top + rows.start,
            left: self.left + cols.start,
            rows: rows.len(),
            cols: cols.len(),
            ..self
        }
    }

    /// How many of the rectangle's pixels lie in the image; the rest are the
    /// border's zeros.
    ///
    /// Counted from the rectangle's position rather than over its rows,
    /// which leaves the compiler a loop of row bounds checks to vectorise.
    fn image_pixels(self) -> usize {
        // How much of `start..start + len` lies in the image's `extent`.
        let overlap = |start: usize, len: usize, extent: usize| {
            let image = self.border..self.border + extent;
            min(start + len, image.end).saturating_sub(max(start, image.start))
        };
        overlap(self.top, self.rows, self.image.rows)
            * overlap(self.left, self.cols, self.image.cols)
    }

    /// Splits the rectangle into its rows above the image, those that cross
    /// it, and those below.
    fn split(self) -> PaddedRows<'a, T> {
        // How much of `start..start + len` lies in the image's `extent`, as
        // a range of the image's own positions.
        let overlap = |start: usize, len: usize, extent: usize| {
            let first = max(start, self.border);
            let end = min(start + len, self.border + extent);
            (first < end).then(|| first - self.border..end - self.border)
        };
        let rows = overlap(self.top, self.rows, self.image.rows);
        let cols = overlap(self.left, self.cols, self.image.cols);
        // Without any, every row is above the image, and every pixel before.
        let (above, rows) = rows.map_or((self.rows, 0..0), |rows| {
            (rows.start + self.border - self.top, rows)
        });
        let (before, cols) = cols.map_or((self.cols, 0..0), |cols| {
            (cols.start + self.border - self.left, cols)
        });
        PaddedRows {
            above,
            below: self.rows - above - rows.len(),
            before,
            image: self.image.sub(rows, cols),
        }
    }

    /// Iterates over the rectangle's rows from top to bottom.
    fn rows(self) -> impl Iterator<Item = PaddedRow<'a, T>> {
        let PaddedRows {
            above,
            below,
            before,
            image,
        } = self.split();
        let border = PaddedRow {
            before: self.cols,
            pixels: &[],
        };
        let image = image.rows().map(move |pixels| PaddedRow { before, pixels });
        std::iter::repeat_n(border, above)
            .chain(image)
            .chain(std::iter::repeat_n(border, below))
    }
}

/// A `PaddedView`'s rows in three runs: only zeros, then crossing the image,
/// then only zeros again.
struct PaddedRows<'a, T> {
    /// Rows above the image.
    above: usize,
    /// Rows below the image.
    below: usize,
    /// Zeros before the image's pixels in each row that crosses it.
    before: usize,
    /// The image's pixels in the rows that cross it.
    image: View<'a, T>,
}

/// Mutably borrows a rectangle of a row-major image, as `View` does.
///
/// Splits into disjoint bands of rows, blocks of columns and single rows,
/// in parallel where useful, without collecting their slices.
struct ViewMut<'a, T> {
    /// The rectangle's first pixel. Rows start `stride` apart and hold
    /// `cols <= stride` pixels each, all borrowed for `'a`.
    first: NonNull<T>,
    stride: usize,
    rows: usize,
    cols: usize,
    data: PhantomData<&'a mut [T]>,
}

// SAFETY: a `ViewMut` is a borrow of disjoint parts of a `&mut [T]`.
unsafe impl<T: Send> Send for ViewMut<'_, T> {}

impl<'a, T> ViewMut<'a, T> {
    /// Views all of `data` as rows of `cols` pixels.
    fn new(data: &'a mut [T], cols: usize) -> Self {
        assert!(cols > 0);
        let rows = data.len() / cols;
        Self {
            first: NonNull::from(data).cast(),
            stride: cols,
            rows,
            cols,
            data: PhantomData,
        }
    }

    /// Narrows the view to the given rows and columns.
    ///
    /// # Safety
    ///
    /// The ranges must lie within the view's rows and columns, and nothing
    /// else may access the narrowed part while it is in use.
    unsafe fn sub_unchecked(&self, rows: Range<usize>, cols: Range<usize>) -> Self {
        debug_assert!(rows.start <= rows.end);
        debug_assert!(rows.end <= self.rows);
        debug_assert!(cols.start <= cols.end);
        debug_assert!(cols.end <= self.cols);
        Self {
            // SAFETY: within the view, as the caller guarantees.
            first: unsafe { self.first.add(rows.start * self.stride + cols.start) },
            stride: self.stride,
            rows: rows.len(),
            cols: cols.len(),
            data: PhantomData,
        }
    }

    /// Splits the view into bands of `rows` rows from top to bottom, the
    /// last possibly shorter, to process in parallel.
    fn par_bands(self, rows: usize) -> impl IndexedParallelIterator<Item = Self>
    where
        T: Send,
    {
        assert!(rows > 0);
        let (all_rows, all_cols) = (self.rows, self.cols);
        let whole = Disjoint(self);
        (0..all_rows.div_ceil(rows))
            .into_par_iter()
            .map(move |band| {
                let top = band * rows;
                let bottom = min(top + rows, all_rows);
                // SAFETY: within the view, and each band is taken once.
                unsafe { whole.sub_unchecked(top..bottom, 0..all_cols) }
            })
    }

    /// Splits the view into blocks of `cols` columns from left to right, the
    /// last possibly narrower, to process in parallel.
    fn par_blocks(self, cols: usize) -> impl IndexedParallelIterator<Item = Self>
    where
        T: Send,
    {
        assert!(cols > 0);
        let (all_rows, all_cols) = (self.rows, self.cols);
        let whole = Disjoint(self);
        (0..all_cols.div_ceil(cols))
            .into_par_iter()
            .map(move |block| {
                let left = block * cols;
                let right = min(left + cols, all_cols);
                // SAFETY: within the view, and each block is taken once.
                unsafe { whole.sub_unchecked(0..all_rows, left..right) }
            })
    }

    /// Splits the view into bands of `rows` rows from top to bottom, the
    /// last possibly shorter.
    fn bands(self, rows: usize) -> impl Iterator<Item = Self> {
        assert!(rows > 0);
        (0..self.rows).step_by(rows).map(move |top| {
            let bottom = min(top + rows, self.rows);
            // SAFETY: within the view, and the bands are disjoint.
            unsafe { self.sub_unchecked(top..bottom, 0..self.cols) }
        })
    }

    /// Iterates over the rectangle's rows from top to bottom.
    fn into_rows(self) -> impl ExactSizeIterator<Item = &'a mut [T]> {
        (0..self.rows).map(move |y| {
            // SAFETY: each row lies within the view, rows do not overlap as
            // `cols <= stride`, and each is handed out once.
            unsafe {
                std::slice::from_raw_parts_mut(self.first.add(y * self.stride).as_ptr(), self.cols)
            }
        })
    }
}

/// A `ViewMut` shared between threads that each take a distinct part of it.
struct Disjoint<'a, T>(ViewMut<'a, T>);

// SAFETY: the parts are taken only through `sub_unchecked`, whose callers
// take each part once, so no two threads reach the same pixel.
unsafe impl<T: Send> Sync for Disjoint<'_, T> {}

impl<'a, T> Disjoint<'a, T> {
    /// Takes a part of the view, as `ViewMut::sub_unchecked`.
    ///
    /// # Safety
    ///
    /// As for `ViewMut::sub_unchecked`.
    unsafe fn sub_unchecked(&self, rows: Range<usize>, cols: Range<usize>) -> ViewMut<'a, T> {
        // SAFETY: as the caller guarantees.
        unsafe { self.0.sub_unchecked(rows, cols) }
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
    insets: [u8; Self::MAXIMUM_WINDOW],
}

impl CircularKernel {
    /// Most rows or columns a window can span.
    const MAXIMUM_WINDOW: usize = 2 * MAX_RADIUS as usize + 1;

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
        debug_assert!(radius <= MAX_RADIUS as usize);
        let threshold = Self::threshold_for_radius(radius);
        let window_width = 2 * radius + 1;

        // Trims each row of the bounding square to a circular shape, adding
        // up what the rows lose on one side.
        let mut insets = [0; Self::MAXIMUM_WINDOW];
        let mut trimmed = 0;
        for (row, inset) in insets[..window_width].iter_mut().enumerate() {
            let half_chord = (threshold - row.abs_diff(radius).pow(2)).isqrt();
            trimmed += radius - half_chord;
            #[expect(clippy::cast_possible_truncation)]
            {
                *inset = (radius - half_chord) as u8;
            }
        }

        // The kernel shouldn't be a perfect square!
        debug_assert!(insets[0] > 0);

        // The bounding square, less what each row loses on both sides.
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
        let insets = &self.insets[..=diameter];
        insets.iter().enumerate().map(move |(offset, &inset)| {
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

/// A range of a per-value table that covers the pixel values seen so far.
trait SeenValues: Clone {
    /// The range covering every pixel value among `rows`.
    fn covering<'a, C: Copy + Into<u16> + 'a>(rows: impl Iterator<Item = &'a [C]>) -> Self;
}

/// Every value counts as seen from the start, so nothing is tracked.
impl SeenValues for RangeFull {
    #[inline]
    fn covering<'a, C: Copy + Into<u16> + 'a>(_rows: impl Iterator<Item = &'a [C]>) -> Self {
        ..
    }
}

/// Runs from the lowest value seen to the highest.
impl SeenValues for RangeInclusive<usize> {
    /// Takes a pass of its own: a smallest and largest value over a row
    /// vectorise, while tracking them per pixel in the counting loop, which
    /// can't vectorise, costs a compare and select each.
    ///
    /// No rows, or only empty ones, give an empty range.
    #[inline]
    fn covering<'a, C: Copy + Into<u16> + 'a>(rows: impl Iterator<Item = &'a [C]>) -> Self {
        let (lowest, highest) = rows.fold((u16::MAX, 0), |(lowest, highest), row| {
            row.iter()
                .fold((lowest, highest), |(lowest, highest), &pixel| {
                    let value = pixel.into();
                    (min(lowest, value), max(highest, value))
                })
        });
        usize::from(lowest)..=usize::from(highest)
    }
}

/// The counting sort's placement pass over sixteen pixels at a time.
///
/// Pixels with the same value contend for the same table entry, so each
/// lane first counts the lower lanes holding its value and behaves as if
/// those had already had their turn.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512cd",
    target_feature = "avx512vpopcntdq"
))]
mod conflict_sort {
    use super::{OmnigramItem, OrdinalType};
    use std::arch::x86_64::{
        __m512i, _mm512_conflict_epi32, _mm512_i32gather_epi32, _mm512_i32scatter_epi32,
        _mm512_popcnt_epi32,
    };
    use wide::u32x16;

    /// Builds a vector from its lanes.
    #[inline]
    const fn from_lanes(lanes: [u32; 16]) -> u32x16 {
        u32x16::from_ne_bytes(bytemuck::must_cast(lanes))
    }

    /// Returns the lanes of a vector.
    #[inline]
    const fn to_lanes(vector: u32x16) -> [u32; 16] {
        bytemuck::must_cast(vector.to_ne_bytes())
    }

    /// Reads `table[index]` for every lane.
    ///
    /// # Safety
    ///
    /// Every index must be within `table`: all lanes are enabled, and the
    /// instruction only skips the faults of lanes a mask disables, so an
    /// index outside reads whatever lies there, or faults.
    #[inline]
    unsafe fn gather(table: &[u32], indices: u32x16) -> u32x16 {
        debug_assert!(
            to_lanes(indices)
                .iter()
                .all(|&index| (index as usize) < table.len())
        );
        // SAFETY: the caller keeps every index within the table.
        unsafe { _mm512_i32gather_epi32::<4>(indices.into(), table.as_ptr().cast()) }.into()
    }

    /// Writes `table[index] = value` lane by lane, lowest lane first.
    ///
    /// # Safety
    ///
    /// Every index must be within `table`: all lanes are enabled, and the
    /// instruction only skips the faults of lanes a mask disables, so an
    /// index outside overwrites whatever lies there, or faults.
    #[inline]
    unsafe fn scatter(table: &mut [u32], indices: u32x16, values: u32x16) {
        debug_assert!(
            to_lanes(indices)
                .iter()
                .all(|&index| (index as usize) < table.len())
        );
        // SAFETY: the caller keeps every index within the table.
        unsafe {
            _mm512_i32scatter_epi32::<4>(table.as_mut_ptr().cast(), indices.into(), values.into());
        }
    }

    /// Returns, for each lane, how many lower lanes hold the same value.
    #[inline]
    fn earlier_equal(values: u32x16) -> u32x16 {
        let values = __m512i::from(values);
        // SAFETY: this module is only compiled with these instructions enabled.
        unsafe { _mm512_popcnt_epi32(_mm512_conflict_epi32(values)) }.into()
    }

    /// Spreads sixteen pixels' values over the lanes.
    #[inline]
    #[expect(clippy::cast_possible_truncation)]
    fn widen<C: OrdinalType>(pixels: &[C; 16]) -> u32x16 {
        from_lanes(pixels.map(|pixel| pixel.pixel_value() as u32))
    }

    /// Places the leading whole vectors of `pixels`, which start at column
    /// `x` of row `y`, and returns the pixels and ordinals left over.
    #[inline]
    #[expect(clippy::cast_possible_truncation)]
    pub fn place<'p, 'o, C: OrdinalType, O: OrdinalType>(
        pixels: &'p [C],
        ordinals: &'o mut [O],
        x: usize,
        y: usize,
        positions: &mut [u32],
        items: &mut [OmnigramItem],
    ) -> (&'p [C], &'o mut [O]) {
        assert!(positions.len() >= C::PIXEL_VALUES);
        // An item is its pixel value followed by its `x` and `y`, a byte each.
        let items: &mut [u32] = bytemuck::cast_slice_mut(items);
        let (pixel_chunks, pixels) = pixels.as_chunks();
        let (ordinal_chunks, ordinals) = ordinals.as_chunks_mut();
        let lanes = from_lanes(std::array::from_fn(|lane| lane as u32));
        let mut coords = u32x16::splat((y as u32) << 24 | (x as u32) << 16) + (lanes << 16);
        for (chunk, ordinals) in std::iter::zip(pixel_chunks, ordinal_chunks) {
            let values = widen(chunk);
            // SAFETY: pixel values are below `PIXEL_VALUES`, checked above
            // to fit the table. The positions come from the counts of this
            // tile's pixels, and `items` holds one item per pixel.
            let position = unsafe {
                let position = gather(positions, values) + earlier_equal(values);
                scatter(items, position, values | coords);
                // The highest lane of each value is written last, and it has
                // the highest position.
                scatter(positions, values, position + u32x16::ONE);
                position
            };
            *ordinals = to_lanes(position).map(|position| O::cast_from_u16(position as u16));
            coords += u32x16::splat(16 << 16);
        }
        #[cfg(target_feature = "avx512vl")]
        let (pixels, ordinals) = {
            let placed = pixel_chunks.len() * 16;
            place_half(pixels, ordinals, x + placed, y, positions, items)
        };
        (pixels, ordinals)
    }

    /// Places eight more of `pixels` with 256-bit vectors, if there are that
    /// many, and returns the pixels and ordinals left over.
    ///
    /// As `place`, for the end of a row too short for another whole vector.
    #[cfg(target_feature = "avx512vl")]
    #[inline]
    #[expect(clippy::cast_possible_truncation)]
    fn place_half<'p, 'o, C: OrdinalType, O: OrdinalType>(
        pixels: &'p [C],
        ordinals: &'o mut [O],
        x: usize,
        y: usize,
        positions: &mut [u32],
        items: &mut [u32],
    ) -> (&'p [C], &'o mut [O]) {
        use std::arch::x86_64::{
            __m256i, _mm256_add_epi32, _mm256_conflict_epi32, _mm256_i32gather_epi32,
            _mm256_i32scatter_epi32, _mm256_or_si256, _mm256_popcnt_epi32, _mm256_set1_epi32,
        };
        let Some((chunk, pixels)) = pixels.split_first_chunk::<8>() else {
            return (pixels, ordinals);
        };
        let (ordinal_chunk, ordinals) = ordinals.split_first_chunk_mut::<8>().unwrap();
        debug_assert!(
            chunk
                .iter()
                .all(|pixel| pixel.pixel_value() < positions.len())
        );
        let lanes: [u32; 8] =
            std::array::from_fn(|lane| ((y as u32) << 24) | ((x + lane) as u32) << 16);
        // Indexed rather than `chunk.map(...)`: LLVM moves an eight-element
        // array by value through a general register and widens it a lane at
        // a time, where indexing gives one zero-extending load.
        let values: [u32; 8] = std::array::from_fn(|lane| chunk[lane].pixel_value() as u32);
        let (coords, values): (__m256i, __m256i) =
            (bytemuck::must_cast(lanes), bytemuck::must_cast(values));
        // SAFETY: as in `place`: the values index the table of positions,
        // the positions the items, and the instructions are enabled.
        let position: [u32; 8] = unsafe {
            let position = _mm256_add_epi32(
                _mm256_i32gather_epi32::<4>(positions.as_ptr().cast(), values),
                _mm256_popcnt_epi32(_mm256_conflict_epi32(values)),
            );
            _mm256_i32scatter_epi32::<4>(
                items.as_mut_ptr().cast(),
                position,
                _mm256_or_si256(values, coords),
            );
            _mm256_i32scatter_epi32::<4>(
                positions.as_mut_ptr().cast(),
                values,
                _mm256_add_epi32(position, _mm256_set1_epi32(1)),
            );
            bytemuck::must_cast(position)
        };
        // Indexed for the same reason, to narrow the positions in one step.
        *ordinal_chunk = std::array::from_fn(|lane| O::cast_from_u16(position[lane] as u16));
        (pixels, ordinals)
    }
}

/// Places a run of zeros of the tile's border, from column `x` of row `y`,
/// taking the next positions from `next`.
///
/// Their positions and coordinates are consecutive, so this is a plain fill
/// that vectorises.
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "positions and coordinates fit their types"
)]
fn place_zeros<O: OrdinalType>(
    ordinals: &mut [O],
    x: usize,
    y: usize,
    next: &mut SortPosition,
    items: &mut [OmnigramItem],
) {
    let start = *next as usize;
    // As for single pixels, the entry may wrap to zero past the last zero.
    *next = next.wrapping_add(ordinals.len() as SortPosition);
    let items = &mut items[start..][..ordinals.len()];
    for (offset, (ordinal, item)) in zip(ordinals, items).enumerate() {
        *item = OmnigramItem {
            pixel: 0,
            coord: TileCoord(Vec2([x + offset, y]).to_bytes()),
        };
        *ordinal = O::cast_from_u16((start + offset) as u16);
    }
}

/// Sorts a tile by counting, with one table.
///
/// Tallies every pixel value, turns the tallies into the position of the
/// first item with each value, then places the items in raster order, so
/// equal pixels stay in raster order. Uses the table's entries within
/// `seen`, and leaves them zero for the next tile.
fn sort_in_one<C: OrdinalType, O: OrdinalType>(
    padded_input: PaddedView<C>,
    seen: &C::SeenValues,
    table: &mut C::PerValue<SortPosition>,
    ordinal_image: &mut [O],
    tuples: &mut [OmnigramItem],
) {
    let cols = padded_input.cols;

    // Counts the pixels with each value. The border's zeros are counted
    // together, after the image's pixels.
    for pixels in padded_input.split().image.rows() {
        for &pixel in pixels {
            // Wraps to zero only when all 2^16 pixels of the largest tile
            // have this value; see `SortPosition`.
            let count = &mut table[pixel.pixel_value()];
            *count = count.wrapping_add(1);
        }
    }
    // Up to 2^16 zeros, which wrap to zero in a 16-bit entry.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "wrapping is intended, as `SortPosition` describes"
    )]
    {
        let zeros = padded_input.rows * cols - padded_input.image_pixels();
        table[0] = table[0].wrapping_add(zeros as SortPosition);
    }

    // Turns the count of each value that may occur into the position of its
    // first item. Sums modulo the entry's range: every position they give is
    // below 2^16 and so exact, even after a count that wrapped to zero.
    let mut position: SortPosition = 0;
    for entry in &mut table[seen.clone()] {
        position = position.wrapping_add(std::mem::replace(entry, position));
    }

    // Places the items, writing the ordinal image along the way.
    for (y, (row, ordinals)) in
        zip(padded_input.rows(), ordinal_image.chunks_exact_mut(cols)).enumerate()
    {
        place_row(row, ordinals, y, table, tuples);
    }

    // Leaves the table zeroed for the next tile.
    bytemuck::fill_zeroes(&mut table[seen.clone()]);
}

/// Sorts a tile as `sort_in_one` does, its rows split into `K` bands with a
/// table each, which it counts and places side by side.
///
/// Each band's items with a value follow those of the bands above, so equal
/// pixels still end up in raster order. See `U8_SORT_BANDS` for when this
/// pays.
fn sort_in_bands<C: OrdinalType, O: OrdinalType, const K: usize>(
    padded_input: PaddedView<C>,
    seen: &C::SeenValues,
    tables: &mut [C::PerValue<SortPosition>; K],
    ordinal_image: &mut [O],
    tuples: &mut [OmnigramItem],
) {
    let cols = padded_input.cols;
    // Splits the rows into bands, each sorted against its own table.
    let band_rows = padded_input.rows.div_ceil(K);
    let bands: [PaddedView<C>; K] = std::array::from_fn(|band| {
        let top = min(band * band_rows, padded_input.rows);
        let bottom = min(top + band_rows, padded_input.rows);
        padded_input.sub(top..bottom, 0..cols)
    });

    count_in_bands(&bands, band_rows, tables);

    // Turns the counts into each band's position of its first item with
    // each value: after every band's items with lower values, and after
    // the earlier bands' items with the same value.
    // Sums modulo the entry's range, exact as positions below 2^16.
    let mut position: SortPosition = 0;
    let mut entries = tables
        .each_mut()
        .map(|table| table[seen.clone()].iter_mut());
    while let Some(first) = entries[0].next() {
        position = position.wrapping_add(std::mem::replace(first, position));
        for entries in &mut entries[1..] {
            let entry = entries.next().unwrap();
            position = position.wrapping_add(std::mem::replace(entry, position));
        }
    }

    // Places the items, writing the ordinal image along the way. Each
    // row's zeros before and after the image are placed around its
    // pixels, keeping equal pixels in raster order.
    let mut band_iters = bands.map(PaddedView::rows);
    let mut ordinal_rows = {
        let mut rest = &mut *ordinal_image;
        std::array::from_fn::<_, K, _>(|band| {
            let (this, next) = std::mem::take(&mut rest).split_at_mut(bands[band].rows * cols);
            rest = next;
            this.chunks_exact_mut(cols)
        })
    };
    for step in 0..band_rows {
        let rows = band_iters.each_mut().map(Iterator::next);
        let mut ordinals = ordinal_rows.each_mut().map(Iterator::next);
        let ys: [usize; K] = std::array::from_fn(|band| band * band_rows + step);
        if let Some(pixels) = same_shape(&rows) {
            let before = rows[0].as_ref().unwrap().before;
            for ((table, ordinals), &y) in zip(zip(&mut *tables, &mut ordinals), &ys) {
                let ordinals = ordinals.as_deref_mut().unwrap();
                place_zeros(&mut ordinals[..before], 0, y, &mut table[0], tuples);
            }
            for x in 0..pixels {
                for (((table, row), ordinals), &y) in
                    zip(zip(zip(&mut *tables, &rows), &mut ordinals), &ys)
                {
                    let pixel = row.as_ref().unwrap().pixels[x];
                    let ordinal = &mut ordinals.as_deref_mut().unwrap()[before + x];
                    place_pixel(
                        pixel,
                        ordinal,
                        before + x,
                        y,
                        &mut table[pixel.pixel_value()],
                        tuples,
                    );
                }
            }
            for ((table, ordinals), &y) in zip(zip(&mut *tables, &mut ordinals), &ys) {
                let ordinals = ordinals.as_deref_mut().unwrap();
                place_zeros(
                    &mut ordinals[before + pixels..],
                    before + pixels,
                    y,
                    &mut table[0],
                    tuples,
                );
            }
        } else {
            for (((table, row), ordinals), &y) in zip(zip(zip(&mut *tables, rows), ordinals), &ys) {
                if let (Some(row), Some(ordinals)) = (row, ordinals) {
                    place_row(row, ordinals, y, table, tuples);
                }
            }
        }
    }

    // Leaves the tables zeroed for the next tile.
    for table in &mut *tables {
        bytemuck::fill_zeroes(&mut table[seen.clone()]);
    }
}

/// Counts each band's pixels with each value in its table, side by side.
/// The border's zeros are counted together, after the image's pixels.
fn count_in_bands<C: OrdinalType, const K: usize>(
    bands: &[PaddedView<C>; K],
    band_rows: usize,
    tables: &mut [C::PerValue<SortPosition>; K],
) {
    let mut band_iters = bands.map(PaddedView::rows);
    for _ in 0..band_rows {
        let rows = band_iters.each_mut().map(Iterator::next);
        if let Some(pixels) = same_shape(&rows) {
            for x in 0..pixels {
                for (table, row) in zip(&mut *tables, &rows) {
                    let row = row.as_ref().unwrap();
                    let count = &mut table[row.pixels[x].pixel_value()];
                    // Wraps only for a tile of one value; see `SortPosition`.
                    *count = count.wrapping_add(1);
                }
            }
        } else {
            for (table, row) in zip(&mut *tables, &rows) {
                for &pixel in row.iter().flat_map(|row| row.pixels) {
                    let count = &mut table[pixel.pixel_value()];
                    // Wraps only for a tile of one value; see `SortPosition`.
                    *count = count.wrapping_add(1);
                }
            }
        }
    }
    for (table, band) in zip(&mut *tables, bands) {
        let zeros = band.rows * band.cols - band.image_pixels();
        // Up to 2^16 zeros, which wrap to zero in a 16-bit entry.
        #[allow(
            clippy::cast_possible_truncation,
            reason = "wrapping is intended, as `SortPosition` describes"
        )]
        {
            table[0] = table[0].wrapping_add(zeros as SortPosition);
        }
    }
}

/// The number of image pixels in each of `rows`, if every band has a row
/// and the rows share their layout, so they can be sorted side by side.
fn same_shape<C>(rows: &[Option<PaddedRow<C>>]) -> Option<usize> {
    let first = rows[0].as_ref()?;
    rows.iter()
        .all(|row| {
            row.as_ref().is_some_and(|row| {
                row.before == first.before && row.pixels.len() == first.pixels.len()
            })
        })
        .then_some(first.pixels.len())
}

/// Places one pixel at column `x` of row `y`, taking its position from `next`.
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "positions and coordinates fit their types"
)]
fn place_pixel<C: OrdinalType, O: OrdinalType>(
    pixel: C,
    ordinal: &mut O,
    x: usize,
    y: usize,
    next: &mut SortPosition,
    items: &mut [OmnigramItem],
) {
    let position = *next;
    // Past this value's last pixel the entry may wrap to zero, but it is
    // not read again before the table is cleared.
    *next = next.wrapping_add(1);
    let coord = TileCoord(Vec2([x, y]).to_bytes());
    items[position as usize] = OmnigramItem {
        pixel: pixel.pixel_value() as u16,
        coord,
    };
    *ordinal = O::cast_from_u16(sort_position_u16(position));
}

/// Places row `y` of the tile, zeros, pixels and zeros, against `table`.
#[inline]
fn place_row<C: OrdinalType, O: OrdinalType>(
    row: PaddedRow<C>,
    ordinals: &mut [O],
    y: usize,
    table: &mut C::PerValue<SortPosition>,
    items: &mut [OmnigramItem],
) {
    let (zeros_before, rest) = ordinals.split_at_mut(row.before);
    let (ordinals, zeros_after) = rest.split_at_mut(row.pixels.len());
    place_zeros(zeros_before, 0, y, &mut table[0], items);
    let after_pixels = row.before + row.pixels.len();

    // Whole vectors of the row first, where the target has the instructions
    // for it; the loop below places what is left.
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512cd",
        target_feature = "avx512vpopcntdq"
    ))]
    let (pixels, ordinals) =
        conflict_sort::place(row.pixels, ordinals, row.before, y, table.as_mut(), items);
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512cd",
        target_feature = "avx512vpopcntdq"
    )))]
    let pixels = row.pixels;
    for (x, (&pixel, ordinal)) in zip(after_pixels - pixels.len().., zip(pixels, ordinals)) {
        place_pixel(pixel, ordinal, x, y, &mut table[pixel.pixel_value()], items);
    }

    place_zeros(zeros_after, after_pixels, y, &mut table[0], items);
}

/// Most rows or columns an input tile can have: its pixels' coordinates are
/// bytes.
const MAX_TILE_SIDE: usize = 1 << u8::BITS;

/// Most pixels an input tile can have, which is also how many a 16-bit
/// ordinal can tell apart.
const MAX_TILE_PIXELS: usize = MAX_TILE_SIDE.pow(2);

/// Most blocks of ordinals an input tile can fill.
const MAX_TILE_BLOCKS: usize = MAX_TILE_PIXELS / CoordBlock::LEN;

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
    /// The current tile's pixels in ordinal order, each with its source
    /// coordinate.
    items: [OmnigramItem; MAX_TILE_PIXELS],
    /// The same coordinates on their own, in the blocks searches scan.
    coords: [CoordBlock; MAX_TILE_BLOCKS],
    /// The tile sort's tables, kept zero between sorts.
    sort_tables: C::SortTables,
}

/// An entry of the tile sort's table: a count of pixels, then a position.
///
/// A tile has at most 2^16 pixels, so all its positions fit 16 bits. A count
/// or a position just past the last can reach 2^16 and wrap to zero, but
/// sums of counts are still exact positions modulo 2^16, and a position
/// past a value's last pixel is never used. Half the size of `u32`, the
/// table for 16-bit pixels takes 128 KiB rather than 256.
///
/// AVX-512 updates the table with 32-bit gathers and scatters, which have no
/// 16-bit forms: a 32-bit store would overwrite the next entry.
#[cfg(not(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512cd",
    target_feature = "avx512vpopcntdq"
)))]
type SortPosition = u16;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512cd",
    target_feature = "avx512vpopcntdq"
))]
type SortPosition = u32;

/// Returns a position of the tile sort, which is below 2^16.
#[inline]
#[allow(
    trivial_numeric_casts,
    clippy::unnecessary_cast,
    clippy::cast_possible_truncation,
    reason = "`SortPosition` is `u16` or `u32` depending on the target"
)]
const fn sort_position_u16(position: SortPosition) -> u16 {
    position as u16
}

/// A pair of numbers along the two image axes, as `[x, y]`.
#[derive(Clone, Copy, PartialEq, Debug, Zeroable, Pod)]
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
#[derive(Clone, Copy, PartialEq, Zeroable, Pod)]
#[repr(transparent)]
struct TileCoord(Vec2<u8>);

/// The position of a pixel within a window, counted from the top left corner
/// of the window's bounding square.
///
/// This is how solutions are forwarded between vertically adjacent tiles.
#[derive(Clone, Copy, Zeroable)]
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
#[derive(Clone, Copy, Zeroable, Pod)]
#[repr(C)]
struct OmnigramItem {
    /// The pixel's value, widened to the same size for every pixel type: a
    /// narrower one would only be padded out to the coordinate's alignment.
    pixel: u16,
    coord: TileCoord,
}

/// The coordinates of one SIMD-sized range of ordinals, two bytes each.
#[derive(Clone, Copy, Zeroable, Pod)]
#[repr(C, align(128))]
#[expect(
    clippy::use_self,
    reason = "the derives repeat the field type where `Self` means nothing"
)]
struct CoordBlock([TileCoord; CoordBlock::LEN]);

impl CoordBlock {
    /// Number of items, and so of consecutive ordinals, in each block.
    const LEN: usize = 64;

    /// `LEN` as an ordinal distance.
    #[expect(clippy::cast_possible_truncation)]
    const LEN_U16: u16 = Self::LEN as u16;

    /// The coordinates as 16-bit lanes, each `x | y << 8`.
    #[inline]
    const fn lanes(&self) -> [u16x32; 2] {
        bytemuck::must_cast(self.0)
    }

    /// The coordinates as bytes, `x` then `y` for each item.
    const fn bytes(&self) -> [u8x64; 2] {
        bytemuck::must_cast(self.0)
    }

    /// Returns a bitmask of items inside the circular window centered at `(col, row)`.
    ///
    /// Bit `i` is set when item `i` lies within the squared-distance `threshold`.
    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "the threshold fits 15 bits"
    )]
    fn cmp(&self, region: CircularRegion<'_>) -> u64 {
        let center = u8x64::from_ne_bytes(bytemuck::must_cast([region.center; 32]));
        // Compared as signed, as `threshold + 1 > distance`: one instruction,
        // where an unsigned `distance <= threshold` takes two without
        // AVX-512. Both fit 15 bits: a squared distance of clamped
        // differences is at most `2 * i8::MAX²`, and the threshold is below
        // `i8::MAX²` (see `MAX_RADIUS`).
        let above = i16x32::splat(region.kernel.threshold as i16 + 1);
        // Clamping the difference keeps it a valid signed byte for the
        // multiply, and a clamped difference is outside every window (see
        // `MAX_RADIUS`).
        let limit = u8x64::splat(i8::MAX.cast_unsigned());
        let inside = |coords: u8x64| -> u16x32 {
            let diff = abs_diff_bytes(coords, center).min(limit);
            let distance: i16x32 = bytemuck::must_cast(square_pairs(diff));
            bytemuck::must_cast(above.simd_gt(distance))
        };
        // Two calls rather than `array::map`, which AArch64 builds leave out
        // of line, calling the closure through a loop per half.
        let [first, second] = self.bytes();
        Self::bitmask([inside(first), inside(second)])
    }

    /// Returns the position of the item located at `target`, if any.
    #[inline]
    #[expect(clippy::cast_possible_truncation)]
    fn position(&self, target: TileCoord) -> Option<u16> {
        let target = u16x32::splat(bytemuck::must_cast(target));
        let matches = Self::bitmask(self.lanes().map(|coords| coords.simd_eq(target)));
        (matches != 0).then(|| matches.trailing_zeros() as u16)
    }

    /// Packs per-item lane masks, all ones or all zeros, into a bitmask with
    /// bit `i` set for item `i`.
    #[inline]
    fn bitmask(flags: [u16x32; 2]) -> u64 {
        // AVX2 has no movemask for 16-bit lanes, and narrowing each half
        // on its own takes a cross-lane extract per 16 items. Packing two
        // halves into bytes at once and putting the 64-bit quarters back in
        // order needs one shuffle of each kind per 32 items.
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx2",
            not(target_feature = "avx512bw")
        ))]
        let [low, high] = flags.map(|flags| {
            use std::arch::x86_64::{
                _mm256_movemask_epi8, _mm256_packs_epi16, _mm256_permute4x64_epi64,
            };
            let [first, second]: [u16x16; 2] = bytemuck::must_cast(flags);
            // SAFETY: only compiled where the target enables AVX2.
            let bits = unsafe {
                let bytes = _mm256_packs_epi16(first.into(), second.into());
                _mm256_movemask_epi8(_mm256_permute4x64_epi64::<0b11_01_10_00>(bytes))
            };
            u64::from(bits.cast_unsigned())
        });
        #[cfg(not(any(
            all(
                target_arch = "x86_64",
                target_feature = "avx2",
                not(target_feature = "avx512bw")
            ),
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        let [low, high] = flags.map(|flags| u64::from(flags.to_bitmask()));
        // Wasm's `i16x8.bitmask`, which `to_bitmask` uses, takes engines a
        // narrowing and a byte mask each; narrowing two vectors at once
        // first gives one byte mask per 16 items instead of two.
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let (low, high) = {
            use std::arch::wasm32::{i8x16_bitmask, i8x16_narrow_i16x8, v128};
            let vectors: [v128; 8] = bytemuck::must_cast(flags);
            let mask = (0..4).fold(0, |mask, pair| {
                let bytes = i8x16_narrow_i16x8(vectors[2 * pair], vectors[2 * pair + 1]);
                mask | u64::from(i8x16_bitmask(bytes)) << (16 * pair)
            });
            (mask, 0)
        };
        // NEON has no movemask. Narrowing pairs of vectors to bytes and
        // weighting each byte by its bit, three rounds of pairwise adds sum
        // eight bytes into each of the mask's bytes; `to_bitmask` instead
        // sums each eight lanes across a register and merges the results.
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        let (low, high) = {
            use std::arch::aarch64::{
                uint16x8_t, vandq_u8, vgetq_lane_u64, vld1q_u8, vpaddq_u8, vreinterpretq_u8_u16,
                vreinterpretq_u64_u8, vuzp1q_u8,
            };
            let vectors: [uint16x8_t; 8] = bytemuck::must_cast(flags);
            let weights = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
            // SAFETY: only compiled where the target enables NEON.
            let mask = unsafe {
                let weights = vld1q_u8(weights.as_ptr());
                let bytes = |pair: usize| {
                    let [first, second] = [vectors[2 * pair], vectors[2 * pair + 1]];
                    let bytes =
                        vuzp1q_u8(vreinterpretq_u8_u16(first), vreinterpretq_u8_u16(second));
                    vandq_u8(bytes, weights)
                };
                let halves = [vpaddq_u8(bytes(0), bytes(1)), vpaddq_u8(bytes(2), bytes(3))];
                let quarters = vpaddq_u8(halves[0], halves[1]);
                vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(quarters, quarters)))
            };
            (mask, 0)
        };
        low | high << 32
    }
}

/// Returns each byte's distance from the same byte of `other`.
#[inline]
fn abs_diff_bytes(bytes: u8x64, other: u8x64) -> u8x64 {
    // NEON has an absolute difference, which LLVM doesn't form from the two
    // saturating subtractions below.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use std::arch::aarch64::{uint8x16_t, vabdq_u8};
        let (bytes, other): ([uint8x16_t; 4], [uint8x16_t; 4]) =
            (bytemuck::must_cast(bytes), bytemuck::must_cast(other));
        // SAFETY: only compiled where the target enables NEON.
        let diffs: [uint8x16_t; 4] =
            std::array::from_fn(|i| unsafe { vabdq_u8(bytes[i], other[i]) });
        bytemuck::must_cast(diffs)
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        bytes.saturating_sub(other) | other.saturating_sub(bytes)
    }
}

/// Squares each byte of `diff` and adds the two of each item into its 16-bit
/// lane. Every byte must be at most `i8::MAX`, so that the sum fits.
#[inline]
fn square_pairs(diff: u8x64) -> u16x32 {
    // `pmaddubsw` multiplies unsigned by signed bytes and adds adjacent
    // products, which is exactly this for bytes that are valid either way.
    // It has to be called by name: LLVM only forms it from plain code that
    // multiplies a zero- by a sign-extended byte, and every way of writing
    // that here either lets it prove the signed byte non-negative (the
    // clamp does) and fold the extension away, or gets widened to 32 bits
    // first and lowered to `pmaddwd` at three to five times the cost.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    {
        // SAFETY: only compiled where the target enables AVX-512BW.
        unsafe { std::arch::x86_64::_mm512_maddubs_epi16(diff.into(), diff.into()) }.into()
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512bw")
    ))]
    {
        let halves: [wide::u8x32; 2] = bytemuck::must_cast(diff);
        // SAFETY: only compiled where the target enables AVX2.
        let sums = halves.map(|diff| -> u16x16 {
            unsafe { std::arch::x86_64::_mm256_maddubs_epi16(diff.into(), diff.into()) }.into()
        });
        bytemuck::must_cast(sums)
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "ssse3",
        not(target_feature = "avx2")
    ))]
    {
        let quarters: [wide::u8x16; 4] = bytemuck::must_cast(diff);
        // SAFETY: only compiled where the target enables SSSE3.
        let sums = quarters.map(|diff| -> u16x8 {
            unsafe { std::arch::x86_64::_mm_maddubs_epi16(diff.into(), diff.into()) }.into()
        });
        bytemuck::must_cast(sums)
    }
    // NEON squares bytes into 16-bit lanes with a widening multiply, which
    // LLVM doesn't form from the plain code below, and adds each item's two
    // squares with one pairwise add.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use std::arch::aarch64::{uint8x16_t, vget_low_u8, vmull_high_u8, vmull_u8, vpaddq_u16};
        let quarters: [uint8x16_t; 4] = bytemuck::must_cast(diff);
        // SAFETY: only compiled where the target enables NEON.
        let sums = quarters.map(|diff| unsafe {
            let low = vget_low_u8(diff);
            vpaddq_u16(vmull_u8(low, low), vmull_high_u8(diff, diff))
        });
        bytemuck::must_cast(sums)
    }
    // Relaxed Wasm SIMD's dot product of signed and 7-bit bytes is
    // `pmaddubsw` for bytes up to 127, which these are.
    #[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
    {
        use std::arch::wasm32::{i16x8_relaxed_dot_i8x16_i7x16, v128};
        let quarters: [v128; 4] = bytemuck::must_cast(diff);
        let sums = quarters.map(|diff| i16x8_relaxed_dot_i8x16_i7x16(diff, diff));
        bytemuck::must_cast(sums)
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "ssse3"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "relaxed-simd")
    )))]
    {
        let pairs: u16x32 = bytemuck::must_cast(diff);
        let (x, y) = (pairs & u16x32::splat(0xFF), pairs >> 8);
        x * x + y * y
    }
}

/// Where an ordinal sits in the omnigram.
struct OrdinalInBlock<'a> {
    /// The block holding the ordinal.
    block: &'a CoordBlock,
    /// The ordinal of the block's first item.
    block_start: u16,
    /// The ordinal's position within the block.
    index: u16,
}

/// A tile in ordinal form.
struct OrdinalTile<'s, O> {
    /// Maps ordinals back to pixel values and coordinates.
    omnigram: Omnigram<'s>,
    /// The tile's pixels replaced by their ordinals.
    image: View<'s, O>,
}

/// Stores cardinal pixels in ordinal order with inverse coordinates.
#[derive(Clone, Copy)]
///
/// Its tables are the whole scratch arrays, of which a tile uses the first
/// `blocks` blocks: indexed by an ordinal, which is below their length by
/// its type, they need no bounds checks.
struct Omnigram<'s> {
    /// Each ordinal's pixel and coordinate.
    items: &'s [OmnigramItem; MAX_TILE_PIXELS],
    /// The coordinates alone, in the blocks searches scan.
    coords: &'s [CoordBlock; MAX_TILE_BLOCKS],
    /// How many blocks the tile fills, the last padded with zeros.
    blocks: usize,
}

impl Omnigram<'_> {
    /// Splits the blocks into those below `ordinal` and those from its block on.
    #[inline]
    fn split_at_ordinal(&self, ordinal: u16) -> (&[CoordBlock], &[CoordBlock]) {
        self.coords[..self.blocks].split_at((ordinal / CoordBlock::LEN_U16) as usize)
    }

    /// Returns the block holding `ordinal` and the ordinal's position within it.
    #[inline]
    fn block_of(&self, ordinal: u16) -> OrdinalInBlock<'_> {
        let index = ordinal % CoordBlock::LEN_U16;
        OrdinalInBlock {
            block: &self.coords[usize::from(ordinal / CoordBlock::LEN_U16)],
            block_start: ordinal - index,
            index,
        }
    }

    /// Maps an encoded ordinal back to its cardinal pixel value.
    fn pixel<C: OrdinalType, O: OrdinalType>(&self, ordinal: O) -> C {
        C::from_pixel_value(self.items[ordinal.cast_to_usize()].pixel)
    }

    /// Returns the source coordinate associated with an exact ordinal.
    #[inline]
    fn coord(&self, ordinal: u16) -> TileCoord {
        self.items[usize::from(ordinal)].coord
    }

    /// Finds `target` in the ordinal blocks starting at `ordinal`'s block.
    ///
    /// `ordinal` is expected to be block-aligned. Returns where the item
    /// with that coordinate is, if it appears in the remaining blocks.
    #[inline]
    fn locate_coord_from(&self, ordinal: u16, target: TileCoord) -> Option<OrdinalInBlock<'_>> {
        let (_, blocks) = self.split_at_ordinal(ordinal);
        let block_starts = (ordinal..=u16::MAX).step_by(CoordBlock::LEN);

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
    fn transform<'s, C: OrdinalType, O: OrdinalType>(
        padded_input: PaddedView<C>,
        scratch: &'s mut TileScratch<O, C>,
    ) -> OrdinalTile<'s, O> {
        let cols = padded_input.cols;
        let len = padded_input.rows * cols;
        debug_assert!(len <= usize::from(u16::MAX) + 1);

        let TileScratch {
            ordinal_image,
            items,
            coords,
            sort_tables: tables,
        } = scratch;

        // Every pixel gets an ordinal below, so stale contents don't matter.
        let ordinal_image = &mut ordinal_image[..len];

        // The items fill whole blocks, the last of which is padded with zeros:
        // the padding takes part in window tests, and the tile's corner lies
        // outside every window. Tiles differ in size, so stale items may sit
        // there; the rest is overwritten below.
        let blocks = len.div_ceil(CoordBlock::LEN);
        let tuples = &mut items[..blocks * CoordBlock::LEN];
        bytemuck::fill_zeroes(&mut tuples[len..]);

        // Sorts by counting: tallies every pixel value, turns the tallies
        // into the position of the first item with each value, then places
        // the items in raster order. Equal pixels thus stay in raster order.

        // Notes which pixel values occur at all, where the type finds that
        // worthwhile, including the border's zeros.
        let zero = [C::default()];
        let has_border = padded_input.image_pixels() < len;
        let border = has_border.then_some(&zero[..]);
        let seen = C::SeenValues::covering(padded_input.split().image.rows().chain(border));

        C::sort_tile(padded_input, &seen, tables, ordinal_image, tuples);

        // Copies the coordinates out for the searches, which read nothing
        // else and so scan half the bytes.
        for (block, items) in zip(
            &mut coords[..blocks],
            tuples.as_chunks::<{ CoordBlock::LEN }>().0,
        ) {
            block.0 = items.map(|item| item.coord);
        }

        OrdinalTile {
            omnigram: Omnigram {
                items,
                coords,
                blocks,
            },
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
    /// Source pixel of each column's solution for the row a tile forwards
    /// to the next one, which starts its first row from them.
    forwarded: [PixelOffset; MedianFilter::MAX_OUTPUT_TILE_COLS],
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
/// and there are at most `MAX_TILE_SIDE - diameter` output columns; the product peaks
/// where the two are equal.
const MAX_TRANSPOSED_PIXELS: usize = (MAX_TILE_SIDE + TRANSPOSED_ROW_ALIGNMENT).pow(2) / 4;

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
        // Sliced to the pivots' exact length so that the loops over them
        // need no checks.
        let mut spans = kernel.row_spans().map(|KernelSpan { offset, extent }| {
            let leaving = &ordinal_input.row(*extent.start())[offset..][..pivot_len];
            let entering = &ordinal_input.row(*extent.end() + 1)[offset..][..pivot_len];
            (leaving, entering)
        });

        // Several spans per pass over the columns: each column's count and
        // pivot are then loaded and stored once per group rather than once
        // per span, which is what the loop spent its time on.
        loop {
            let mut group = [(&[][..], &[][..]); SPANS_PER_PASS];
            let filled = zip(&mut group, &mut spans)
                .map(|(slot, span)| *slot = span)
                .count();
            if filled < SPANS_PER_PASS {
                for &span in &group[..filled] {
                    self.add_spans([span]);
                }
                break;
            }
            self.add_spans(group);
        }
    }

    /// Adds to each column's count the change from `K` spans' leaving and
    /// entering pixels.
    ///
    /// Columns after the last whole vector are taken 16 and then 8 at a time
    /// in shorter vectors before a scalar loop finishes the rest: the scalar
    /// loop over up to `COUNT_LANES - 1` columns cost as much as all the
    /// vectors before it.
    #[inline]
    fn add_spans<const K: usize>(&mut self, spans: [(&[O], &[O]); K]) {
        let len = self.counts.len();
        assert!(
            spans
                .iter()
                .all(|(leaving, entering)| leaving.len() == len && entering.len() == len)
        );

        let (counts, _) = self.counts.as_chunks_mut::<COUNT_LANES>();
        let (values, _) = self.values.as_chunks::<COUNT_LANES>();
        let vectors = counts.len();
        let vector_spans = spans.map(|(leaving, entering)| {
            let (leaving, entering) = (leaving.as_chunks().0, entering.as_chunks().0);
            assert!(leaving.len() == vectors && entering.len() == vectors);
            (leaving, entering)
        });
        for (vector, (count, value)) in zip(counts, values).enumerate() {
            let spans =
                vector_spans.map(|(leaving, entering)| (&leaving[vector], &entering[vector]));
            add_span_lanes::<u16x32, O, COUNT_LANES, K>(count, value, spans);
        }

        let start = vectors * COUNT_LANES;
        let start = self.add_short_spans::<u16x16, 16, K>(spans, start);
        let start = self.add_short_spans::<u16x8, 8, K>(spans, start);
        for column in start..len {
            let value = self.values[column];
            let change: i16 = spans
                .iter()
                .map(|(leaving, entering)| {
                    i16::from(entering[column] < value) - i16::from(leaving[column] < value)
                })
                .sum();
            self.counts[column] = self.counts[column].wrapping_add_signed(change);
        }
    }

    /// Like `add_spans` for the `N` columns from `start` in one vector `V`,
    /// if there are that many; returns the column after those updated.
    #[expect(clippy::inline_always, reason = "keeps the spans' slices in registers")]
    #[inline(always)]
    fn add_short_spans<V: CountVector<N>, const N: usize, const K: usize>(
        &mut self,
        spans: [(&[O], &[O]); K],
        start: usize,
    ) -> usize {
        let Some(counts) = self.counts[start..].first_chunk_mut::<N>() else {
            return start;
        };
        let values = self.values[start..].first_chunk().unwrap();
        let spans = spans.map(|(leaving, entering)| -> (&[O; N], &[O; N]) {
            (
                leaving[start..].first_chunk().unwrap(),
                entering[start..].first_chunk().unwrap(),
            )
        });
        add_span_lanes::<V, O, N, K>(counts, values, spans);
        start + N
    }
}

/// Columns updated together by `add_span_lanes`.
const COUNT_LANES: usize = size_of::<u16x32>() / size_of::<u16>();

/// Vectors of `N` counts, for `add_span_lanes`.
trait CountVector<const N: usize>: Copy + Add<Output = Self> + Sub<Output = Self> {
    fn new(lanes: [u16; N]) -> Self;
    fn to_array(self) -> [u16; N];
    /// All ones in each lane where `self` is less than `rhs`, zero elsewhere.
    fn simd_lt(self, rhs: Self) -> Self;
}

macro_rules! count_vector {
    ($($vector:ident: $lanes:literal),*) => {$(
        impl CountVector<$lanes> for wide::$vector {
            #[inline]
            fn new(lanes: [u16; $lanes]) -> Self {
                Self::new(lanes)
            }
            #[inline]
            fn to_array(self) -> [u16; $lanes] {
                self.to_array()
            }
            #[inline]
            fn simd_lt(self, rhs: Self) -> Self {
                self.simd_lt(rhs)
            }
        }
    )*};
}
count_vector!(u16x32: 32, u16x16: 16, u16x8: 8);

/// Adds to a vector of columns' counts the change from `K` spans' leaving and
/// entering pixels.
///
/// Written with explicit vectors: LLVM's default tuning for Intel AVX-512
/// CPUs keeps autovectorised loops at 256 bits, which halves the columns each
/// comparison covers, and it fully unrolls shorter fixed-size loops into
/// scalar code instead of vectorising them. LLVM also turns an AVX-512 masked
/// add written with intrinsics back into this form.
///
/// Always inlined: for byte ordinals LLVM otherwise calls it out of line for
/// every vector, passing the spans' pixels through memory.
#[expect(clippy::inline_always, reason = "measured: see above")]
#[inline(always)]
fn add_span_lanes<V: CountVector<N>, O: OrdinalType, const N: usize, const K: usize>(
    count: &mut [u16; N],
    value: &[O; N],
    spans: [(&[O; N], &[O; N]); K],
) {
    // Indexed rather than `pixels.map(...)`: LLVM moves a short array by
    // value through a general register and widens it a lane at a time,
    // where indexing gives one zero-extending load.
    let lanes = |pixels: &[O; N]| V::new(std::array::from_fn(|lane| pixels[lane].into()));
    let value = lanes(value);

    // A true comparison is all ones, or -1, so subtracting an entering pixel's
    // comparison adds it to the count and adding a leaving one removes it.
    let updated = spans
        .iter()
        .fold(V::new(*count), |count, (leaving, entering)| {
            count - lanes(entering).simd_lt(value) + lanes(leaving).simd_lt(value)
        });
    *count = updated.to_array();
}

/// Spans of the kernel folded into each pass over a row of counts.
const SPANS_PER_PASS: usize = 4;

impl<O: OrdinalType> PivotMut<'_, O> {
    /// Moves the pivot toward `rank` and returns the matching ordinal value.
    ///
    /// Searches whole blocks in the required direction, updating the cached
    /// aligned pivot and count when it finds the block containing the result.
    #[tracing::instrument(level = "debug", skip_all, fields(O = type_name::<O>()))]
    fn search_up_down(
        self,
        region: CircularRegion<'_>,
        rank: u16,
        omnigram: &Omnigram,
        select: BitSelect,
    ) -> u16 {
        let mut count_val = *self.count;
        let mut pivot_val = self.value.cast_to_u16();

        debug_assert!(pivot_val.is_multiple_of(CoordBlock::LEN_U16));

        let (lo, hi) = omnigram.split_at_ordinal(pivot_val);

        if count_val >= rank {
            for chunk in lo.iter().rev() {
                let cmp = chunk.cmp(region);

                let cmp_count = count_ones(cmp);

                if cmp_count > count_val - rank {
                    // The solution is in this chunk, store the aligned pivot and iterate through elements.

                    *self.value = O::cast_from_u16(pivot_val);
                    *self.count = count_val;

                    // The `count_val - rank + 1`th item from the block's top,
                    // counted from its bottom instead: no bits to reverse.
                    return pivot_val - CoordBlock::LEN_U16
                        + select.nth(cmp, cmp_count - (count_val - rank));
                }

                pivot_val -= CoordBlock::LEN_U16;
                count_val -= cmp_count;
            }
        } else {
            for chunk in hi {
                let cmp = chunk.cmp(region);

                let cmp_count = count_ones(cmp);

                if cmp_count >= rank - count_val {
                    // The solution is in this chunk, store the aligned pivot and iterate through elements.

                    *self.value = O::cast_from_u16(pivot_val);
                    *self.count = count_val;

                    return pivot_val + select.nth(cmp, rank - count_val);
                }

                pivot_val += CoordBlock::LEN_U16;
                count_val += cmp_count;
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
trait OrdinalType: 'static + Pod + Default + image::Primitive + Into<u16> + Sync + Send {
    /// Number of distinct values of this type when it holds a pixel.
    const PIXEL_VALUES: usize = 1 << (8 * size_of::<Self>());

    /// Returns this pixel value as an index below `PIXEL_VALUES`.
    #[inline]
    fn pixel_value(self) -> usize {
        usize::from(self.into())
    }

    /// Returns the low bits of `value` that fit this type.
    fn truncate(value: u16) -> Self;

    /// Returns the pixel whose `pixel_value` is `value`.
    #[inline]
    fn from_pixel_value(value: u16) -> Self {
        debug_assert!(usize::from(value) < Self::PIXEL_VALUES);
        Self::truncate(value)
    }

    /// An array with one `T` per possible pixel value.
    type PerValue<T: Zeroable>: Zeroable
        + IndexMut<usize, Output = T>
        + IndexMut<Self::SeenValues, Output = [T]>
        + AsMut<[T]>;

    /// How the sort keeps track of which pixel values a tile uses.
    type SeenValues: SeenValues;

    /// The tables `sort_tile` counts pixel values in, zero between sorts.
    type SortTables: Zeroable;

    /// Sorts a tile's pixels by counting, placing each with its coordinate
    /// in `items` and writing its position to `ordinal_image`.
    ///
    /// `seen` covers every pixel value of the tile, its border's zeros too.
    fn sort_tile<O: OrdinalType>(
        padded_input: PaddedView<Self>,
        seen: &Self::SeenValues,
        tables: &mut Self::SortTables,
        ordinal_image: &mut [O],
        items: &mut [OmnigramItem],
    );

    /// Most rows or columns of an input tile this ordinal encoding can number.
    const MAX_INPUT_SIDE: usize = (Self::PIXEL_VALUES << Self::ORDINAL_SHIFT).isqrt();

    /// Number of low-order bits discarded by this ordinal encoding.
    const ORDINAL_SHIFT: usize;

    /// Converts an exact 16-bit ordinal to this encoding, discarding its
    /// low `ORDINAL_SHIFT` bits.
    #[inline]
    fn cast_from_u16(value: u16) -> Self {
        let value = value >> Self::ORDINAL_SHIFT;
        debug_assert!(usize::from(value) < Self::PIXEL_VALUES);
        Self::truncate(value)
    }

    /// Converts this encoded ordinal to its 16-bit scale: exactly, or to the
    /// first of the ordinals it stands for.
    #[inline]
    fn cast_to_u16(self) -> u16 {
        self.into() << Self::ORDINAL_SHIFT
    }

    /// Converts this encoded ordinal to an index into the `Omnigram`.
    fn cast_to_usize(self) -> usize {
        usize::from(self.cast_to_u16())
    }

    /// Finds the first window's ranked value and initializes its pivot state.
    ///
    /// Places the exact cardinal solution in `cardinal_output(0, 0)` and the
    /// quantized pivot and count values in `pivot` and `count`.
    fn solve_first_pixel(
        ordinal_input: View<Self>,
        rank: u16,
        omnigram: &Omnigram<'_>,
        region: CircularRegion<'_>,
        window: &mut [Self; CircularKernel::MAXIMUM_SUPPORT],
        select: BitSelect,
    ) -> SolvedColumn<Self>;

    /// Rebuilds a column's solution and pivot state from a forwarded pixel.
    ///
    /// `solution` is this encoding's ordinal for the pixel at `target`, which
    /// the previous tile found to be the `rank`th value of `region`. Returns
    /// its exact ordinal with an aligned pivot and matching count.
    fn incorporate_forwarded_solution(
        solution: Self,
        target: TileCoord,
        rank: u16,
        omnigram: &Omnigram<'_>,
        region: CircularRegion<'_>,
    ) -> SolvedColumn<Self>;

    /// Largest radius at which filtering this pixel type compresses ordinals
    /// to bytes, which leaves less room for tiles but makes pivots smaller.
    const MAXIMUM_QUANTIZED_RADIUS: usize;

    /// Smallest output tile side worth sorting a tile of this pixel type for,
    /// since each tile pays for its table of pixel values.
    const MIN_TILE_SIDE: usize;
}

/// Bands of rows the sort of an 8-bit tile counts and places side by side.
///
/// A pixel equal to the one before it in its band has to wait for that
/// one's table update: loaded, incremented, stored, and the store forwarded
/// to the next load. With 256 values, neighbouring pixels are often equal.
/// The counting loop does one store per pixel, and forwarding takes about
/// four times as long as a core takes to issue a store, so with four bands
/// each band's update has the time it needs before its next pixel. Each band
/// adds a pass over its table, which for 8-bit pixels is at most 256
/// entries, little next to any tile.
///
/// AVX-512 places whole vectors of a row at once instead, with one table.
const U8_SORT_BANDS: usize = if cfg!(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512cd",
    target_feature = "avx512vpopcntdq"
)) {
    1
} else {
    4
};

impl OrdinalType for u8 {
    // Pivots are block-aligned ordinals, so their low `log2(block length)`
    // bits are zero and a byte can name a pivot by its block; no more bits
    // can be dropped without losing a pivot's position.
    const ORDINAL_SHIFT: usize = {
        assert!(CoordBlock::LEN.is_power_of_two());
        CoordBlock::LEN.ilog2() as usize
    };

    // Measured: byte ordinals were ahead by 2 to 5% up to radius 32 (by 6% at
    // four threads over radii 29 to 32), and behind from 33, by 3 to 4% up to
    // 36 and 26% at 48, as the tiles they allow shrink below what the radius
    // wants.
    const MAXIMUM_QUANTIZED_RADIUS: usize = 32;

    // Measured, not derived: a tile costs about 1.7 microseconds for its
    // 256-entry table, and the best side at radii 4 and 8 was 24 to 32.
    const MIN_TILE_SIDE: usize = 32;

    #[inline]
    #[expect(clippy::cast_possible_truncation)]
    fn truncate(value: u16) -> Self {
        value as Self
    }

    type PerValue<T: Zeroable> = [T; Self::PIXEL_VALUES];

    // Too few values for tracking them to pay off.
    type SeenValues = RangeFull;

    type SortTables = [Self::PerValue<SortPosition>; U8_SORT_BANDS];

    /// Sorts in `U8_SORT_BANDS` bands of rows, each with its own table.
    #[inline]
    fn sort_tile<O: OrdinalType>(
        padded_input: PaddedView<Self>,
        seen: &Self::SeenValues,
        tables: &mut Self::SortTables,
        ordinal_image: &mut [O],
        items: &mut [OmnigramItem],
    ) {
        if U8_SORT_BANDS == 1 {
            sort_in_one(padded_input, seen, &mut tables[0], ordinal_image, items);
        } else {
            sort_in_bands(padded_input, seen, tables, ordinal_image, items);
        }
    }

    /// Finds the first window's ranked value and initializes its pivot state.
    ///
    /// Returns the exact ordinal with the quantized pivot and below-pivot count.
    #[inline]
    #[tracing::instrument(level = "debug", skip_all, fields(Self = type_name::<Self>()))]
    fn solve_first_pixel(
        ordinal_input: View<Self>,
        rank: u16,
        omnigram: &Omnigram<'_>,
        region: CircularRegion<'_>,
        _window: &mut [Self; CircularKernel::MAXIMUM_SUPPORT],
        select: BitSelect,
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
        let ordinal = block_start + select.nth(block.cmp(region), rank - pivot.count);

        SolvedColumn { ordinal, pivot }
    }

    /// Resolves a forwarded quantized solution against its source coordinate.
    ///
    /// Returns the exact ordinal and the corrected quantized pivot count.
    #[inline]
    #[tracing::instrument(level = "debug", skip_all, fields(Self = type_name::<Self>()))]
    fn incorporate_forwarded_solution(
        solution: Self,
        target: TileCoord,
        rank: u16,
        omnigram: &Omnigram<'_>,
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
}

impl OrdinalType for u16 {
    // A 16-bit ordinal names a pixel exactly, so nothing is discarded.
    const ORDINAL_SHIFT: usize = 0;

    // Never: with 16-bit pixels, 16-bit ordinals were faster at every radius
    // measured, 4 to 48, by 1% to 48%.
    const MAXIMUM_QUANTIZED_RADIUS: usize = 0;

    // Measured, not derived: a tile costs about 7.9 microseconds for its
    // 65,536-entry table, and the best side at radii 4 and 8 was 40 to 48.
    const MIN_TILE_SIDE: usize = 48;

    #[inline]
    fn truncate(value: u16) -> Self {
        value
    }

    type PerValue<T: Zeroable> = [T; Self::PIXEL_VALUES];

    type SeenValues = RangeInclusive<usize>;

    #[allow(
        clippy::use_self,
        reason = "`SortPosition` is `Self` only on some targets"
    )]
    type SortTables = Self::PerValue<SortPosition>;

    /// Sorts with one table, unlike bytes. Each band would add a pass over
    /// its own table, as long as the tile's value range, which for 16-bit
    /// pixels compares with the tile's pixel count. And 16-bit data is
    /// rarely quantised coarsely enough for neighbouring pixels to be equal
    /// often, so bands would have little to overlap.
    #[inline]
    fn sort_tile<O: OrdinalType>(
        padded_input: PaddedView<Self>,
        seen: &Self::SeenValues,
        tables: &mut Self::SortTables,
        ordinal_image: &mut [O],
        items: &mut [OmnigramItem],
    ) {
        sort_in_one(padded_input, seen, tables, ordinal_image, items);
    }

    /// Finds the first window's ranked value and initializes its pivot state.
    ///
    /// Returns the exact ordinal with a 64-value-aligned pivot and count.
    #[inline]
    #[tracing::instrument(level = "debug", skip_all, fields(Self = type_name::<Self>()))]
    fn solve_first_pixel(
        ordinal_input: View<Self>,
        rank: u16,
        _omnigram: &Omnigram<'_>,
        region: CircularRegion<'_>,
        window: &mut [Self; CircularKernel::MAXIMUM_SUPPORT],
        _select: BitSelect,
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
        let pivot_val = pivot - pivot % CoordBlock::LEN_U16;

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
    #[inline]
    #[tracing::instrument(level = "debug", skip_all, fields(Self = type_name::<Self>()))]
    fn incorporate_forwarded_solution(
        solution: Self,
        _target: TileCoord,
        rank: u16,
        omnigram: &Omnigram<'_>,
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

        // Aligns to the start of this block, dropping the window values below
        // the solution in it. An already aligned solution stays in place, as
        // there is nothing below it to drop. Aligning upward instead would
        // take the same work, but overflow 16 bits past the last block.
        let pivot = Pivot {
            value: block_start,
            count: below_solution - count_ones(members & !from_solution),
        };

        SolvedColumn {
            ordinal: solution,
            pivot,
        }
    }
}

/// Holds the kernel, rank, and inverse map used to scan an ordinal tile.
struct OrdinalFilter<'a> {
    /// Circular geometry used to scan this tile.
    kernel: &'a CircularKernel,
    /// One-based position of the requested value within the window support.
    rank: u16,
    /// Sorted pixels and coordinates used to map ordinals back to source data.
    omnigram: &'a Omnigram<'a>,
    /// How to find a set bit by its rank on this processor.
    select: BitSelect,
}

impl<'a> OrdinalFilter<'a> {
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
        // sums over the transposed rows need no scalar remainder. The padding
        // is never written: the scratch starts out zeroed, every block of
        // one filter lays the rows out alike, and the loop below writes only
        // the kernel's rows, all of them at every step.
        let kernel_width_ceil =
            (self.kernel.diameter() + 1).next_multiple_of(TRANSPOSED_ROW_ALIGNMENT);

        // One step per output column after the first.
        let steps = ordinal_input.cols - self.kernel.diameter() - 1;
        let transposed = &mut transposed[..steps * kernel_width_ceil];
        debug_assert!(transposed.chunks_exact(kernel_width_ceil).all(|step| {
            step[self.kernel.diameter() + 1..]
                .iter()
                .all(|pixels| pixels.left == O::default() && pixels.right == O::default())
        }));

        // The first window sits in the tile's corner, so the kernel's rows and
        // spans are the tile's.
        for (row, span) in zip(ordinal_input.rows(), self.kernel.row_spans()) {
            let (left_start, right_start) = span.extent.into_inner();

            // Each step drops the previous window's left pixel in this row
            // and takes in its own right pixel. The transposed rows below
            // cut both off after the last step.
            let left = &row[left_start..];
            let right = &row[right_start + 1..];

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
    fn solve_first_row<O: OrdinalType, C: OrdinalType>(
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
            self.select,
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
                let ordinal_output = cur_pivot.as_mut().search_up_down(
                    region,
                    self.rank,
                    self.omnigram,
                    self.select,
                );

                *cardinal_output = self.omnigram.pixel(ordinal_output);

                cur_pivot
            });

        pivots.store(first_pivot.chain(steps));
    }

    /// Produces the first output row and each column's pivot state from the
    /// solutions the previous tile forwarded for its overlapping last row.
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
    fn resume_first_row<O: OrdinalType, C: OrdinalType>(
        &self,
        ordinal_input: View<O>,
        offsets: &[PixelOffset],
        cardinal_output: &mut [C],
        pivots: &mut Pivots<'_, O>,
    ) {
        let resumed =
            izip!(0.., cardinal_output, offsets).map(|(col, cardinal_output, &offset)| {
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
    fn new(
        kernel: &'a CircularKernel,
        percentile: f32,
        omnigram: &'a Omnigram,
        select: BitSelect,
    ) -> Self {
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
            select,
        }
    }

    /// Produces cardinal values for an ordinal tile and maintains its edge offsets.
    ///
    /// `cardinal_output` holds the output rows, each narrower than the input by
    /// the kernel diameter.
    ///
    /// With `has_previous_tile`, the first row starts from the solutions that
    /// tile left in `scratch`. With `has_next_tile`, the input extends one
    /// row further down, and that row's solutions are left there in turn
    /// instead of being written.
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
    fn apply<O: OrdinalType, C: OrdinalType>(
        self,
        ordinal_input: View<O>,
        has_previous_tile: bool,
        has_next_tile: bool,
        cardinal_output: ViewMut<C>,
        scratch: &mut FilterScratch<O>,
    ) {
        let output_width = ordinal_input.cols - self.kernel.diameter();
        // Consistency checks.
        debug_assert_eq!(
            ordinal_input.rows,
            cardinal_output.rows + usize::from(has_next_tile) + self.kernel.diameter()
        );
        debug_assert!(output_width <= MedianFilter::MAX_OUTPUT_TILE_COLS);

        let mut output_rows = cardinal_output.into_rows();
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
        let offsets = &mut scratch.forwarded[..output_width];
        if has_previous_tile {
            self.resume_first_row(ordinal_input, offsets, first_output_row, &mut pivot);
        } else {
            let scratch = &mut scratch.first_row;
            self.solve_first_row(ordinal_input, first_output_row, &mut pivot, scratch);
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
            for (offset, SolvedPixel { region, ordinal }) in zip(offsets, solutions) {
                *offset = region.offset_of(self.omnigram.coord(ordinal));
            }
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
                ordinal: pivot.search_up_down(region, self.rank, self.omnigram, self.select),
            }
        })
    }
}

/// Applies the median filter using shared circular-kernel geometry.
struct MedianFilter {
    kernel: CircularKernel,
    /// How to find a set bit by its rank on this processor.
    select: BitSelect,
}

/// Output tile and block dimensions chosen for a kernel and ordinal type.
struct TileLayout {
    /// Width of one column of output tiles, and the number of output rows
    /// one tile solves, including the one it may forward to the next tile
    /// instead of writing.
    tile_side: usize,
    /// Number of output rows covered by one block of vertically adjacent tiles.
    block_rows: usize,
}

impl MedianFilter {
    /// Output tile sides are multiples of this.
    const TILE_SIDE_ALIGNMENT: usize = 8;

    /// Scale of the output tile side, which grows as this times the
    /// two-thirds power of the radius.
    ///
    /// Sorting an input tile costs per output pixel in proportion to its
    /// overlap with its neighbours, `(x + d)² / x²` for a square output tile
    /// of side `x` and a kernel of diameter `d`, which favours big tiles.
    /// Searching the tile's blocks of ordinals for each pixel's median costs
    /// in proportion to the tile's pixel count over the radius, `(x + d)² / r`,
    /// which favours small ones. The sum is smallest at
    /// `x³ = 2·a·r² / c`, where `a` and `c` are the costs per unit of the two
    /// terms. Fitting them to counts of the work gave `x ≈ 7.2·r^(2/3)` for
    /// byte pixels and `8.8·r^(2/3)` for 16-bit pixels, and the cost is flat
    /// around the minimum, so one value serves both: timed against 6, 7 and 9
    /// on both pixel types, 8 was as good as any.
    const TILE_SIDE_SCALE: usize = 8;

    /// Most columns an output tile can have: those a radius of one leaves.
    const MAX_OUTPUT_TILE_COLS: usize =
        (MAX_TILE_SIDE - 2) / Self::TILE_SIDE_ALIGNMENT * Self::TILE_SIDE_ALIGNMENT;

    /// Target number of output pixels processed in one Rayon block: as many
    /// as the largest input tile has pixels.
    const TARGET_OUTPUT_PIXELS_PER_BLOCK: usize = MAX_TILE_PIXELS;

    /// Creates a filter configured for `radius`.
    fn new(radius: usize) -> Self {
        Self {
            kernel: CircularKernel::new(radius),
            select: BitSelect::detect(),
        }
    }

    /// Selects tile and block dimensions for ordinal type `O` and pixel type `C`.
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn tile_layout<O: OrdinalType, C: OrdinalType>(&self) -> TileLayout {
        debug_assert!(self.kernel.radius <= MAX_RADIUS as usize);

        // Output tiles are squares: everything that depends on their shape
        // is symmetric in rows and columns, bar the one row each leaves to
        // the next. Their side is as the balance of sorting and searching
        // sets it, but not below what a tile's fixed cost needs, nor above
        // what the input tile's ordinals and coordinates can number.
        let balanced = Self::TILE_SIDE_SCALE as f64 * (self.kernel.radius as f64).powf(2.0 / 3.0);
        let side = max(balanced.round() as usize, C::MIN_TILE_SIDE);
        let side = min(side, O::MAX_INPUT_SIDE - self.kernel.diameter());
        let tile_side = side - side % Self::TILE_SIDE_ALIGNMENT;

        // Blocks are stacks of tiles rather than entire columns. (The finer
        // granularity helps load-balance the work across threads.)
        let tiles_per_block = max(1, Self::TARGET_OUTPUT_PIXELS_PER_BLOCK / tile_side.pow(2));
        // Each tile leaves its last row to the next, which starts from it.
        let block_rows = tiles_per_block * (tile_side - 1);

        TileLayout {
            tile_side,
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
        input_block: PaddedView<C>,
        tile_side: usize,
        output_rows: ViewMut<C>,
        scratch: &mut BlockScratch<O, C>,
    ) {
        let diameter = self.kernel.diameter();
        debug_assert_eq!(input_block.rows, output_rows.rows + diameter);

        // Steps down the column of tiles, processing them sequentially. A
        // tile also solves the first row of the tile below it, which starts
        // from those solutions instead of from scratch.
        let written_rows = tile_side - 1;
        let block_rows = output_rows.rows;
        for (top, output_tile) in zip((0..).step_by(written_rows), output_rows.bands(written_rows))
        {
            let has_next_tile = top + written_rows < block_rows;
            let solved_rows = output_tile.rows + usize::from(has_next_tile);

            let input_tile =
                input_block.sub(top..top + solved_rows + diameter, 0..input_block.cols);
            let tile = Omnigram::transform(input_tile, &mut scratch.tile);

            OrdinalFilter::new(&self.kernel, 0.5, &tile.omnigram, self.select).apply::<O, C>(
                tile.image,
                top > 0,
                has_next_tile,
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
    fn apply_array_impl<O: OrdinalType, C: OrdinalType>(
        &self,
        input: PaddedView<C>,
        output: &mut [C],
    ) {
        let diameter = self.kernel.diameter();
        let cols = input.cols - diameter;
        debug_assert_eq!(output.len(), (input.rows - diameter) * cols);

        let TileLayout {
            tile_side,
            block_rows,
        } = self.tile_layout::<O, C>();

        ViewMut::new(output, cols)
            .par_bands(block_rows)
            .enumerate()
            .for_each(|(band, output_band)| {
                let top = band * block_rows;
                let rows = output_band.rows;
                output_band.par_blocks(tile_side).enumerate().for_each_init(
                    bytemuck::zeroed_box::<BlockScratch<O, C>>,
                    |scratch, (block, output_block)| {
                        let left = block * tile_side;
                        // Every output region reads the same region of the
                        // padded input, extended by the kernel diameter.
                        let input_block = input.sub(
                            top..top + rows + diameter,
                            left..left + output_block.cols + diameter,
                        );
                        self.process_block::<O, C>(input_block, tile_side, output_block, scratch);
                    },
                );
            });
    }

    /// Chooses the compact or exact ordinal representation for the image radius.
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>()))]
    fn apply_array<C: OrdinalType>(&self, input: PaddedView<C>, output: &mut [C]) {
        if self.kernel.radius <= C::MAXIMUM_QUANTIZED_RADIUS {
            self.apply_array_impl::<u8, _>(input, output);
        } else {
            self.apply_array_impl::<u16, _>(input, output);
        }
    }

    /// Applies the filter and returns an image of the original size.
    ///
    /// Treats the image as surrounded by zeros, without copying it into a
    /// padded one, and uses the 0.5 percentile to select the median.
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

        self.apply_array(PaddedView::new(View::new(img, w), radius), &mut out);

        out
    }
}

/// Largest radius [`median_filter`] accepts.
///
/// An input tile must still fit, beside the window's diameter, the narrowest
/// output tile, and windows this large always use 16-bit ordinals. The window
/// test also clamps each coordinate difference to `i8::MAX`, which keeps the
/// result only while a clamped difference lands outside every window: the
/// squared-distance threshold, `(r + 0.5)²` rounded down, must stay below
/// `i8::MAX²`, which holds up to `r = i8::MAX - 1`.
#[expect(clippy::cast_possible_truncation)]
pub const MAX_RADIUS: u32 = {
    let tiles = (MAX_TILE_SIDE - MedianFilter::TILE_SIDE_ALIGNMENT) as u32 / 2;
    let window_test = i8::MAX as u32 - 1;
    if tiles < window_test {
        tiles
    } else {
        window_test
    }
};

/// The error for a radius above [`MAX_RADIUS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RadiusTooLarge;

impl fmt::Display for RadiusTooLarge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "median filter radius is above {MAX_RADIUS}")
    }
}

impl Error for RadiusTooLarge {}

/// Applies a circular-window median filter with zero padding at image edges.
///
/// A `radius` of zero returns an unchanged copy of the input image.
///
/// # Errors
///
/// Returns [`RadiusTooLarge`] if `radius` is above [`MAX_RADIUS`].
#[expect(private_bounds)] // the panics here are unreachable
pub fn median_filter<O: OrdinalType>(
    img: &ImageBuffer<Luma<O>, Vec<O>>,
    radius: u32,
) -> Result<ImageBuffer<Luma<O>, Vec<O>>, RadiusTooLarge> {
    if radius > MAX_RADIUS {
        return Err(RadiusTooLarge);
    }
    if radius == 0 {
        return Ok(img.clone());
    }

    Ok(MedianFilter::new(radius as usize).apply(img))
}

#[cfg(test)]
mod tests {
    use super::nth_bit_pos_broadword;

    /// The broadword select agrees with counting bits one at a time, for
    /// every set bit of masks from a fixed pseudo-random sequence and of
    /// masks with a single run of set bits.
    #[test]
    fn broadword_select() {
        let reference = |mask: u64, n: u16| {
            (0..64)
                .filter(|&bit| mask >> bit & 1 == 1)
                .nth(usize::from(n) - 1)
                .unwrap()
        };
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let random = std::iter::from_fn(|| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            Some(state)
        });
        let runs = (0..64)
            .flat_map(|start| (1..=64 - start).map(move |len| u64::MAX >> (64 - len) << start));
        for mask in random.take(10_000).chain(runs).chain([u64::MAX]) {
            for n in 1..=u16::try_from(mask.count_ones()).unwrap() {
                assert_eq!(
                    nth_bit_pos_broadword(mask, n),
                    reference(mask, n),
                    "mask {mask:#x}, n {n}"
                );
            }
        }
    }
}
