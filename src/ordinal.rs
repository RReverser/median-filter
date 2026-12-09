use std::any::type_name;
use std::fmt::Debug;
use std::iter::zip;
use std::ops::{Add, IndexMut, RangeFull, RangeInclusive, Sub};

use bytemuck::{Pod, Zeroable};

use crate::arch::Arch;
use crate::bits::count_ones;
use crate::geometry::{CircularRegion, TileCoord};
use crate::kernel::CircularKernel;
use crate::omnigram::{BlockAxis, CoordBlock, Omnigram, OmnigramItem, OrdinalInBlock, WideBlock};
use crate::pivot::{Pivot, SolvedColumn, TRANSPOSE_BLOCK, TRANSPOSED_ROW_ALIGNMENT};
use crate::sort::{SeenValues, sort_in_bands, sort_in_one};
use crate::tile::{MAX_WIDE_TILE_SIDE, SortPosition, tile_buffer_len};
use crate::view::{PaddedView, View};

/// A pixel type the filter takes: how its values index tables, and how its
/// tiles are sorted.
pub trait OrdinalType:
    'static + Pod + Default + image::Primitive + Into<u16> + Sync + Send
{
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

    /// The tables `sort_tile` counts pixel values in, zero between sorts,
    /// of positions `P`.
    type SortTables<P: SortPosition>: Zeroable + Send;

    /// Sorts a tile's pixels by counting, placing each with its coordinate
    /// in `items` and writing its position to `ordinal_image`.
    ///
    /// `seen` covers every pixel value of the tile, its border's zeros too.
    fn sort_tile<O: Ordinal>(
        padded_input: PaddedView<Self>,
        seen: &Self::SeenValues,
        tables: &mut Self::SortTables<O::Position>,
        ordinal_image: &mut [O::Stored],
        items: &mut [OmnigramItem<O::Axis>],
    );

    /// Largest radius at which filtering this pixel type compresses ordinals
    /// to bytes, which leaves less room for tiles but makes pivots smaller,
    /// or `None` if it never does.
    const MAXIMUM_QUANTIZED_RADIUS: Option<usize>;

    /// Smallest output tile side worth sorting a tile of this pixel type for,
    /// since each tile pays for its table of pixel values.
    const MIN_TILE_SIDE: usize;

    /// Smallest radius at which filtering this pixel type takes block
    /// ordinals and 16-bit coordinates, whose window tests cost more, but
    /// whose tiles can be as large as the radius wants, where exact 16-bit
    /// ordinals and byte coordinates leave room for only small ones.
    const MIN_WIDE_RADIUS: usize;
}

/// How the ordinal image numbers a tile's pixels: their positions in the
/// tile's sorted order, whole or with low bits dropped, and how the
/// filter's windows search them.
pub trait Ordinal: 'static + Pod + Default + Ord + Debug + Sync + Send {
    /// Whether count updates compare these ordinals as bytes, twice as many
    /// to a vector as 16-bit lanes.
    const BYTES: bool = false;

    /// An ordinal as the ordinal image holds it: with its top bit flipped,
    /// as a signed integer, which orders the same.
    //
    // Count updates compare ordinals against pivots in vectors, and a
    // signed comparison takes one instruction where an unsigned one takes
    // two, as on x86 without AVX-512. Elsewhere both take one.
    type Stored: Pod + Ord + Default + Into<i16> + Sync + Send;

    /// The tile coordinates this encoding's tiles need.
    type Axis: BlockAxis;

    /// Positions in the sort's tables: wide enough to count the pixels of
    /// the largest tile.
    type Position: SortPosition;

    /// An array of a `T` for each pixel of the largest input tile and the
    /// spare ones after them; see `tile_buffer_len`.
    type TileBuffer<T: Pod + Send + Sync>: Zeroable + Send + Sync + AsRef<[T]> + AsMut<[T]>;

    /// An array of the blocks of the largest input tile's coordinates.
    type CoordBlocks: Zeroable
        + Send
        + Sync
        + AsMut<[<Self::Axis as BlockAxis>::Block]>
        + AsRef<[<Self::Axis as BlockAxis>::Block]>;

    /// This ordinal as the ordinal image holds it.
    fn store(self) -> Self::Stored;

    /// The ordinal `stored` holds.
    fn load(stored: Self::Stored) -> Self;

    /// 64 ordinals stored as bytes, where `BYTES`, in one 512-bit vector.
    // LLVM's tuning for Intel AVX-512 CPUs vectorizes plain code at 256
    // bits, and the halves then take an extra instruction to join.
    #[inline]
    fn store_bytes(_values: &[Self; 64]) -> [i8; 64] {
        unreachable!("only byte ordinals are compared as bytes")
    }

    /// Stored ordinals as bytes, where `BYTES`.
    #[inline]
    fn stored_bytes<const N: usize>(_stored: &[Self::Stored; N]) -> &[i8; N] {
        unreachable!("only byte ordinals are compared as bytes")
    }

    /// Moves each kernel row's pixel at each step, `rows[row][step]`, to
    /// `dst[step * stride + first_row + row]`, in blocks of steps, and
    /// returns how many steps the blocks covered.
    fn transpose_rows(
        arch: impl Arch,
        rows: [&[Self::Stored]; TRANSPOSE_BLOCK],
        steps: usize,
        dst: &mut [Self::Stored],
        stride: usize,
        first_row: usize,
    ) -> usize;

    /// How many more of `entering` than of `leaving` lie below `pivot`, for
    /// rows of the same whole number of `TRANSPOSED_ROW_ALIGNMENT`s.
    fn count_change(
        arch: impl Arch,
        entering: &[Self::Stored],
        leaving: &[Self::Stored],
        pivot: Self::Stored,
    ) -> i16;

    /// Most rows or columns of an input tile this ordinal encoding can number.
    const MAX_INPUT_SIDE: usize;

    /// Number of low-order bits discarded by this ordinal encoding.
    const ORDINAL_SHIFT: usize;

    /// Converts an exact ordinal to this encoding, discarding its low
    /// `ORDINAL_SHIFT` bits.
    fn from_exact(ordinal: u32) -> Self;

    /// Converts this encoded ordinal to the exact scale: exactly, or to the
    /// first of the ordinals it stands for.
    fn to_exact(self) -> u32;

    /// Finds the first window's ranked value and initializes its pivot state.
    ///
    /// Places the exact cardinal solution in `cardinal_output(0, 0)` and the
    /// quantized pivot and count values in `pivot` and `count`.
    fn solve_first_pixel(
        ordinal_input: View<Self::Stored>,
        rank: u16,
        omnigram: &Omnigram<'_, Self::Axis>,
        region: CircularRegion<'_, Self::Axis>,
        window: &mut [Self; CircularKernel::MAXIMUM_SUPPORT],
        arch: impl Arch,
    ) -> SolvedColumn<Self>;

    /// Rebuilds a column's solution and pivot state from a forwarded pixel.
    ///
    /// `solution` is this encoding's ordinal for the pixel at `target`, which
    /// the previous tile found to be the `rank`th value of `region`. Returns
    /// its exact ordinal with an aligned pivot and matching count.
    fn incorporate_forwarded_solution(
        solution: Self,
        target: TileCoord<Self::Axis>,
        rank: u16,
        omnigram: &Omnigram<'_, Self::Axis>,
        region: CircularRegion<'_, Self::Axis>,
        arch: impl Arch,
    ) -> SolvedColumn<Self>;
}

/// Bands of rows the sort of an 8-bit tile counts and places side by side.
//
// A pixel equal to the one before it in its band has to wait for that
// one's table update: loaded, incremented, stored, and the store forwarded
// to the next load. With 256 values, neighbouring pixels are often equal.
// The counting loop does one store per pixel, and forwarding takes about
// four times as long as a core takes to issue a store, so with four bands
// each band's update has the time it needs before its next pixel. Each band
// adds a pass over its table, which for 8-bit pixels is at most 256
// entries, little next to any tile.
pub const U8_SORT_BANDS: usize = 4;

impl Ordinal for u8 {
    const BYTES: bool = true;

    type Axis = Self;

    type Position = u16;

    type TileBuffer<T: Pod + Send + Sync> = [T; tile_buffer_len(Self::MAX_INPUT_SIDE)];

    type CoordBlocks = [CoordBlock; Self::MAX_INPUT_SIDE.pow(2) / CoordBlock::LEN];

    // Pivots are block-aligned, so a byte that names a pixel's block can
    // number tiles of up to 256 blocks.
    const MAX_INPUT_SIDE: usize = (Self::PIXEL_VALUES << Self::ORDINAL_SHIFT).isqrt();

    #[inline]
    #[expect(clippy::cast_possible_truncation)]
    fn from_exact(ordinal: u32) -> Self {
        let value = ordinal >> Self::ORDINAL_SHIFT;
        debug_assert!(Self::try_from(value).is_ok());
        value as Self
    }

    #[inline]
    fn to_exact(self) -> u32 {
        u32::from(self) << Self::ORDINAL_SHIFT
    }

    type Stored = i8;

    #[inline]
    fn store(self) -> Self::Stored {
        (self ^ 0x80).cast_signed()
    }

    #[inline]
    fn load(stored: Self::Stored) -> Self {
        stored.cast_unsigned() ^ 0x80
    }

    #[inline]
    fn store_bytes(values: &[Self; 64]) -> [i8; 64] {
        bytemuck::must_cast(wide::u8x64::new(*values) ^ wide::u8x64::splat(0x80))
    }

    #[inline]
    fn stored_bytes<const N: usize>(stored: &[Self::Stored; N]) -> &[i8; N] {
        stored
    }

    #[inline]
    fn count_change(arch: impl Arch, entering: &[i8], leaving: &[i8], pivot: i8) -> i16 {
        let pivot = wide::i8x16::splat(pivot);
        count_change(
            arch,
            entering,
            leaving,
            |pixels| wide::i8x16::new(*pixels).simd_lt(pivot),
            wide::i16x16::from_i8x16,
        )
    }

    /// A block of 16 rows by 16 steps.
    #[inline]
    fn transpose_rows(
        arch: impl Arch,
        rows: [&[i8]; TRANSPOSE_BLOCK],
        steps: usize,
        dst: &mut [i8],
        stride: usize,
        first_row: usize,
    ) -> usize {
        transpose_blocks(rows, steps, dst, stride, first_row, |rows| {
            bytemuck::must_cast(
                arch.transpose_bytes(std::array::from_fn(|row| wide::i8x16::new(*rows[row]))),
            )
        })
    }

    // Pivots are block-aligned ordinals, so their low `log2(block length)`
    // bits are zero and a byte can name a pivot by its block; no more bits
    // can be dropped without losing a pivot's position.
    const ORDINAL_SHIFT: usize = {
        assert!(CoordBlock::LEN.is_power_of_two());
        CoordBlock::LEN.ilog2() as usize
    };

    /// Finds the first window's ranked value and initializes its pivot state.
    ///
    /// Returns the exact ordinal with the quantized pivot and below-pivot count.
    #[inline]
    #[tracing::instrument(level = "debug", skip_all, fields(Self = type_name::<Self>()))]
    fn solve_first_pixel(
        ordinal_input: View<Self::Stored>,
        rank: u16,
        omnigram: &Omnigram<'_>,
        region: CircularRegion<'_>,
        _window: &mut [Self; CircularKernel::MAXIMUM_SUPPORT],
        arch: impl Arch,
    ) -> SolvedColumn<Self> {
        // Makes a histogram of the top left circular ROI.
        let mut hist = [0u16; 256];
        for &value in region.rows(ordinal_input).flatten() {
            hist[usize::from(Self::load(value))] += 1;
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
        } = omnigram.block_of(pivot.value.to_exact());
        let ordinal =
            block_start + u32::from(arch.nth_set_bit(block.cmp(region, arch), rank - pivot.count));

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
        arch: impl Arch,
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
            .locate_coord_from(solution.to_exact(), target, arch)
            .unwrap_or_else(|| unreachable!());

        // The window values below the pivot are those below the solution,
        // less the ones that share its block.
        let below_in_block = block.cmp(region, arch) & !(u64::MAX << index);

        SolvedColumn {
            ordinal: block_start + u32::from(index),
            pivot: Pivot {
                value: solution,
                count: rank - 1 - count_ones(below_in_block),
            },
        }
    }
}

impl OrdinalType for u8 {
    // Measured: byte ordinals were ahead by 2 to 5% up to radius 32 (by 6% at
    // four threads over radii 29 to 32), and behind from 33, by 3 to 4% up to
    // 36 and 26% at 48, as the tiles they allow shrink below what the radius
    // wants.
    const MAXIMUM_QUANTIZED_RADIUS: Option<usize> = Some(32);

    // Measured, not derived: a tile costs about 1.7 microseconds for its
    // 256-entry table, and the best side at radii 4 and 8 was 24 to 32.
    const MIN_TILE_SIDE: usize = 32;

    // Measured on RGBA and grayscale images: behind by 10 to 30% up to
    // radius 108, where exact ordinals' tiles have 32 to 40 output columns,
    // level at 110, and ahead from there, 12 times as fast at 124.
    const MIN_WIDE_RADIUS: usize = 110;

    #[inline]
    #[expect(clippy::cast_possible_truncation)]
    fn truncate(value: u16) -> Self {
        value as Self
    }

    type PerValue<T: Zeroable> = [T; Self::PIXEL_VALUES];

    // Too few values for tracking them to pay off.
    type SeenValues = RangeFull;

    type SortTables<P: SortPosition> = [Self::PerValue<P>; U8_SORT_BANDS];

    /// Sorts in `U8_SORT_BANDS` bands of rows, each with its own table.
    #[inline]
    fn sort_tile<O: Ordinal>(
        padded_input: PaddedView<Self>,
        seen: &Self::SeenValues,
        tables: &mut Self::SortTables<O::Position>,
        ordinal_image: &mut [O::Stored],
        items: &mut [OmnigramItem<O::Axis>],
    ) {
        sort_in_bands::<Self, O, U8_SORT_BANDS>(padded_input, seen, tables, ordinal_image, items);
    }
}

impl Ordinal for u16 {
    // A 16-bit ordinal names a pixel exactly, so nothing is discarded.
    const ORDINAL_SHIFT: usize = 0;

    type Axis = u8;

    type Position = Self;

    type TileBuffer<T: Pod + Send + Sync> = [T; tile_buffer_len(Self::MAX_INPUT_SIDE)];

    type CoordBlocks = [CoordBlock; Self::MAX_INPUT_SIDE.pow(2) / CoordBlock::LEN];

    // As many pixels as it can name.
    const MAX_INPUT_SIDE: usize = 1 << u8::BITS;

    #[inline]
    #[expect(clippy::cast_possible_truncation)]
    fn from_exact(ordinal: u32) -> Self {
        debug_assert!(Self::try_from(ordinal).is_ok());
        ordinal as Self
    }

    #[inline]
    fn to_exact(self) -> u32 {
        u32::from(self)
    }

    type Stored = i16;

    #[inline]
    fn count_change(arch: impl Arch, entering: &[i16], leaving: &[i16], pivot: i16) -> i16 {
        let pivot = wide::i16x16::splat(pivot);
        count_change(
            arch,
            entering,
            leaving,
            |pixels| wide::i16x16::new(*pixels).simd_lt(pivot),
            |lanes| lanes,
        )
    }

    /// A block of 16 rows by 8 steps.
    #[inline]
    fn transpose_rows(
        arch: impl Arch,
        rows: [&[i16]; TRANSPOSE_BLOCK],
        steps: usize,
        dst: &mut [i16],
        stride: usize,
        first_row: usize,
    ) -> usize {
        transpose_blocks(rows, steps, dst, stride, first_row, |rows| {
            bytemuck::must_cast(
                arch.transpose_words(std::array::from_fn(|row| wide::i16x8::new(*rows[row]))),
            )
        })
    }

    #[inline]
    fn store(self) -> Self::Stored {
        (self ^ 0x8000).cast_signed()
    }

    #[inline]
    fn load(stored: Self::Stored) -> Self {
        stored.cast_unsigned() ^ 0x8000
    }

    /// Finds the first window's ranked value and initializes its pivot state.
    ///
    /// Returns the exact ordinal with a 64-value-aligned pivot and count.
    #[inline]
    #[tracing::instrument(level = "debug", skip_all, fields(Self = type_name::<Self>()))]
    fn solve_first_pixel(
        ordinal_input: View<Self::Stored>,
        rank: u16,
        _omnigram: &Omnigram<'_>,
        region: CircularRegion<'_>,
        window: &mut [Self; CircularKernel::MAXIMUM_SUPPORT],
        _arch: impl Arch,
    ) -> SolvedColumn<Self> {
        // Gathers pixels from the top left circular ROI.
        let pixels = region.rows(ordinal_input).flatten();
        let len = zip(&mut *window, pixels)
            .map(|(dst, &pixel)| *dst = Self::load(pixel))
            .count();
        let top_left_pixels = &mut window[..len];

        // Finds the 'rank'th value in the top left circular ROI, which is the
        // result for this output pixel.
        let rank_idx = usize::from(rank) - 1;
        let (smaller, &mut pivot, _) = top_left_pixels.select_nth_unstable(rank_idx);

        let ordinal_output = u32::from(pivot);

        // Rounds down to multiple of 64 for SIMD-friendliness.
        let pivot_val = pivot - pivot % CoordBlock::LEN_U16;

        // Counts the number of pixels in the top left circular ROI that are below
        // the aligned pivot, in the count's own width, which the window fits.
        let count = smaller.iter().map(|&p| Self::from(p < pivot_val)).sum();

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
        arch: impl Arch,
    ) -> SolvedColumn<Self> {
        // The ordinal is exact, so it is the solution; all that's left is to
        // move the pivot to a block boundary for SIMD-friendliness.
        let below_solution = rank - 1;
        let OrdinalInBlock {
            block,
            block_start,
            index: ordinal_in_block,
        } = omnigram.block_of(u32::from(solution));
        let members = block.cmp(region, arch);
        let from_solution = u64::MAX << ordinal_in_block;

        // Aligns to the start of this block, dropping the window values below
        // the solution in it. An already aligned solution stays in place, as
        // there is nothing below it to drop. Aligning upward instead would
        // take the same work, but overflow 16 bits past the last block.
        let pivot = Pivot {
            value: Self::from_exact(block_start),
            count: below_solution - count_ones(members & !from_solution),
        };

        SolvedColumn {
            ordinal: u32::from(solution),
            pivot,
        }
    }
}

impl OrdinalType for u16 {
    // With 16-bit pixels, 16-bit ordinals were faster at every radius
    // measured, 4 to 48, by 1% to 48%.
    const MAXIMUM_QUANTIZED_RADIUS: Option<usize> = None;

    // Measured, not derived: a tile costs about 7.9 microseconds for its
    // 65,536-entry table, and the best side at radii 4 and 8 was 40 to 48.
    const MIN_TILE_SIDE: usize = 48;

    // Measured: behind by up to 10% up to radius 104, and ahead from 106,
    // where the sort's larger tiles of 16-bit pixels pay off sooner, by 10
    // to 50% up to 112 and over 20 times as fast at 124.
    const MIN_WIDE_RADIUS: usize = 106;

    #[inline]
    fn truncate(value: u16) -> Self {
        value
    }

    type PerValue<T: Zeroable> = [T; Self::PIXEL_VALUES];

    type SeenValues = RangeInclusive<usize>;

    type SortTables<P: SortPosition> = Self::PerValue<P>;

    /// Sorts with one table, unlike bytes.
    //
    // Each band would add a pass over its own table, as long as the tile's
    // value range, which for 16-bit pixels compares with the tile's pixel
    // count. And 16-bit data is rarely quantised coarsely enough for
    // neighbouring pixels to be equal often, so bands would have little to
    // overlap.
    #[inline]
    fn sort_tile<O: Ordinal>(
        padded_input: PaddedView<Self>,
        seen: &Self::SeenValues,
        tables: &mut Self::SortTables<O::Position>,
        ordinal_image: &mut [O::Stored],
        items: &mut [OmnigramItem<O::Axis>],
    ) {
        sort_in_one::<Self, O>(padded_input, seen, tables, ordinal_image, items);
    }
}

/// An ordinal that names its pixel's block of `CoordBlock::LEN` ordinals,
/// in 16 bits, for tiles too wide for byte coordinates or exact 16-bit
/// ordinals.
///
/// Pivots are block-aligned, so comparing a pixel's block with a pivot's
/// tells whether it lies below the pivot as its exact ordinal would: count
/// updates lose nothing. Only a window's first solution and a forwarded one
/// need the exact ordinal, which the omnigram's block then gives, as for
/// byte ordinals.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, PartialOrd, Ord, Zeroable, Pod)]
#[repr(transparent)]
pub struct Blocks(u16);

impl Ordinal for Blocks {
    const ORDINAL_SHIFT: usize = <u8 as Ordinal>::ORDINAL_SHIFT;

    type Stored = i16;

    type Axis = u16;

    type Position = u32;

    type TileBuffer<T: Pod + Send + Sync> = [T; tile_buffer_len(Self::MAX_INPUT_SIDE)];

    type CoordBlocks = [WideBlock; Self::MAX_INPUT_SIDE.pow(2) / CoordBlock::LEN];

    const MAX_INPUT_SIDE: usize = {
        assert!(MAX_WIDE_TILE_SIDE.pow(2) >> Self::ORDINAL_SHIFT <= 1 << u16::BITS);
        MAX_WIDE_TILE_SIDE
    };

    #[inline]
    fn store(self) -> i16 {
        self.0.store()
    }

    #[inline]
    fn load(stored: i16) -> Self {
        Self(u16::load(stored))
    }

    #[inline]
    fn count_change(arch: impl Arch, entering: &[i16], leaving: &[i16], pivot: i16) -> i16 {
        u16::count_change(arch, entering, leaving, pivot)
    }

    #[inline]
    fn transpose_rows(
        arch: impl Arch,
        rows: [&[i16]; TRANSPOSE_BLOCK],
        steps: usize,
        dst: &mut [i16],
        stride: usize,
        first_row: usize,
    ) -> usize {
        u16::transpose_rows(arch, rows, steps, dst, stride, first_row)
    }

    #[inline]
    #[expect(clippy::cast_possible_truncation)]
    fn from_exact(ordinal: u32) -> Self {
        let value = ordinal >> Self::ORDINAL_SHIFT;
        debug_assert!(u16::try_from(value).is_ok());
        Self(value as u16)
    }

    #[inline]
    fn to_exact(self) -> u32 {
        u32::from(self.0) << Self::ORDINAL_SHIFT
    }

    /// Selects the window's ranked block, as 16-bit ordinals select its
    /// ranked pixel, then the pixel within the block, as byte ordinals do.
    #[inline]
    #[tracing::instrument(level = "debug", skip_all, fields(Self = type_name::<Self>()))]
    fn solve_first_pixel(
        ordinal_input: View<i16>,
        rank: u16,
        omnigram: &Omnigram<'_, u16>,
        region: CircularRegion<'_, u16>,
        window: &mut [Self; CircularKernel::MAXIMUM_SUPPORT],
        arch: impl Arch,
    ) -> SolvedColumn<Self> {
        let pixels = region.rows(ordinal_input).flatten();
        let len = zip(&mut *window, pixels)
            .map(|(dst, &pixel)| *dst = Self::load(pixel))
            .count();
        let (smaller, &mut value, _) = window[..len].select_nth_unstable(usize::from(rank) - 1);
        // The window fits the count's own width.
        let count = smaller.iter().map(|&p| u16::from(p < value)).sum();

        let OrdinalInBlock {
            block, block_start, ..
        } = omnigram.block_of(value.to_exact());
        let in_block = u16::inside(block, region, arch);
        let ordinal = block_start + u32::from(arch.nth_set_bit(in_block, rank - count));

        SolvedColumn {
            ordinal,
            pivot: Pivot { value, count },
        }
    }

    /// Resolves a forwarded block against its source coordinate, as byte
    /// ordinals do.
    #[inline]
    #[tracing::instrument(level = "debug", skip_all, fields(Self = type_name::<Self>()))]
    fn incorporate_forwarded_solution(
        solution: Self,
        target: TileCoord<u16>,
        rank: u16,
        omnigram: &Omnigram<'_, u16>,
        region: CircularRegion<'_, u16>,
        arch: impl Arch,
    ) -> SolvedColumn<Self> {
        let OrdinalInBlock {
            block,
            block_start,
            index,
        } = omnigram
            .locate_coord_from(solution.to_exact(), target, arch)
            .unwrap_or_else(|| unreachable!());

        let below_in_block = u16::inside(block, region, arch) & !(u64::MAX << index);

        SolvedColumn {
            ordinal: block_start + u32::from(index),
            pivot: Pivot {
                value: solution,
                count: rank - 1 - count_ones(below_in_block),
            },
        }
    }
}

/// `Ordinal::count_change`, with `below` comparing a row's
/// `TRANSPOSED_ROW_ALIGNMENT` pixels to the pivot as a vector, all ones in
/// each lane that lies below, and `widen` taking such lanes to 16 bits.
//
// Each lane tallies its own changes first, at most one per that many
// pixels of a padded row, so they add up at the pixels' own width. Written
// with vectors: from lanes of plain integers, LLVM also vectorizes across
// the row's vectors, which gathers each lane a pixel at a time.
#[inline]
fn count_change<S: Pod, V: Pod + Add<Output = V> + Sub<Output = V>>(
    arch: impl Arch,
    entering: &[S],
    leaving: &[S],
    below: impl Fn(&[S; TRANSPOSED_ROW_ALIGNMENT]) -> V,
    widen: impl Fn(V) -> wide::i16x16,
) -> i16 {
    let entering = entering.as_chunks().0;
    let leaving = leaving.as_chunks().0;
    // A lane below is -1, so subtracting an entering one counts it up.
    let lanes = zip(entering, leaving).fold(V::zeroed(), |lanes, (entering, leaving)| {
        lanes - below(entering) + below(leaving)
    });
    let [low, high]: [wide::i16x8; 2] = bytemuck::must_cast(widen(lanes));
    arch.sum_lanes(low + high)
}

/// `Ordinal::transpose_rows` for blocks of `STEPS` steps, which
/// `transpose` turns into each step's pixels by row.
#[inline]
fn transpose_blocks<S: Copy, const STEPS: usize>(
    rows: [&[S]; TRANSPOSE_BLOCK],
    steps: usize,
    dst: &mut [S],
    stride: usize,
    first_row: usize,
    transpose: impl Fn([&[S; STEPS]; TRANSPOSE_BLOCK]) -> [[S; TRANSPOSE_BLOCK]; STEPS],
) -> usize {
    // A padded row is short enough that a block of them can't overflow, and
    // every step's rows fit in one, so neither needs checking per step.
    let stride = usize::from(u16::try_from(stride).expect("padded rows are short"));
    assert!(
        stride
            .checked_sub(first_row)
            .is_some_and(|room| room >= TRANSPOSE_BLOCK)
    );
    // Every row cut to `steps`, so its blocks provably number `blocks`.
    let blocks = steps / STEPS;
    let rows = rows.map(|row| &row[..steps].as_chunks::<STEPS>().0[..blocks]);
    for (block, dst) in zip(0..blocks, dst.chunks_exact_mut(STEPS * stride)) {
        let pixels = transpose(rows.map(|row| &row[block]));
        for (pixels, dst) in zip(pixels, dst.chunks_exact_mut(stride)) {
            dst[first_row..][..TRANSPOSE_BLOCK].copy_from_slice(&pixels);
        }
    }
    blocks * STEPS
}
