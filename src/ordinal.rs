use std::any::type_name;
use std::iter::zip;
use std::ops::{IndexMut, RangeFull, RangeInclusive};

use bytemuck::{Pod, Zeroable};

use crate::bits::{BitSelect, count_ones};
use crate::geometry::{CircularRegion, TileCoord};
use crate::kernel::CircularKernel;
use crate::omnigram::{CoordBlock, Omnigram, OmnigramItem, OrdinalInBlock};
use crate::pivot::{Pivot, SolvedColumn, TRANSPOSE_BLOCK};
use crate::sort::{SeenValues, sort_in_bands, sort_in_one};
use crate::tile::SortPosition;
use crate::view::{PaddedView, View};

/// Defines storage conversions and window operations for ordinal encodings.
pub trait OrdinalType:
    'static + Pod + Default + image::Primitive + Into<u16> + Sync + Send
{
    /// Number of distinct values of this type when it holds a pixel.
    const PIXEL_VALUES: usize = 1 << (8 * size_of::<Self>());

    /// Whether count updates compare these ordinals as bytes, twice as many
    /// to a vector as 16-bit lanes.
    const BYTES: bool = false;

    /// An ordinal as the ordinal image holds it: with its top bit flipped,
    /// as a signed integer, which orders the same.
    ///
    /// Count updates compare ordinals against pivots in vectors, and a
    /// signed comparison takes one instruction where an unsigned one takes
    /// two, as on x86 without AVX-512. Elsewhere both take one.
    type Stored: Pod + Ord + Default + Into<i16> + Sync + Send;

    /// This ordinal as the ordinal image holds it.
    fn store(self) -> Self::Stored;

    /// The ordinal `stored` holds.
    fn load(stored: Self::Stored) -> Self;

    /// Stored ordinals as bytes, where `BYTES`.
    #[inline]
    fn stored_bytes<const N: usize>(_stored: &[Self::Stored; N]) -> &[i8; N] {
        unreachable!("only byte ordinals are compared as bytes")
    }

    /// Moves each kernel row's pixel at each step, `rows[row][step]`, to
    /// `dst[step * stride + first_row + row]`, in blocks of steps, and
    /// returns how many steps the blocks covered.
    fn transpose_rows(
        rows: [&[Self::Stored]; TRANSPOSE_BLOCK],
        steps: usize,
        dst: &mut [Self::Stored],
        stride: usize,
        first_row: usize,
    ) -> usize;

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
        ordinal_image: &mut [O::Stored],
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
        ordinal_input: View<Self::Stored>,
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
pub const U8_SORT_BANDS: usize = 4;

impl OrdinalType for u8 {
    const BYTES: bool = true;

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
    fn stored_bytes<const N: usize>(stored: &[Self::Stored; N]) -> &[i8; N] {
        stored
    }

    /// Each pair of rows' bytes, interleaved, make one 16-bit lane, so two
    /// 16-bit transposes move a block of 16 rows by 16 steps.
    #[inline]
    fn transpose_rows(
        rows: [&[i8]; TRANSPOSE_BLOCK],
        steps: usize,
        dst: &mut [i8],
        stride: usize,
        first_row: usize,
    ) -> usize {
        transpose_blocks(
            rows,
            steps,
            dst,
            stride,
            first_row,
            |rows: [&[i8; 16]; 16]| {
                // With AVX2, each vector holds a row from each half of the
                // block, a 128-bit lane each, and each lane's transpose
                // leaves a step's upper rows and the step 8 later's, which
                // one permute per vector brings together with the lower rows.
                #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                {
                    use std::arch::x86_64::{
                        __m256i, _mm256_permute4x64_epi64, _mm256_unpackhi_epi8,
                        _mm256_unpacklo_epi8,
                    };
                    let rows: [__m256i; 8] = std::array::from_fn(|row| {
                        bytemuck::must_cast([*rows[row], *rows[row + 8]])
                    });
                    // SAFETY: only compiled where the target enables AVX2.
                    let pairs = std::array::from_fn(|i| unsafe {
                        let (x, y) = (rows[i % 4 * 2], rows[i % 4 * 2 + 1]);
                        if i < 4 {
                            _mm256_unpacklo_epi8(x, y)
                        } else {
                            _mm256_unpackhi_epi8(x, y)
                        }
                    });
                    let steps = transpose_lanes(pairs)
                        // SAFETY: as above.
                        .map(|steps| unsafe { _mm256_permute4x64_epi64::<0b11_01_10_00>(steps) });
                    let halves: [[[i8; 16]; 2]; 8] = bytemuck::must_cast(steps);
                    std::array::from_fn(|step| halves[step % 8][step / 8])
                }
                #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
                {
                    let rows: [wide::u8x16; 16] =
                        std::array::from_fn(|row| bytemuck::must_cast(*rows[row]));
                    let pairs = |unpack: fn(wide::u8x16, wide::u8x16) -> wide::u8x16| {
                        std::array::from_fn(|pair| {
                            bytemuck::must_cast(unpack(rows[2 * pair], rows[2 * pair + 1]))
                        })
                    };
                    bytemuck::must_cast([
                        wide::u16x8::transpose(pairs(wide::u8x16::unpack_low)),
                        wide::u16x8::transpose(pairs(wide::u8x16::unpack_high)),
                    ])
                }
            },
        )
    }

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
        ordinal_image: &mut [O::Stored],
        items: &mut [OmnigramItem],
    ) {
        sort_in_bands::<Self, O, U8_SORT_BANDS>(padded_input, seen, tables, ordinal_image, items);
    }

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
        select: BitSelect,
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

    type Stored = i16;

    /// Each half of a block of 16 rows by 8 steps transposes on its own.
    #[inline]
    fn transpose_rows(
        rows: [&[i16]; TRANSPOSE_BLOCK],
        steps: usize,
        dst: &mut [i16],
        stride: usize,
        first_row: usize,
    ) -> usize {
        transpose_blocks(
            rows,
            steps,
            dst,
            stride,
            first_row,
            |rows: [&[i16; 8]; 16]| {
                // With AVX2, each vector holds a row from each half of the
                // block, so one transpose moves both halves, a 128-bit lane
                // each.
                #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                {
                    bytemuck::must_cast(transpose_lanes(std::array::from_fn(|row| {
                        bytemuck::must_cast([*rows[row], *rows[row + 8]])
                    })))
                }
                #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
                {
                    let half = |half: usize| {
                        wide::u16x8::transpose(std::array::from_fn(|row| {
                            bytemuck::must_cast(*rows[half * 8 + row])
                        }))
                    };
                    let (upper, lower) = (half(0), half(1));
                    std::array::from_fn(|step| bytemuck::must_cast([upper[step], lower[step]]))
                }
            },
        )
    }

    #[inline]
    fn store(self) -> Self::Stored {
        (self ^ 0x8000).cast_signed()
    }

    #[inline]
    fn load(stored: Self::Stored) -> Self {
        stored.cast_unsigned() ^ 0x8000
    }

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

    #[expect(
        clippy::use_self,
        reason = "the table holds sort positions, which happen to be `u16` too"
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
        ordinal_image: &mut [O::Stored],
        items: &mut [OmnigramItem],
    ) {
        sort_in_one::<Self, O>(padded_input, seen, tables, ordinal_image, items);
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
        _select: BitSelect,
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

/// Transposes the 16-bit pixels of each 128-bit lane of eight vectors, as
/// `wide::u16x8::transpose` does for one lane. `wide` has no interleaves
/// within 128-bit lanes, and its shuffles with constant indices don't fold
/// into them.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
fn transpose_lanes(rows: [std::arch::x86_64::__m256i; 8]) -> [std::arch::x86_64::__m256i; 8] {
    use std::arch::x86_64::{
        _mm256_unpackhi_epi16, _mm256_unpackhi_epi32, _mm256_unpackhi_epi64, _mm256_unpacklo_epi16,
        _mm256_unpacklo_epi32, _mm256_unpacklo_epi64,
    };
    // SAFETY: only compiled where the target enables AVX2.
    unsafe {
        let pairs: [_; 8] = std::array::from_fn(|i| {
            let (x, y) = (rows[i & !1], rows[i | 1]);
            if i % 2 == 0 {
                _mm256_unpacklo_epi16(x, y)
            } else {
                _mm256_unpackhi_epi16(x, y)
            }
        });
        let quads: [_; 8] = std::array::from_fn(|i| {
            let first = i / 4 * 4 + i % 4 / 2;
            let (x, y) = (pairs[first], pairs[first + 2]);
            if i % 2 == 0 {
                _mm256_unpacklo_epi32(x, y)
            } else {
                _mm256_unpackhi_epi32(x, y)
            }
        });
        std::array::from_fn(|i| {
            let (x, y) = (quads[i / 2], quads[i / 2 + 4]);
            if i % 2 == 0 {
                _mm256_unpacklo_epi64(x, y)
            } else {
                _mm256_unpackhi_epi64(x, y)
            }
        })
    }
}

/// `OrdinalType::transpose_rows` for blocks of `STEPS` steps, which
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
    // Every step's rows fit, so none needs checking.
    assert!(first_row + TRANSPOSE_BLOCK <= stride);
    // Every row cut to `steps`, so its blocks provably number `blocks`.
    let blocks = steps / STEPS;
    let rows: [&[[S; STEPS]]; TRANSPOSE_BLOCK] =
        std::array::from_fn(|row| rows[row][..steps].as_chunks().0);
    // Checked, so that each block provably splits into `STEPS` steps.
    let block_len = STEPS.checked_mul(stride).expect("a block fits in memory");
    for (block, dst) in zip(0..blocks, dst.chunks_exact_mut(block_len)) {
        let pixels = transpose(std::array::from_fn(|row| &rows[row][block]));
        for (pixels, dst) in zip(pixels, dst.chunks_exact_mut(stride)) {
            dst[first_row..][..TRANSPOSE_BLOCK].copy_from_slice(&pixels);
        }
    }
    blocks * STEPS
}
