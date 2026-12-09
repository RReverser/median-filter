use std::any::type_name;
use std::fmt::Debug;
use std::iter::zip;
use std::ops::{Add, Sub};

use bytemuck::Zeroable;
use itertools::izip;
use wide::{i8x32, i16x32, u16x32};

use crate::arch::{Arch, Native};
use crate::bits::count_ones;
use crate::filter::MedianFilter;
use crate::geometry::{CircularRegion, PixelOffset, TileCoord};
use crate::kernel::{CircularKernel, KernelSpan};
use crate::omnigram::{BlockAxis, CoordBlock, Omnigram};
use crate::ordinal::Ordinal;
use crate::tile::MAX_WIDE_TILE_SIDE;
use crate::view::View;

/// Tracks an ordinal threshold and the number of window values below it.
#[derive(Default, Debug, Clone, Copy)]
pub struct Pivot<O: Ordinal> {
    /// Ordinal threshold that approximates the window's ranked value.
    pub value: O,
    /// Number of window values strictly below `value`.
    pub count: u16,
}

/// The solution for one output pixel, with the pivot it leaves its column.
pub struct SolvedColumn<O: Ordinal> {
    /// Exact ordinal of the window's ranked value.
    pub ordinal: u32,
    /// Block-aligned pivot state for solving the pixel below.
    pub pivot: Pivot<O>,
}

/// The solution for one output pixel.
pub struct SolvedPixel<'a, K: BlockAxis> {
    /// The pixel's window.
    pub region: CircularRegion<'a, K>,
    /// Exact ordinal of the window's ranked value.
    pub ordinal: u32,
}

/// One column's pivot, borrowed from wherever its fields are stored.
pub struct PivotMut<'a, O> {
    value: &'a mut O,
    count: &'a mut u16,
}

/// Buffers for `OrdinalFilter::apply`.
//
// Laid out in order, starting at the alignment of the count updates'
// vectors, so that each vector they load or store from the pivots is
// aligned too: both arrays' lengths are whole numbers of vectors.
#[derive(Zeroable)]
#[zeroable(bound = "")]
#[repr(C)]
pub struct FilterScratch<O: Ordinal> {
    _vector_alignment: [u16x32; 0],
    /// Pivot value of each output column, and of the columns that pad them
    /// (see `Pivots::new`).
    pub pivot_values: [O; MAX_PADDED_COLS],
    /// Pivot count of each output column, and of the padding.
    pub pivot_counts: [u16; MAX_PADDED_COLS],
    /// Source pixel of each column's solution for the row a tile forwards
    /// to the next one, which starts its first row from them.
    pub forwarded: [PixelOffset; MedianFilter::MAX_OUTPUT_TILE_COLS],
    /// Buffers for solving a first row from scratch.
    pub first_row: FirstRowScratch<O>,
}

/// Buffers for `OrdinalFilter::solve_first_row`.
// Laid out in order from the alignment of the widest vectors, so that the
// transposes' blocks are aligned too.
#[derive(Zeroable)]
#[zeroable(bound = "")]
#[repr(C)]
pub struct FirstRowScratch<O: Ordinal> {
    _vector_alignment: [u16x32; 0],
    /// For each step right along the first output row, the pixels that
    /// leave the window on its left edge, one kernel row after another, as
    /// the ordinal image holds them.
    pub leaving: [O::Stored; MAX_TRANSPOSED_PIXELS],
    /// The pixels that enter the window on its right edge, laid out alike.
    pub entering: [O::Stored; MAX_TRANSPOSED_PIXELS],
    /// Pixels of the first window, for selecting its ranked value.
    pub first_window: [O; CircularKernel::MAXIMUM_SUPPORT],
}

/// Rows of transposed pixels are padded to this many pixels.
pub const TRANSPOSED_ROW_ALIGNMENT: usize = 16;

/// Kernel rows in each block of the first rows' transpose, which tiles the
/// transposed rows. Each block takes as many steps as fill a 16-byte vector
/// per row, and then holds 16 bytes' worth of rows per step.
pub const TRANSPOSE_BLOCK: usize = 16;
const _: () = assert!(TRANSPOSED_ROW_ALIGNMENT.is_multiple_of(TRANSPOSE_BLOCK));

/// Most pixels `OrdinalFilter::transpose_first_rows` can move to one side.
//
// Each output column takes a padded row of at most `diameter + 16` pixels,
// and there are at most `MAX_WIDE_TILE_SIDE - diameter` output columns; the
// product peaks where the two are equal.
pub const MAX_TRANSPOSED_PIXELS: usize = (MAX_WIDE_TILE_SIDE + TRANSPOSED_ROW_ALIGNMENT).pow(2) / 4;

/// Most columns that pad a tile's output columns for count updates.
pub const MAX_COLUMN_PADDING: usize = 64;

/// Most output columns with their padding.
const MAX_PADDED_COLS: usize =
    MedianFilter::MAX_OUTPUT_TILE_COLS.next_multiple_of(MAX_COLUMN_PADDING);

/// Pivots of a tile's output columns, with values and counts kept apart.
// Kept apart so that updating the counts vectorises.
pub struct Pivots<'a, O> {
    /// Values of the output columns and the padding after them.
    values: &'a mut [O],
    /// Counts of the output columns and the padding after them.
    counts: &'a mut [u16],
    /// Output columns, before the padding.
    columns: usize,
}

impl<'a, O: Ordinal> Pivots<'a, O> {
    /// Pivots of `columns` output columns, padded to whole vectors of count
    /// updates (see `count_columns`), in the scratch buffers.
    //
    // Count updates then read whole vectors of every span, past the end of
    // its row into the next row or, after the last row, into the ordinal
    // image's spare ordinals; and they leave nonsense in the padding's
    // counts, which nothing reads. So neither needs clearing.
    pub fn new(
        values: &'a mut [O; MAX_PADDED_COLS],
        counts: &'a mut [u16; MAX_PADDED_COLS],
        columns: usize,
    ) -> Self {
        let padded = columns.next_multiple_of(count_columns::<O>());
        Self {
            values: &mut values[..padded],
            counts: &mut counts[..padded],
            columns,
        }
    }
}

/// Columns that count updates take at once for ordinals `O`, and so pad
/// the output columns to a multiple of: 64 for byte ordinals where the
/// target compares them so (see `Arch::MASKED_COUNTS`), and 32 for all
/// others.
const fn count_columns<O: Ordinal>() -> usize {
    if size_of::<O::Stored>() == 1 && Native::MASKED_COUNTS {
        64
    } else {
        COUNT_LANES
    }
}

impl<O: Ordinal> Pivots<'_, O> {
    /// The output columns' values and counts, without the padding.
    #[inline]
    fn columns(&mut self) -> (&mut [O], &mut [u16]) {
        debug_assert!(self.columns <= self.values.len() && self.columns <= self.counts.len());
        // SAFETY: `new` pads both past `columns`. Unchecked, as the checks
        // otherwise stay in the loops over first rows' columns.
        unsafe {
            (
                self.values.get_unchecked_mut(..self.columns),
                self.counts.get_unchecked_mut(..self.columns),
            )
        }
    }

    /// Sets every column's pivot.
    pub fn store(&mut self, pivots: impl Iterator<Item = Pivot<O>>) {
        let (values, counts) = self.columns();
        let columns = values.len();
        let stored = izip!(values, counts, pivots)
            .map(|(value, count, pivot)| (*value, *count) = (pivot.value, pivot.count))
            .count();
        debug_assert_eq!(stored, columns);
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = PivotMut<'_, O>> {
        let (values, counts) = self.columns();
        zip(values, counts).map(|(value, count)| PivotMut { value, count })
    }

    /// Updates below-pivot counts while circular windows advance one row.
    ///
    /// Adds entering pixels and removes leaving pixels for each output column.
    ///
    /// `ordinal_input` starts at the top row of the windows being left.
    #[tracing::instrument(level = "debug", skip_all, fields(O = type_name::<O>()))]
    pub fn update_counts(&mut self, ordinal_input: View<O::Stored>, kernel: &CircularKernel) {
        if size_of::<O::Stored>() == 1 && Native::MASKED_COUNTS {
            self.update_counts_by::<ByteLanes, 64>(ordinal_input, kernel);
        } else if Native::MASKED_COUNTS {
            self.update_counts_by::<WordLanes, COUNT_LANES>(ordinal_input, kernel);
        } else {
            self.update_counts_by::<u16x32, COUNT_LANES>(ordinal_input, kernel);
        }
    }

    /// `update_counts` with whole vectors of `N` columns updated by `V`, `N`
    /// being `count_columns`.
    #[expect(clippy::inline_always, reason = "only ever called once")]
    #[inline(always)]
    fn update_counts_by<V: VectorUpdate<N>, const N: usize>(
        &mut self,
        ordinal_input: View<O::Stored>,
        kernel: &CircularKernel,
    ) {
        debug_assert_eq!(N, count_columns::<O>());
        let pivot_len = self.values.len();

        // The circle is symmetric, so its row spans double as column spans.
        // Sliced to the padded pivots' exact length, past the rows' ends
        // (see `Pivots::new`), so that the loops over them need no checks.
        let mut spans = kernel.row_spans().map(|KernelSpan { offset, extent }| {
            let leaving = ordinal_input.row_run(*extent.start(), offset, pivot_len);
            let entering = ordinal_input.row_run(*extent.end() + 1, offset, pivot_len);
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
                    self.add_spans::<V, N, 1>([span]);
                }
                break;
            }
            self.add_spans::<V, N, SPANS_PER_PASS>(group);
        }
    }

    /// Adds to each column's count the change from `K` spans' leaving and
    /// entering pixels.
    ///
    /// Whole vectors of `N` columns are updated by `V`, which covers them
    /// all, as they are padded to a multiple of `N` (see `Pivots::new`).
    //
    // Inlined into `update_counts_by`, as LLVM did before wide tiles gave
    // it a second caller of the same code: out of line, each call pays
    // again for checking and slicing the spans, which for tiles a few
    // vectors wide is a large share of the updates' own work.
    #[expect(clippy::inline_always, reason = "measured: see above")]
    #[inline(always)]
    fn add_spans<V: VectorUpdate<N>, const N: usize, const K: usize>(
        &mut self,
        spans: [Span<'_, O::Stored>; K],
    ) {
        let len = self.counts.len();
        assert!(
            spans
                .iter()
                .all(|(leaving, entering)| leaving.len() == len && entering.len() == len)
        );

        let (counts, _) = self.counts.as_chunks_mut::<N>();
        let (values, _) = self.values.as_chunks::<N>();
        let vectors = counts.len();
        // The span arrays are filled by loops rather than `array::map`, which
        // LLVM can leave out of line, and sliced to exactly `vectors` up
        // front, so that indexing them by vector needs no bounds checks.
        let mut vector_spans = [(&[][..], &[][..]); K];
        for (slot, (leaving, entering)) in zip(&mut vector_spans, spans) {
            *slot = (
                &leaving.as_chunks().0[..vectors],
                &entering.as_chunks().0[..vectors],
            );
        }
        // Fills the span arrays until they are overwritten.
        let placeholder = [O::Stored::default(); N];
        for (vector, (count, value)) in zip(counts, values).enumerate() {
            let mut spans = [(&placeholder, &placeholder); K];
            for (slot, (leaving, entering)) in zip(&mut spans, vector_spans) {
                debug_assert!(vector < leaving.len() && vector < entering.len());
                // SAFETY: both were sliced to `vectors` above. Indexed
                // unchecked because LLVM keeps the slices on the stack for
                // want of registers, and so forgets their lengths.
                *slot = unsafe {
                    (
                        leaving.get_unchecked(vector),
                        entering.get_unchecked(vector),
                    )
                };
            }
            V::update::<O, K>(count, value, spans);
        }

        debug_assert_eq!(vectors * N, len, "columns are padded to whole vectors");
    }
}

/// A kernel span's leaving and entering pixels across a row of columns.
type Span<'a, S> = (&'a [S], &'a [S]);

/// A kernel span's leaving and entering pixels across a vector of columns.
type SpanLanes<'a, S, const N: usize> = (&'a [S; N], &'a [S; N]);

/// Columns updated together by `add_span_lanes`.
pub const COUNT_LANES: usize = size_of::<u16x32>() / size_of::<u16>();

/// Vectors of `N` counts, for `add_span_lanes`.
trait CountVector<const N: usize>: Copy + Add<Output = Self> + Sub<Output = Self> {
    fn new(lanes: [u16; N]) -> Self;
    fn to_array(self) -> [u16; N];
    /// All ones in each lane where `lanes` is less than `value`, zero
    /// elsewhere, compared signed.
    fn below(lanes: [i16; N], value: [i16; N]) -> Self;

    /// Like `add_span_lanes` for byte ordinals. Compared in 16-bit lanes
    /// unless the vector has a byte form.
    #[expect(clippy::inline_always, reason = "as `add_span_lanes`")]
    #[inline(always)]
    fn add_byte_spans<const K: usize>(
        count: &mut [u16; N],
        value: &[i8; N],
        spans: [SpanLanes<'_, i8, N>; K],
    ) {
        add_wide_lanes::<Self, i8, N, K>(count, value, spans);
    }
}

macro_rules! count_vector {
    ($($vector:ident, $signed:ident: $lanes:literal $(, bytes $bytes:ident)?;)*) => {$(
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
            fn below(lanes: [i16; $lanes], value: [i16; $lanes]) -> Self {
                bytemuck::must_cast(wide::$signed::new(lanes).simd_lt(wide::$signed::new(value)))
            }
            $(
                /// Compares bytes, a whole vector's columns in half the
                /// width, and sums each column's changes in a byte, as at
                /// most `SPANS_PER_PASS` of them fit, before widening the
                /// sum once to add it to the count.
                #[inline(always)]
                fn add_byte_spans<const K: usize>(
                    count: &mut [u16; $lanes],
                    value: &[i8; $lanes],
                    spans: [SpanLanes<'_, i8, $lanes>; K],
                ) {
                    const { assert!(K <= i8::MAX as usize) };
                    let value = wide::$bytes::new(*value);
                    let lower = |pixels: &[i8; $lanes]| wide::$bytes::new(*pixels).simd_lt(value);
                    // A true comparison is all ones, or -1, as for 16-bit
                    // lanes, so the count goes down by the entering pixels'
                    // comparisons and up by the leaving ones'.
                    let change = spans
                        .iter()
                        .fold(wide::$bytes::ZERO, |change, (leaving, entering)| {
                            change + lower(entering) - lower(leaving)
                        });
                    let change: [u16; $lanes] = bytemuck::must_cast(wide::$signed::from(change));
                    *count = (Self::new(*count) - Self::new(change)).to_array();
                }
            )?
        }
    )*};
}

count_vector! {
    u16x32, i16x32: 32, bytes i8x32;
}

/// How `add_spans` updates each whole vector of `N` columns.
//
// A trait rather than a closure or function passed in: LLVM inlines those
// calls later, which changed the loops' code on other targets, such as
// AVX2's single-span loop, where the counts' loads no longer folded into
// the additions.
trait VectorUpdate<const N: usize> {
    fn update<O: Ordinal, const K: usize>(
        count: &mut [u16; N],
        value: &[O; N],
        spans: [SpanLanes<'_, O::Stored, N>; K],
    );
}

impl<V: CountVector<N>, const N: usize> VectorUpdate<N> for V {
    #[expect(clippy::inline_always, reason = "as `add_span_lanes`")]
    #[inline(always)]
    fn update<O: Ordinal, const K: usize>(
        count: &mut [u16; N],
        value: &[O; N],
        spans: [SpanLanes<'_, O::Stored, N>; K],
    ) {
        add_span_lanes::<V, O, N, K>(count, value, spans);
    }
}

/// 32 columns of 16-bit ordinals, by `Arch::word_count_changes`.
struct WordLanes;

impl VectorUpdate<COUNT_LANES> for WordLanes {
    #[expect(clippy::inline_always, reason = "as `add_span_lanes`")]
    #[inline(always)]
    fn update<O: Ordinal, const K: usize>(
        count: &mut [u16; COUNT_LANES],
        value: &[O; COUNT_LANES],
        spans: [SpanLanes<'_, O::Stored, COUNT_LANES>; K],
    ) {
        // Indexed rather than `map`, as in `add_wide_lanes`.
        let lanes =
            |stored: &[O::Stored; COUNT_LANES]| std::array::from_fn(|lane| stored[lane].into());
        let value = std::array::from_fn(|lane| value[lane].store().into());
        // A loop rather than `array::map`, as in `add_spans`.
        let mut words = [([0; COUNT_LANES], [0; COUNT_LANES]); K];
        for (slot, (leaving, entering)) in zip(&mut words, spans) {
            *slot = (lanes(leaving), lanes(entering));
        }
        let change: u16x32 =
            bytemuck::must_cast(Native::default().word_count_changes(value, words));
        *count = (u16x32::new(*count) + change).to_array();
    }
}

/// 64 columns of byte ordinals, by `Arch::byte_count_changes`.
struct ByteLanes;

impl VectorUpdate<64> for ByteLanes {
    #[expect(clippy::inline_always, reason = "as `add_span_lanes`")]
    #[inline(always)]
    fn update<O: Ordinal, const K: usize>(
        count: &mut [u16; 64],
        value: &[O; 64],
        spans: [SpanLanes<'_, O::Stored, 64>; K],
    ) {
        let value = O::store_bytes(value);
        let change = Native::default().byte_count_changes(&value, span_bytes::<O, 64, K>(spans));
        // Widened by halves: `wide` has no wider vectors to widen into.
        let [low, high]: [i8x32; 2] = bytemuck::must_cast(change);
        let [low_change, high_change]: [u16x32; 2] =
            bytemuck::must_cast([i16x32::from(low), i16x32::from(high)]);
        let [low_count, high_count]: [u16x32; 2] = bytemuck::must_cast(*count);
        *count = bytemuck::must_cast([low_count + low_change, high_count + high_change]);
    }
}

/// Adds to a vector of columns' counts the change from `K` spans' leaving and
/// entering pixels, as the ordinal image holds them.
//
// Written with explicit vectors: LLVM's default tuning for Intel AVX-512
// CPUs keeps autovectorised loops at 256 bits, which halves the columns each
// comparison covers, and it fully unrolls shorter fixed-size loops into
// scalar code instead of vectorising them. LLVM also turns an AVX-512 masked
// add written with intrinsics back into this form.
//
// Always inlined: for byte ordinals LLVM otherwise calls it out of line for
// every vector, passing the spans' pixels through memory.
#[expect(clippy::inline_always, reason = "measured: see above")]
#[inline(always)]
fn add_span_lanes<V: CountVector<N>, O: Ordinal, const N: usize, const K: usize>(
    count: &mut [u16; N],
    value: &[O; N],
    spans: [SpanLanes<'_, O::Stored, N>; K],
) {
    // Indexed rather than `value.map(...)`, as in `add_wide_lanes`.
    let value: [O::Stored; N] = std::array::from_fn(|lane| value[lane].store());
    if size_of::<O::Stored>() == 1 {
        V::add_byte_spans(count, O::stored_bytes(&value), span_bytes::<O, N, K>(spans));
    } else {
        add_wide_lanes::<V, O::Stored, N, K>(count, &value, spans);
    }
}

/// Byte ordinals' spans as bytes.
#[expect(clippy::inline_always, reason = "as `add_span_lanes`")]
#[inline(always)]
fn span_bytes<O: Ordinal, const N: usize, const K: usize>(
    spans: [SpanLanes<'_, O::Stored, N>; K],
) -> [SpanLanes<'_, i8, N>; K] {
    // A loop rather than `array::map`, as in `add_spans`.
    let placeholder = &[0; N];
    let mut bytes = [(placeholder, placeholder); K];
    for (slot, (leaving, entering)) in zip(&mut bytes, spans) {
        *slot = (O::stored_bytes(leaving), O::stored_bytes(entering));
    }
    bytes
}

/// `add_span_lanes` with the stored ordinals widened to the counts' 16-bit
/// lanes.
#[expect(clippy::inline_always, reason = "as `add_span_lanes`")]
#[inline(always)]
fn add_wide_lanes<V: CountVector<N>, S: Copy + Into<i16>, const N: usize, const K: usize>(
    count: &mut [u16; N],
    value: &[S; N],
    spans: [SpanLanes<'_, S, N>; K],
) {
    // Indexed rather than `pixels.map(...)`: LLVM moves a short array by
    // value through a general register and widens it a lane at a time,
    // where indexing gives one widening load.
    let lanes = |pixels: &[S; N]| std::array::from_fn(|lane| pixels[lane].into());
    let value = lanes(value);

    // A true comparison is all ones, or -1, so subtracting an entering pixel's
    // comparison adds it to the count and adding a leaving one removes it.
    let updated = spans
        .iter()
        .fold(V::new(*count), |count, (leaving, entering)| {
            count - V::below(lanes(entering), value) + V::below(lanes(leaving), value)
        });
    *count = updated.to_array();
}

/// Spans of the kernel folded into each pass over a row of counts.
const SPANS_PER_PASS: usize = 4;

impl<O: Ordinal> PivotMut<'_, O> {
    /// Moves the pivot toward `rank` and returns the matching ordinal value.
    ///
    /// Searches whole blocks in the required direction, updating the cached
    /// aligned pivot and count when it finds the block containing the result.
    //
    // Takes the region's kernel and center apart rather than the region:
    // the region, a reference and a two-byte array, is passed through
    // memory, where each of these goes in a register.
    #[tracing::instrument(level = "debug", skip_all, fields(O = type_name::<O>()))]
    pub fn search_up_down(
        self,
        kernel: &CircularKernel,
        center: TileCoord<O::Axis>,
        rank: u16,
        omnigram: &Omnigram<'_, O::Axis>,
        arch: impl Arch,
    ) -> u32 {
        let region = CircularRegion { kernel, center };
        let mut count_val = *self.count;
        let mut pivot_val = self.value.to_exact();

        debug_assert!(pivot_val.is_multiple_of(CoordBlock::LEN_U32));

        let (lo, hi) = omnigram.search_blocks(pivot_val);

        if count_val >= rank {
            for chunk in lo.iter().rev() {
                let cmp = O::Axis::inside(chunk, region, arch);

                let cmp_count = count_ones(cmp);

                if cmp_count > count_val - rank {
                    // The solution is in this chunk: keep the chunk's start
                    // and the count below it, as the upward search does.
                    // From there the next search takes the chunk itself
                    // first if it goes up, and the one below if it goes
                    // down, rather than this chunk again.
                    *self.value = O::from_exact(pivot_val - CoordBlock::LEN_U32);
                    *self.count = count_val - cmp_count;

                    // The `count_val - rank + 1`th item from the block's top,
                    // counted from its bottom instead: no bits to reverse.
                    return pivot_val - CoordBlock::LEN_U32
                        + u32::from(arch.nth_set_bit(cmp, cmp_count - (count_val - rank)));
                }

                pivot_val -= CoordBlock::LEN_U32;
                count_val -= cmp_count;
            }
        } else {
            for chunk in hi {
                let cmp = O::Axis::inside(chunk, region, arch);

                let cmp_count = count_ones(cmp);

                if cmp_count >= rank - count_val {
                    // The solution is in this chunk, store the aligned pivot and iterate through elements.

                    *self.value = O::from_exact(pivot_val);
                    *self.count = count_val;

                    return pivot_val + u32::from(arch.nth_set_bit(cmp, rank - count_val));
                }

                pivot_val += CoordBlock::LEN_U32;
                count_val += cmp_count;
            }
        }

        pivot_val
    }
}

impl<O: Ordinal> Pivot<O> {
    /// Borrows the fields the same way a column of `Pivots` does.
    pub const fn as_mut(&mut self) -> PivotMut<'_, O> {
        PivotMut {
            value: &mut self.value,
            count: &mut self.count,
        }
    }
}
