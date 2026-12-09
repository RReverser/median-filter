use std::cmp::{max, min};
use std::iter::zip;
use std::ops::{Add, AddAssign, RangeFull, RangeInclusive, Sub};

use crate::arch::{Arch, Native};
use crate::geometry::{TileCoord, Vec2};
use crate::omnigram::OmnigramItem;
use crate::ordinal::OrdinalType;
use crate::tile::SortPosition;
use crate::view::{PaddedRow, PaddedView};

/// A range of a per-value table that covers the pixel values seen so far.
pub trait SeenValues: Clone {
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
    /// No rows, or only empty ones, give an empty range.
    //
    // Takes a pass of its own: a smallest and largest value over a row
    // vectorise, while tracking them per pixel in the counting loop, which
    // can't vectorise, costs a compare and select each.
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

/// Places a run of zeros of the tile's border, from column `x` of row `y`,
/// taking the next positions from `next`.
//
// Their positions and coordinates are consecutive, so this is a plain fill
// that vectorises.
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "positions and coordinates fit their types"
)]
fn place_zeros<O: OrdinalType>(
    ordinals: &mut [O::Stored],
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
        *ordinal = O::cast_from_u16((start + offset) as u16).store();
    }
}

/// Sorts a tile by counting, with one table.
///
/// Tallies every pixel value, turns the tallies into the position of the
/// first item with each value, then places the items in raster order, so
/// equal pixels stay in raster order. Uses the table's entries within
/// `seen`, and leaves them zero for the next tile.
pub fn sort_in_one<C: OrdinalType, O: OrdinalType>(
    padded_input: PaddedView<C>,
    seen: &C::SeenValues,
    table: &mut C::PerValue<SortPosition>,
    ordinal_image: &mut [O::Stored],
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
    // first item.
    // By the target's own features: the sort has no use for those found at
    // run time, and taking the filter's choice would build it once for each.
    Native::default().counts_to_positions(&mut table[seen.clone()]);

    // Places the items, writing the ordinal image along the way.
    for (y, (row, ordinals)) in
        zip(padded_input.rows(), ordinal_image.chunks_exact_mut(cols)).enumerate()
    {
        place_row::<C, O>(row, ordinals, y, table, tuples);
    }

    // Leaves the table zeroed for the next tile.
    bytemuck::fill_zeroes(&mut table[seen.clone()]);
}

/// Replaces each count in `entries` with the sum of those before it.
///
/// Sums modulo the entry's range: every position they give is below 2^16
/// and so exact, even after a count that wrapped to zero.
//
// `N` entries at a time in a vector, in groups of eight: adding each group
// shifted up by one, two and four lanes gives each entry the sum of itself
// and those before it in its group, and adding each pair of groups' first
// last sum to its second, then each pair of pairs', extends that to the
// whole vector. Shifts that stay within groups of eight are single
// instructions for 128-bit vectors and for each 128-bit lane of wider ones;
// the steps across groups take a two-source permute, which AVX-512 has for
// 16-bit lanes, and which AVX2 has only for 32-bit ones, so it takes 16
// lanes there (see `Arch::counts_to_positions`). In explicit vectors with
// constant shuffles: LLVM turns the same shifts written over arrays into
// scalar loads and inserts, or, for sums done in 64-bit words, into scalar
// multiplies.
#[inline]
pub fn counts_to_positions<V: PrefixLanes<N>, const N: usize>(entries: &mut [SortPosition]) {
    /// Lanes of each group.
    const GROUP: usize = 8;

    /// Shuffles each lane from `lane(index)`, or zeros it where that is
    /// `None`.
    #[inline]
    #[expect(clippy::cast_possible_truncation, reason = "lane indices")]
    fn shuffle<V: PrefixLanes<N>, const N: usize>(
        sums: V,
        lane: impl Fn(usize) -> Option<usize>,
    ) -> V {
        let lanes = std::array::from_fn(|index| lane(index).map_or(u16::MAX, |lane| lane as u16));
        sums.shuffle_zeroing(V::new(lanes))
    }

    /// Each group shifted up by `by` lanes, zeros shifted in.
    #[inline]
    fn shifted_up<V: PrefixLanes<N>, const N: usize>(sums: V, by: usize) -> V {
        shuffle(sums, |lane| (lane % GROUP >= by).then(|| lane - by))
    }

    let (rows, rest) = entries.as_chunks_mut::<N>();
    // The position of the row's first entry, in every lane.
    let mut position = V::ZERO;
    for row in rows {
        let counts = V::new(*row);
        let mut sums = counts + shifted_up(counts, 1);
        sums += shifted_up(sums, 2);
        sums += shifted_up(sums, 4);
        // Each span of `2 * done` lanes adds its first half's last sum to
        // its second half.
        let mut done = GROUP;
        while done < N {
            let span = 2 * done;
            sums += shuffle(sums, |lane| {
                (lane % span >= done).then(|| lane / span * span + done - 1)
            });
            done = span;
        }
        *row = (position + sums - counts).to_array();
        position += shuffle(sums, |_| Some(N - 1));
    }
    let mut position = position.to_array()[0];
    for entry in rest {
        position = position.wrapping_add(std::mem::replace(entry, position));
    }
}

/// Vectors of `N` sort positions, for `counts_to_positions`.
pub trait PrefixLanes<const N: usize>:
    Copy + Add<Output = Self> + Sub<Output = Self> + AddAssign
{
    const ZERO: Self;
    fn new(lanes: [SortPosition; N]) -> Self;
    fn to_array(self) -> [SortPosition; N];
    /// Each lane from the lane `indices` names, or zero where that is out
    /// of range.
    fn shuffle_zeroing(self, indices: Self) -> Self;
}

macro_rules! prefix_lanes {
    ($($vector:ident: $lanes:literal;)*) => {$(
        impl PrefixLanes<$lanes> for wide::$vector {
            const ZERO: Self = Self::ZERO;
            #[inline]
            fn new(lanes: [SortPosition; $lanes]) -> Self {
                Self::new(lanes)
            }
            #[inline]
            fn to_array(self) -> [SortPosition; $lanes] {
                self.to_array()
            }
            #[inline]
            fn shuffle_zeroing(self, indices: Self) -> Self {
                self.shuffle_zeroing(indices)
            }
        }
    )*};
}

prefix_lanes! {
    u16x16: 16;
    u16x32: 32;
}

/// Sorts a tile as `sort_in_one` does, its rows split into `K` bands with a
/// table each, which it counts and places side by side.
///
/// Each band's items with a value follow those of the bands above, so equal
/// pixels still end up in raster order. See `U8_SORT_BANDS` for when this
/// pays.
pub fn sort_in_bands<C: OrdinalType, O: OrdinalType, const K: usize>(
    padded_input: PaddedView<C>,
    seen: &C::SeenValues,
    tables: &mut [C::PerValue<SortPosition>; K],
    ordinal_image: &mut [O::Stored],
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
    let (first, rest) = entries.split_first_mut().expect("a band");
    for entry in first {
        position = position.wrapping_add(std::mem::replace(entry, position));
        for entries in &mut *rest {
            let entry = entries.next().expect("tables of the same length");
            position = position.wrapping_add(std::mem::replace(entry, position));
        }
    }

    // Places the items, writing the ordinal image along the way. Each
    // row's zeros before and after the image are placed around its
    // pixels, keeping equal pixels in raster order.
    let mut band_iters = bands.map(PaddedView::rows);
    let mut ordinal_rows = {
        let mut rest = &mut *ordinal_image;
        bands.each_ref().map(|band| {
            rest.split_off_mut(..band.rows * cols)
                .expect("ordinals for every row")
                .chunks_exact_mut(cols)
        })
    };
    for step in 0..band_rows {
        let rows = band_iters.each_mut().map(Iterator::next);
        let ordinals = ordinal_rows.each_mut().map(Iterator::next);
        let ys: [usize; K] = std::array::from_fn(|band| band * band_rows + step);
        if let Some(rows) = same_shape(&rows) {
            let ordinals = ordinals.map(|ordinals| ordinals.expect("ordinals for every row"));
            place_side_by_side::<C, O, K>(rows, ordinals, ys, tables, tuples);
        } else {
            for (((table, row), ordinals), &y) in zip(zip(zip(&mut *tables, rows), ordinals), &ys) {
                if let (Some(row), Some(ordinals)) = (row, ordinals) {
                    place_row::<C, O>(row, ordinals, y, table, tuples);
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
        if let Some(rows) = same_shape(&rows) {
            let len = rows[0].pixels.len();
            let pixels = rows.map(|row| &row.pixels[..len]);
            for x in 0..len {
                for (table, pixels) in zip(&mut *tables, &pixels) {
                    let count = &mut table[pixels[x].pixel_value()];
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

/// `rows`, if every band has a row and the rows share their layout, so
/// they can be sorted side by side.
fn same_shape<'a, C: Copy, const K: usize>(
    rows: &[Option<PaddedRow<'a, C>>; K],
) -> Option<[PaddedRow<'a, C>; K]> {
    let first = rows.first()?.as_ref()?;
    let same =
        |row: &PaddedRow<C>| row.before == first.before && row.pixels.len() == first.pixels.len();
    rows.iter()
        .all(|row| row.as_ref().is_some_and(same))
        .then(|| rows.map(|row| row.expect("every band's row")))
}

/// Places row `ys[band]` of each band, `rows[band]` into
/// `ordinals[band]`, all of the same shape, side by side: each band's zeros
/// before the image, then the bands' pixels a column at a time, then each
/// band's zeros after.
fn place_side_by_side<C: OrdinalType, O: OrdinalType, const K: usize>(
    rows: [PaddedRow<C>; K],
    ordinals: [&mut [O::Stored]; K],
    ys: [usize; K],
    tables: &mut [C::PerValue<SortPosition>; K],
    items: &mut [OmnigramItem],
) {
    let (before, len) = (rows[0].before, rows[0].pixels.len());
    let after = before + len;
    let mut parts = ordinals.map(|ordinals| {
        let (zeros_before, rest) = ordinals.split_at_mut(before);
        let (ordinals, zeros_after) = rest.split_at_mut(len);
        (zeros_before, ordinals, zeros_after)
    });
    let pixels = rows.map(|row| &row.pixels[..len]);
    for ((table, (zeros, ..)), &y) in zip(zip(&mut *tables, &mut parts), &ys) {
        place_zeros::<O>(zeros, 0, y, &mut table[0], items);
    }
    for x in 0..len {
        for (((table, pixels), (_, ordinals, _)), &y) in
            zip(zip(zip(&mut *tables, &pixels), &mut parts), &ys)
        {
            let pixel = pixels[x];
            let next = &mut table[pixel.pixel_value()];
            place_pixel::<C, O>(pixel, &mut ordinals[x], before + x, y, next, items);
        }
    }
    for ((table, (.., zeros)), &y) in zip(zip(&mut *tables, &mut parts), &ys) {
        place_zeros::<O>(zeros, after, y, &mut table[0], items);
    }
}

/// Places one pixel at column `x` of row `y`, taking its position from `next`.
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "positions and coordinates fit their types"
)]
fn place_pixel<C: OrdinalType, O: OrdinalType>(
    pixel: C,
    ordinal: &mut O::Stored,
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
    *ordinal = O::cast_from_u16(position).store();
}

/// Places row `y` of the tile, zeros, pixels and zeros, against `table`.
#[inline]
fn place_row<C: OrdinalType, O: OrdinalType>(
    row: PaddedRow<C>,
    ordinals: &mut [O::Stored],
    y: usize,
    table: &mut C::PerValue<SortPosition>,
    items: &mut [OmnigramItem],
) {
    let (zeros_before, rest) = ordinals.split_at_mut(row.before);
    let (ordinals, zeros_after) = rest.split_at_mut(row.pixels.len());
    place_zeros::<O>(zeros_before, 0, y, &mut table[0], items);
    let after_pixels = row.before + row.pixels.len();

    for (x, (&pixel, ordinal)) in zip(row.before.., zip(row.pixels, ordinals)) {
        place_pixel::<C, O>(pixel, ordinal, x, y, &mut table[pixel.pixel_value()], items);
    }

    place_zeros::<O>(zeros_after, after_pixels, y, &mut table[0], items);
}
