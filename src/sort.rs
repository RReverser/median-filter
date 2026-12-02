use std::cmp::{max, min};
use std::iter::zip;
use std::ops::{RangeFull, RangeInclusive};

use crate::geometry::{TileCoord, Vec2};
use crate::omnigram::OmnigramItem;
use crate::ordinal::OrdinalType;
use crate::tile::{SortPosition, sort_position_u16};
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
    use std::arch::x86_64::{
        __m512i, _mm512_conflict_epi32, _mm512_i32gather_epi32, _mm512_i32scatter_epi32,
        _mm512_popcnt_epi32,
    };

    use wide::u32x16;

    use super::{OmnigramItem, OrdinalType};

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
pub fn sort_in_one<C: OrdinalType, O: OrdinalType>(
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
pub fn sort_in_bands<C: OrdinalType, O: OrdinalType, const K: usize>(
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
