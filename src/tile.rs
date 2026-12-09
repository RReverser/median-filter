use std::ops::{Deref, DerefMut};

use bytemuck::Zeroable;
use wide::u16x32;

use crate::omnigram::OmnigramItem;
use crate::ordinal::{Ordinal, OrdinalType};
use crate::pivot::{FilterScratch, MAX_COLUMN_PADDING};

/// Most rows or columns an input tile with byte coordinates can have.
pub const MAX_TILE_SIDE: usize = 1 << u8::BITS;

/// Most rows or columns any input tile can have: one with 16-bit
/// coordinates, which tiles at the largest radii take.
//
// Room for the output tile the cost model asks for at the largest radius,
// `8·r^(2/3)` (see `MedianFilter::TILE_SIDE_SCALE`), about 200 there, with
// the diameter's 249 more.
pub const MAX_WIDE_TILE_SIDE: usize = 512;

/// Length of a buffer with an entry per pixel of an input tile of up to
/// `side` pixels a side, and spare entries after them that count updates
/// read past its last row (see `Pivots::new`).
pub const fn tile_buffer_len(side: usize) -> usize {
    side.pow(2) + MAX_COLUMN_PADDING
}

/// Buffers a worker thread reuses from block to block.
//
// All of them are arrays, sized for the largest input tile of `O`, so their
// lengths are part of the type, and they are allocated together.
#[derive(Zeroable)]
#[zeroable(bound = "")]
pub struct BlockScratch<O: Ordinal, C: OrdinalType> {
    /// Buffers for turning a tile into its ordinal form.
    pub tile: TileScratch<O, C>,
    /// Buffers for solving the ordinal tile.
    pub filter: FilterScratch<O>,
}

/// Channels of an image of several that its tiles split into planes and
/// solve together: all those of `image`'s pixel types.
pub const CHANNEL_GROUP: usize = 4;

/// Buffers for a tile of an image of several channels: the planes of a
/// group of them, split out of the interleaved pixels, for input tiles of
/// `O`.
#[derive(Zeroable)]
#[zeroable(bound = "")]
pub struct ChannelScratch<O: Ordinal, C: OrdinalType> {
    pub input: [Aligned<O::TileBuffer<C>>; CHANNEL_GROUP],
}

/// Buffers for `Omnigram::transform`.
#[derive(Zeroable)]
#[zeroable(bound = "")]
pub struct TileScratch<O: Ordinal, C: OrdinalType> {
    /// The current tile's ordinal image, row by row, and spare ordinals
    /// after it that count updates read past its last row (see
    /// `Pivots::new`).
    pub ordinal_image: Aligned<O::TileBuffer<O::Stored>>,
    /// The current tile's pixels in ordinal order, each with its source
    /// coordinate.
    pub items: O::TileBuffer<OmnigramItem<O::Axis>>,
    /// The same coordinates on their own, in the blocks searches scan.
    pub coords: O::CoordBlocks,
    /// The tile sort's tables, kept zero between sorts.
    pub sort_tables: C::SortTables<O::Position>,
}

/// `A`, starting at the alignment of the widest vectors.
#[derive(Zeroable)]
#[repr(C)]
pub struct Aligned<A> {
    _vector_alignment: [u16x32; 0],
    data: A,
}

impl<A> Deref for Aligned<A> {
    type Target = A;

    #[inline]
    fn deref(&self) -> &A {
        &self.data
    }
}

impl<T, A: AsRef<[T]>> AsRef<[T]> for Aligned<A> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        self.data.as_ref()
    }
}

impl<T, A: AsMut<[T]>> AsMut<[T]> for Aligned<A> {
    #[inline]
    fn as_mut(&mut self) -> &mut [T] {
        self.data.as_mut()
    }
}

impl<A> DerefMut for Aligned<A> {
    #[inline]
    fn deref_mut(&mut self) -> &mut A {
        &mut self.data
    }
}

/// A position in the tile sort's tables: a count of pixels, then a
/// position. 16 bits for tiles of byte coordinates, and 32 for wider ones.
//
// A narrow tile has at most 2^16 pixels, so all its positions fit 16 bits.
// A count or a position just past the last can reach 2^16 and wrap to
// zero, but sums of counts are still exact positions modulo 2^16, and a
// position past a value's last pixel is never used. Half the size of `u32`,
// the table for 16-bit pixels takes 128 KiB rather than 256.
pub trait SortPosition: bytemuck::Pod + Send + Sync {
    /// `count` positions on.
    fn wrapping_add_count(self, count: usize) -> Self;

    /// `other` positions on.
    fn wrapping_add_position(self, other: Self) -> Self;

    /// The position as an index.
    fn index(self) -> usize;

    /// Replaces each count in `entries` with the sum of those before it.
    fn counts_to_positions(entries: &mut [Self]);
}

impl SortPosition for u16 {
    #[inline]
    #[expect(clippy::cast_possible_truncation, reason = "wraps, as described")]
    fn wrapping_add_count(self, count: usize) -> Self {
        self.wrapping_add(count as Self)
    }

    #[inline]
    fn wrapping_add_position(self, other: Self) -> Self {
        self.wrapping_add(other)
    }

    #[inline]
    fn index(self) -> usize {
        usize::from(self)
    }

    /// By the target's own features: the sort has no use for those found at
    /// run time, and taking the filter's choice would build it once for each.
    #[inline]
    fn counts_to_positions(entries: &mut [Self]) {
        use crate::arch::{Arch, Native};
        Native::default().counts_to_positions(entries);
    }
}

impl SortPosition for u32 {
    #[inline]
    #[expect(clippy::cast_possible_truncation, reason = "wraps, as described")]
    fn wrapping_add_count(self, count: usize) -> Self {
        self.wrapping_add(count as Self)
    }

    #[inline]
    fn wrapping_add_position(self, other: Self) -> Self {
        self.wrapping_add(other)
    }

    #[inline]
    fn index(self) -> usize {
        self as usize
    }

    #[inline]
    fn counts_to_positions(entries: &mut [Self]) {
        let mut position = 0_u32;
        for entry in entries {
            position = position.wrapping_add(std::mem::replace(entry, position));
        }
    }
}
