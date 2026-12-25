use std::marker::PhantomData;

use bytemuck::{Pod, Zeroable};

use crate::omnigram::{BlockAxis, CoordBlock, OmnigramItem};
use crate::ordinal::{Ordinal, OrdinalType};
use crate::pivot::{FilterScratch, FirstRowScratch, MAX_COLUMN_PADDING};

/// Most rows or columns any input tile can have: one with 16-bit
/// coordinates, which tiles at the largest radii take.
//
// Room for the output tile the cost model asks for at the largest radius,
// `8·r^(2/3)` (see `MedianFilter::TILE_SIDE_SCALE`), about 200 there, with
// the diameter's 253 more.
pub const MAX_WIDE_TILE_SIDE: usize = 512;

/// The unit that scratch is allocated in, which starts at the widest
/// alignment of any buffer, that of a block of coordinates.
#[derive(Clone, Copy, Zeroable, Pod)]
#[repr(C, align(128))]
struct Line([u8; 128]);

impl Line {
    /// How many hold `len` values of `T`.
    const fn count<T>(len: usize) -> usize {
        (len * size_of::<T>()).div_ceil(size_of::<Self>())
    }
}

/// Scratch to split into buffers, one after another.
struct Unsplit<'s>(&'s mut [Line]);

impl<'s> Unsplit<'s> {
    /// The next buffer, of `len` values of `T`.
    fn split<T: Pod>(&mut self, len: usize) -> &'s mut [T] {
        let buffer = self
            .0
            .split_off_mut(..Line::count::<T>(len))
            .expect("scratch holds every buffer");
        let bytes: &mut [u8] = bytemuck::cast_slice_mut(buffer);
        bytemuck::cast_slice_mut(&mut bytes[..len * size_of::<T>()])
    }
}

/// The most that a filter's tiles hold, which its scratch has room for.
#[derive(Clone, Copy)]
pub struct TileSize {
    /// Pixels of an input tile.
    pub pixels: usize,
    /// Pixels that leave the windows of a tile's first row, or that enter
    /// them, in padded rows; see `transposed_row_len`.
    pub transposed: usize,
    /// Pixels of a window.
    pub window: usize,
}

impl TileSize {
    /// The blocks of an input tile's ordinals, the last one filled up.
    const fn blocks(self) -> usize {
        self.pixels.div_ceil(CoordBlock::LEN)
    }

    /// The ordinals of an input tile, and spare ones after them that count
    /// updates read past its last row (see `Pivots::new`).
    const fn ordinals(self) -> usize {
        self.pixels + MAX_COLUMN_PADDING
    }

    /// The pixels of a window that `O::solve_first_pixel` gathers.
    const fn gathered<O: Ordinal>(self) -> usize {
        if O::GATHERS_WINDOW { self.window } else { 0 }
    }
}

/// Buffers a worker thread reuses from block to block.
//
// Sized for the filter's own tiles: the largest that `O` can number are many
// times larger at small radii, and an allocator may commit all of a buffer
// that tiles use a part of. Those whose size depends on the tile are one
// allocation.
pub struct BlockScratch<O: Ordinal, C: OrdinalType> {
    size: TileSize,
    /// The buffers that `split` hands out.
    lines: Vec<Line>,
    /// Buffers for solving the ordinal tile.
    pub filter: Box<FilterScratch<O>>,
    pixels: PhantomData<C>,
}

/// A worker's buffers, split up to solve a tile.
pub struct SplitScratch<'s, O: Ordinal, C: OrdinalType> {
    /// Buffers for turning the tile into its ordinal form.
    pub tile: TileScratch<'s, O, C>,
    /// Buffers for solving the first row from scratch.
    pub first_row: FirstRowScratch<'s, O>,
    /// Buffers for solving the ordinal tile.
    pub filter: &'s mut FilterScratch<O>,
}

impl<O: Ordinal, C: OrdinalType> BlockScratch<O, C> {
    /// Zeroed buffers for tiles of up to `size`.
    pub fn new(size: TileSize) -> Self {
        let lines = Line::count::<C::SortTables<O::Position>>(1)
            + Line::count::<<O::Axis as BlockAxis>::Block>(size.blocks())
            + Line::count::<O::Stored>(size.ordinals())
            + Line::count::<OmnigramItem<O::Axis>>(size.blocks() * CoordBlock::LEN)
            + 2 * Line::count::<O::Stored>(size.transposed)
            + Line::count::<O>(size.gathered::<O>());
        Self {
            size,
            lines: bytemuck::zeroed_vec(lines),
            filter: bytemuck::zeroed_box(),
            pixels: PhantomData,
        }
    }

    /// The buffers, each at the same place every time.
    pub fn split(&mut self) -> SplitScratch<'_, O, C> {
        let size = self.size;
        let mut unsplit = Unsplit(&mut self.lines);
        let [sort_tables] = unsplit.split(1) else {
            unreachable!("asked for one")
        };
        SplitScratch {
            tile: TileScratch {
                sort_tables,
                coords: unsplit.split(size.blocks()),
                ordinal_image: unsplit.split(size.ordinals()),
                items: unsplit.split(size.blocks() * CoordBlock::LEN),
            },
            first_row: FirstRowScratch {
                leaving: unsplit.split(size.transposed),
                entering: unsplit.split(size.transposed),
                first_window: unsplit.split(size.gathered::<O>()),
            },
            filter: &mut self.filter,
        }
    }
}

/// Channels of an image of several that its tiles split into planes and
/// solve together: all those of `image`'s pixel types.
pub const CHANNEL_GROUP: usize = 4;

/// Buffers for a tile of an image of several channels: the planes of a
/// group of them, split out of the interleaved pixels.
pub struct ChannelScratch<C: OrdinalType> {
    /// Pixels of a plane.
    pixels: usize,
    lines: Vec<Line>,
    channel: PhantomData<C>,
}

impl<C: OrdinalType> ChannelScratch<C> {
    /// Zeroed planes of `channels` channels, for tiles of up to `size`.
    pub fn new(size: TileSize, channels: usize) -> Self {
        Self {
            pixels: size.pixels,
            lines: bytemuck::zeroed_vec(channels * Line::count::<C>(size.pixels)),
            channel: PhantomData,
        }
    }

    /// The first `N` planes, each at the same place every time.
    pub fn planes<const N: usize>(&mut self) -> [&mut [C]; N] {
        let mut unsplit = Unsplit(&mut self.lines);
        std::array::from_fn(|_| unsplit.split(self.pixels))
    }
}

/// Buffers for `Omnigram::transform`.
pub struct TileScratch<'s, O: Ordinal, C: OrdinalType> {
    /// The current tile's ordinal image, row by row, and spare ordinals
    /// after it that count updates read past its last row (see
    /// `Pivots::new`).
    pub ordinal_image: &'s mut [O::Stored],
    /// The current tile's pixels in ordinal order, each with its source
    /// coordinate, in whole blocks.
    pub items: &'s mut [OmnigramItem<O::Axis>],
    /// The same coordinates on their own, in the blocks searches scan.
    pub coords: &'s mut [<O::Axis as BlockAxis>::Block],
    /// The tile sort's tables, kept zero between sorts.
    pub sort_tables: &'s mut C::SortTables<O::Position>,
}

/// A position in the tile sort's tables: a count of pixels, then a
/// position. 16 bits for tiles of byte coordinates, and 32 for wider ones.
//
// A narrow tile has at most 2^16 pixels, so all its positions fit 16 bits.
// A count or a position just past the last can reach 2^16 and wrap to
// zero, but sums of counts are still exact positions modulo 2^16, and a
// position past a value's last pixel is never used. Half the size of `u32`,
// the table for 16-bit pixels takes 128 KiB rather than 256.
pub trait SortPosition: Pod + Send + Sync {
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
