use bytemuck::Zeroable;
use wide::u16x32;

use crate::filter::MedianFilter;
use crate::geometry::PixelOffset;
use crate::omnigram::{CoordBlock, OmnigramItem};
use crate::ordinal::OrdinalType;
use crate::pivot::{FilterScratch, MAX_COLUMN_PADDING};

/// Most rows or columns an input tile can have: its pixels' coordinates are
/// bytes.
pub const MAX_TILE_SIDE: usize = 1 << u8::BITS;

/// Most pixels an input tile can have, which is also how many a 16-bit
/// ordinal can tell apart.
pub const MAX_TILE_PIXELS: usize = MAX_TILE_SIDE.pow(2);

/// Most blocks of ordinals an input tile can fill.
pub const MAX_TILE_BLOCKS: usize = MAX_TILE_PIXELS / CoordBlock::LEN;

/// Buffers a worker thread reuses from block to block.
///
/// All of them are arrays, so their lengths are part of the type, and they
/// are allocated together.
#[derive(Zeroable)]
#[zeroable(bound = "")]
pub struct BlockScratch<O: OrdinalType, C: OrdinalType> {
    /// Buffers for turning a tile into its ordinal form.
    pub tile: TileScratch<O, C>,
    /// Buffers for solving the ordinal tile.
    pub filter: FilterScratch<O>,
}

/// Channels of an image of several that its tiles split into planes and
/// solve together: all those of `image`'s pixel types.
pub const CHANNEL_GROUP: usize = 4;

/// Buffers for a tile of an image of several channels, for each of a group
/// of them: its plane of the input tile, split out of the interleaved
/// pixels, its plane of the output tile, to write back into them, and the
/// row it forwards from tile to tile.
///
/// Laid out in order from the alignment of the widest vectors, so that each
/// plane starts aligned to them.
#[derive(Zeroable)]
#[zeroable(bound = "")]
#[repr(C)]
pub struct ChannelScratch<C: OrdinalType> {
    _vector_alignment: [u16x32; 0],
    pub input: [[C; MAX_TILE_PIXELS]; CHANNEL_GROUP],
    pub output: [[C; MAX_TILE_PIXELS]; CHANNEL_GROUP],
    pub forwarded: [[PixelOffset; MedianFilter::MAX_OUTPUT_TILE_COLS]; CHANNEL_GROUP],
}

/// Buffers for `Omnigram::transform`.
#[derive(Zeroable)]
#[zeroable(bound = "")]
pub struct TileScratch<O: OrdinalType, C: OrdinalType> {
    /// The current tile's ordinal image, row by row, and spare ordinals
    /// after it that count updates read past its last row (see
    /// `Pivots::new`).
    pub ordinal_image: [O::Stored; MAX_TILE_PIXELS + MAX_COLUMN_PADDING],
    /// The current tile's pixels in ordinal order, each with its source
    /// coordinate.
    pub items: [OmnigramItem; MAX_TILE_PIXELS],
    /// The same coordinates on their own, in the blocks searches scan.
    pub coords: [CoordBlock; MAX_TILE_BLOCKS],
    /// The tile sort's tables, kept zero between sorts.
    pub sort_tables: C::SortTables,
}

/// An entry of the tile sort's table: a count of pixels, then a position.
///
/// A tile has at most 2^16 pixels, so all its positions fit 16 bits. A count
/// or a position just past the last can reach 2^16 and wrap to zero, but
/// sums of counts are still exact positions modulo 2^16, and a position
/// past a value's last pixel is never used. Half the size of `u32`, the
/// table for 16-bit pixels takes 128 KiB rather than 256.
pub type SortPosition = u16;
