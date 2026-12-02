use bytemuck::Zeroable;

use crate::omnigram::{CoordBlock, OmnigramItem};
use crate::ordinal::OrdinalType;
use crate::pivot::FilterScratch;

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
#[zeroable(bound = "O: Zeroable")]
pub struct BlockScratch<O, C: OrdinalType> {
    /// Buffers for turning a tile into its ordinal form.
    pub tile: TileScratch<O, C>,
    /// Buffers for solving the ordinal tile.
    pub filter: FilterScratch<O>,
}

/// Buffers for `Omnigram::transform`.
#[derive(Zeroable)]
#[zeroable(bound = "O: Zeroable")]
pub struct TileScratch<O, C: OrdinalType> {
    /// The current tile's ordinal image, row by row.
    pub ordinal_image: [O; MAX_TILE_PIXELS],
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
///
/// AVX-512 updates the table with 32-bit gathers and scatters, which have no
/// 16-bit forms: a 32-bit store would overwrite the next entry.
#[cfg(not(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512cd",
    target_feature = "avx512vpopcntdq"
)))]
pub type SortPosition = u16;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512cd",
    target_feature = "avx512vpopcntdq"
))]
pub type SortPosition = u32;

/// Returns a position of the tile sort, which is below 2^16.
#[inline]
#[allow(
    trivial_numeric_casts,
    clippy::unnecessary_cast,
    clippy::cast_possible_truncation,
    reason = "`SortPosition` is `u16` or `u32` depending on the target"
)]
pub const fn sort_position_u16(position: SortPosition) -> u16 {
    position as u16
}
