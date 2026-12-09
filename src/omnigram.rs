use std::any::type_name;
use std::iter::zip;

use bytemuck::{Pod, Zeroable};
use wide::{i16x32, u16x32};

use crate::arch::Arch;
use crate::geometry::{Axis, CircularRegion, TileCoord, Vec2};
use crate::ordinal::{Ordinal, OrdinalType};
use crate::pivot::MAX_COLUMN_PADDING;
use crate::sort::SeenValues;
use crate::tile::TileScratch;
use crate::view::{PaddedView, View};

/// Associates a cardinal pixel value with its source coordinate.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct OmnigramItem<K: Axis = u8> {
    /// The pixel's value, widened to the same size for every pixel type.
    // A narrower one would only be padded out to the coordinate's alignment.
    pub pixel: u16,
    pub coord: TileCoord<K>,
}

// SAFETY: a `u16` and two coordinates, `u8` or `u16`, the only axes: plain
// integers of at most its alignment, so without padding.
unsafe impl<K: Axis> Zeroable for OmnigramItem<K> {}
unsafe impl<K: Axis> Pod for OmnigramItem<K> {}

/// How the blocks of an axis's coordinates are stored and tested.
pub trait BlockAxis: Axis {
    /// Whether these are bytes, whose window tests some targets limit to
    /// differences of `Arch::MAX_COORD_DIFF`.
    const BYTES: bool;

    /// The coordinates of `CoordBlock::LEN` consecutive ordinals.
    type Block: Copy + Zeroable + Send + Sync;

    /// The block of `items`' coordinates.
    fn block(items: &[OmnigramItem<Self>; CoordBlock::LEN], arch: impl Arch) -> Self::Block;

    /// A bitmask of the items of `block` inside `region`: bit `i` is set
    /// when item `i` lies within its squared-distance threshold.
    fn inside(block: &Self::Block, region: CircularRegion<'_, Self>, arch: impl Arch) -> u64;

    /// The position in `block` of the item at `target`, if any.
    fn position(block: &Self::Block, target: TileCoord<Self>, arch: impl Arch) -> Option<u16>;
}

impl BlockAxis for u8 {
    const BYTES: bool = true;

    type Block = CoordBlock;

    #[inline]
    fn block(items: &[OmnigramItem; CoordBlock::LEN], arch: impl Arch) -> CoordBlock {
        CoordBlock::new(arch.copy_coords(items))
    }

    #[inline]
    fn inside(block: &CoordBlock, region: CircularRegion<'_>, arch: impl Arch) -> u64 {
        block.cmp(region, arch)
    }

    #[inline]
    fn position(block: &CoordBlock, target: TileCoord, arch: impl Arch) -> Option<u16> {
        block.position(target, arch)
    }
}

/// The coordinates of one block of ordinals of a tile wider than a byte
/// can number, 16 bits each, the items' `x` coordinates and then their `y`.
//
// Kept apart, so that a window test squares and adds each item's distances
// in 16-bit lanes in item order, which `Arch::bitmask` takes as they are.
// A distance clamped to `i8::MAX` is outside every window (see
// `MAX_RADIUS`), and squares that small add up within 16 bits.
#[derive(Clone, Copy, Zeroable)]
#[repr(C, align(128))]
pub struct WideBlock {
    x: [u16; CoordBlock::LEN],
    y: [u16; CoordBlock::LEN],
}

impl WideBlock {
    /// One axis's coordinates as two vectors.
    #[inline]
    const fn lanes(axis: &[u16; CoordBlock::LEN]) -> [u16x32; 2] {
        bytemuck::must_cast(*axis)
    }
}

impl BlockAxis for u16 {
    const BYTES: bool = false;

    type Block = WideBlock;

    #[inline]
    fn block(items: &[OmnigramItem<Self>; CoordBlock::LEN], _arch: impl Arch) -> WideBlock {
        WideBlock {
            x: items.map(|item| item.coord.0.0[0]),
            y: items.map(|item| item.coord.0.0[1]),
        }
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "coordinates and a threshold of 15 bits"
    )]
    fn inside(block: &WideBlock, region: CircularRegion<'_, Self>, arch: impl Arch) -> u64 {
        let Vec2([x, y]) = region.center.0;
        let limit = i16x32::splat(i16::from(i8::MAX));
        let above = i16x32::splat(region.kernel.threshold as i16 + 1);
        // Signed, as coordinates fit 15 bits: x86-64's baseline has signed
        // 16-bit minimums and maximums, but not unsigned ones.
        let squared = |coords: u16x32, center: Self| {
            let difference =
                bytemuck::must_cast::<_, i16x32>(coords) - i16x32::splat(center as i16);
            let distance = difference.max(i16x32::ZERO - difference).min(limit);
            distance * distance
        };
        let [x0, x1] = WideBlock::lanes(&block.x);
        let [y0, y1] = WideBlock::lanes(&block.y);
        let inside = |xs: u16x32, ys: u16x32| -> u16x32 {
            bytemuck::must_cast(above.simd_gt(squared(xs, x) + squared(ys, y)))
        };
        arch.bitmask([inside(x0, y0), inside(x1, y1)])
    }

    #[inline]
    fn position(block: &WideBlock, target: TileCoord<Self>, arch: impl Arch) -> Option<u16> {
        let Vec2([x, y]) = target.0;
        let [x0, x1] = WideBlock::lanes(&block.x);
        let [y0, y1] = WideBlock::lanes(&block.y);
        let (x, y) = (u16x32::splat(x), u16x32::splat(y));
        let matches = arch.bitmask([x0.simd_eq(x) & y0.simd_eq(y), x1.simd_eq(x) & y1.simd_eq(y)]);
        #[expect(clippy::cast_possible_truncation, reason = "positions are below 64")]
        (matches != 0).then(|| matches.trailing_zeros() as Self)
    }
}

/// The coordinates of one SIMD-sized range of ordinals, two bytes each,
/// with each byte's top bit flipped, so that they order as signed bytes.
//
// Signed bytes' saturating differences give a window test's distances in
// fewer instructions than unsigned bytes' do; see `Arch::inside`.
#[derive(Clone, Copy, Zeroable, Pod)]
#[repr(C, align(128))]
#[expect(
    clippy::use_self,
    reason = "the derives repeat the field type where `Self` means nothing"
)]
pub struct CoordBlock([TileCoord; CoordBlock::LEN]);

impl CoordBlock {
    /// Number of items, and so of consecutive ordinals, in each block.
    pub const LEN: usize = 64;

    /// `LEN` as an ordinal distance.
    #[expect(clippy::cast_possible_truncation)]
    pub const LEN_U16: u16 = Self::LEN as u16;

    /// `LEN` as a distance between exact ordinals.
    #[expect(clippy::cast_possible_truncation)]
    pub const LEN_U32: u32 = Self::LEN as u32;

    /// The top bit of each coordinate byte of a lane.
    const FLIP: u16 = 0x8080;

    /// A block of `coords`.
    #[inline]
    pub fn new(coords: [TileCoord; Self::LEN]) -> Self {
        let lanes: [u16x32; 2] = bytemuck::must_cast(coords);
        bytemuck::must_cast(lanes.map(|lanes| lanes ^ u16x32::splat(Self::FLIP)))
    }

    /// An item's coordinates as one 16-bit lane of a block, `x` then `y` in
    /// memory.
    #[inline]
    pub const fn lane(coord: TileCoord) -> u16 {
        u16::from_ne_bytes(coord.0.0) ^ Self::FLIP
    }

    /// An item's coordinates as a block holds them, `x` then `y`.
    #[inline]
    pub const fn signed(coord: TileCoord) -> [i8; 2] {
        let [x, y] = coord.0.0;
        [(x ^ 0x80).cast_signed(), (y ^ 0x80).cast_signed()]
    }

    /// The items' coordinates as `signed` gives them.
    #[inline]
    pub const fn items(&self) -> &[[i8; 2]; Self::LEN] {
        bytemuck::must_cast_ref(&self.0)
    }

    /// The coordinates as 16-bit lanes, one per item.
    #[inline]
    const fn lanes(&self) -> [u16x32; 2] {
        bytemuck::must_cast(self.0)
    }

    /// The coordinates as bytes, `x` then `y` for each item, as `signed`
    /// gives them.
    #[inline]
    pub const fn bytes(&self) -> [wide::i8x64; 2] {
        bytemuck::must_cast(self.0)
    }

    /// Returns a bitmask of the items inside `region`: bit `i` is set when
    /// item `i` lies within its squared-distance threshold.
    #[inline]
    pub fn cmp(&self, region: CircularRegion<'_>, arch: impl Arch) -> u64 {
        arch.bitmask(arch.inside(self, region))
    }

    /// Returns the position of the item located at `target`, if any.
    #[inline]
    #[expect(clippy::cast_possible_truncation)]
    fn position(&self, target: TileCoord, arch: impl Arch) -> Option<u16> {
        let target = u16x32::splat(Self::lane(target));
        let matches = arch.bitmask(self.lanes().map(|coords| coords.simd_eq(target)));
        (matches != 0).then(|| matches.trailing_zeros() as u16)
    }
}

/// Where an ordinal sits in the omnigram.
pub struct OrdinalInBlock<'a, B> {
    /// The block holding the ordinal.
    pub block: &'a B,
    /// The ordinal of the block's first item.
    pub block_start: u32,
    /// The ordinal's position within the block.
    pub index: u16,
}

/// A tile in ordinal form.
pub struct OrdinalTile<'s, O: Ordinal> {
    /// Maps ordinals back to pixel values and coordinates.
    pub omnigram: Omnigram<'s, O::Axis>,
    /// The tile's pixels replaced by their ordinals, as `Ordinal::Stored`.
    pub image: View<'s, O::Stored>,
}

/// Stores cardinal pixels in ordinal order with inverse coordinates.
///
/// Its tables are the whole scratch buffers, of which a tile uses the first
/// `blocks` blocks.
#[derive(Clone, Copy)]
pub struct Omnigram<'s, K: BlockAxis = u8> {
    /// Each ordinal's pixel and coordinate.
    items: &'s [OmnigramItem<K>],
    /// The coordinates alone, in the blocks searches scan.
    coords: &'s [K::Block],
    /// How many blocks the tile fills, the last padded with zeros.
    blocks: usize,
}

/// The block of ordinal `ordinal`.
#[inline]
const fn block_index(ordinal: u32) -> usize {
    (ordinal / CoordBlock::LEN_U32) as usize
}

impl<K: BlockAxis> Omnigram<'_, K> {
    /// Splits the blocks into those below `ordinal` and those from its block on.
    #[inline]
    pub fn split_at_ordinal(&self, ordinal: u32) -> (&[K::Block], &[K::Block]) {
        self.coords[..self.blocks].split_at(block_index(ordinal))
    }

    /// Splits the whole block buffer into the blocks below `ordinal` and
    /// those from its block on, for a search for a window's ranked item.
    ///
    /// Unlike `split_at_ordinal`, the upper part runs past the tile's
    /// blocks.
    //
    // A search never reaches past the tile's blocks: it stops at the block
    // holding its item, and every item of a window is among the tile's.
    #[inline]
    pub const fn search_blocks(&self, ordinal: u32) -> (&[K::Block], &[K::Block]) {
        self.coords.split_at(block_index(ordinal))
    }

    /// Returns the block holding `ordinal` and the ordinal's position within it.
    #[inline]
    pub const fn block_of(&self, ordinal: u32) -> OrdinalInBlock<'_, K::Block> {
        let index = ordinal % CoordBlock::LEN_U32;
        OrdinalInBlock {
            block: &self.coords[block_index(ordinal)],
            block_start: ordinal - index,
            index: index as u16,
        }
    }

    /// Maps an exact ordinal back to its cardinal pixel value.
    #[inline]
    pub fn pixel<C: OrdinalType>(&self, ordinal: u32) -> C {
        C::from_pixel_value(self.items[ordinal as usize].pixel)
    }

    /// Returns the source coordinate associated with an exact ordinal.
    #[inline]
    pub const fn coord(&self, ordinal: u32) -> TileCoord<K> {
        self.items[ordinal as usize].coord
    }

    /// Finds `target` in the ordinal blocks starting at `ordinal`'s block.
    ///
    /// `ordinal` is expected to be block-aligned. Returns where the item
    /// with that coordinate is, if it appears in the remaining blocks.
    #[inline]
    pub fn locate_coord_from(
        &self,
        ordinal: u32,
        target: TileCoord<K>,
        arch: impl Arch,
    ) -> Option<OrdinalInBlock<'_, K::Block>> {
        let (_, blocks) = self.split_at_ordinal(ordinal);
        let block_starts = (ordinal..).step_by(CoordBlock::LEN);

        zip(block_starts, blocks).find_map(|(block_start, block)| {
            Some(OrdinalInBlock {
                block,
                block_start,
                index: K::position(block, target, arch)?,
            })
        })
    }
}

impl<K: BlockAxis> Omnigram<'_, K> {
    /// Builds an ordinal image and inverse lookup from a cardinal tile.
    ///
    /// Equal-valued pixels are ranked in raster order.
    //
    // Any order would give the same median within one tile, but a solution
    // forwarded to the next tile must keep its rank there, so overlapping
    // tiles have to agree on the relative order of the pixels they share.
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
    pub fn transform<'s, C: OrdinalType, O: Ordinal<Axis = K>>(
        padded_input: PaddedView<C>,
        scratch: &'s mut TileScratch<O, C>,
        arch: impl Arch,
    ) -> OrdinalTile<'s, O> {
        let cols = padded_input.cols;
        let len = padded_input.rows * cols;
        debug_assert!(len <= scratch.items.as_ref().len());

        let TileScratch {
            ordinal_image,
            items,
            coords,
            sort_tables: tables,
        } = scratch;
        let (ordinal_image, items, coords) =
            (ordinal_image.as_mut(), items.as_mut(), coords.as_mut());

        // Every pixel gets an ordinal below, so stale contents don't matter,
        // nor do those of the spare ordinals after them.
        let spare_len = len + MAX_COLUMN_PADDING;
        let ordinal_image = &mut ordinal_image[..spare_len];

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

        C::sort_tile::<O>(
            padded_input,
            &seen,
            tables,
            &mut ordinal_image[..len],
            tuples,
        );

        // Copies the coordinates out for the searches, which read nothing
        // else and so scan half the bytes.
        for (block, items) in zip(
            &mut coords[..blocks],
            tuples.as_chunks::<{ CoordBlock::LEN }>().0,
        ) {
            *block = O::Axis::block(items, arch);
        }

        OrdinalTile {
            omnigram: Omnigram {
                items,
                coords,
                blocks,
            },
            image: View::with_spare(ordinal_image, cols, padded_input.rows),
        }
    }
}
