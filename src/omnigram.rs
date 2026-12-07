use std::any::type_name;
use std::iter::zip;

use bytemuck::{Pod, Zeroable};
use wide::u16x32;

use crate::arch::Arch;
use crate::geometry::{CircularRegion, TileCoord};
use crate::ordinal::OrdinalType;
use crate::pivot::MAX_COLUMN_PADDING;
use crate::sort::SeenValues;
use crate::tile::{MAX_TILE_BLOCKS, MAX_TILE_PIXELS, TileScratch};
use crate::view::{PaddedView, View};

/// Associates a cardinal pixel value with its source coordinate.
#[derive(Clone, Copy, Zeroable, Pod)]
#[repr(C)]
pub struct OmnigramItem {
    /// The pixel's value, widened to the same size for every pixel type.
    // A narrower one would only be padded out to the coordinate's alignment.
    pub pixel: u16,
    pub coord: TileCoord,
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
pub struct OrdinalInBlock<'a> {
    /// The block holding the ordinal.
    pub block: &'a CoordBlock,
    /// The ordinal of the block's first item.
    pub block_start: u16,
    /// The ordinal's position within the block.
    pub index: u16,
}

/// A tile in ordinal form.
pub struct OrdinalTile<'s, O: OrdinalType> {
    /// Maps ordinals back to pixel values and coordinates.
    pub omnigram: Omnigram<'s>,
    /// The tile's pixels replaced by their ordinals, as `OrdinalType::Stored`.
    pub image: View<'s, O::Stored>,
}

/// Stores cardinal pixels in ordinal order with inverse coordinates.
///
/// Its tables are the whole scratch arrays, of which a tile uses the first
/// `blocks` blocks.
// Indexed by an ordinal, which is below their length by its type, they need
// no bounds checks.
#[derive(Clone, Copy)]
pub struct Omnigram<'s> {
    /// Each ordinal's pixel and coordinate.
    items: &'s [OmnigramItem; MAX_TILE_PIXELS],
    /// The coordinates alone, in the blocks searches scan.
    coords: &'s [CoordBlock; MAX_TILE_BLOCKS],
    /// How many blocks the tile fills, the last padded with zeros.
    blocks: usize,
}

impl Omnigram<'_> {
    /// Splits the blocks into those below `ordinal` and those from its block on.
    #[inline]
    pub fn split_at_ordinal(&self, ordinal: u16) -> (&[CoordBlock], &[CoordBlock]) {
        self.coords[..self.blocks].split_at((ordinal / CoordBlock::LEN_U16) as usize)
    }

    /// Splits the whole block array into the blocks below `ordinal` and
    /// those from its block on, for a search for a window's ranked item.
    ///
    /// Unlike `split_at_ordinal`, the upper part runs past the tile's
    /// blocks.
    //
    // That needs no bounds checks, as an ordinal's block is below the
    // array's length by its type. A search never reaches past the tile's
    // blocks: it stops at the block holding its item, and every item of a
    // window is among the tile's.
    #[inline]
    pub fn search_blocks(&self, ordinal: u16) -> (&[CoordBlock], &[CoordBlock]) {
        self.coords
            .split_at(usize::from(ordinal / CoordBlock::LEN_U16))
    }

    /// Returns the block holding `ordinal` and the ordinal's position within it.
    #[inline]
    pub fn block_of(&self, ordinal: u16) -> OrdinalInBlock<'_> {
        let index = ordinal % CoordBlock::LEN_U16;
        OrdinalInBlock {
            block: &self.coords[usize::from(ordinal / CoordBlock::LEN_U16)],
            block_start: ordinal - index,
            index,
        }
    }

    /// Maps an encoded ordinal back to its cardinal pixel value.
    pub fn pixel<C: OrdinalType, O: OrdinalType>(&self, ordinal: O) -> C {
        C::from_pixel_value(self.items[ordinal.cast_to_usize()].pixel)
    }

    /// Returns the source coordinate associated with an exact ordinal.
    #[inline]
    pub fn coord(&self, ordinal: u16) -> TileCoord {
        self.items[usize::from(ordinal)].coord
    }

    /// Finds `target` in the ordinal blocks starting at `ordinal`'s block.
    ///
    /// `ordinal` is expected to be block-aligned. Returns where the item
    /// with that coordinate is, if it appears in the remaining blocks.
    #[inline]
    pub fn locate_coord_from(
        &self,
        ordinal: u16,
        target: TileCoord,
        arch: impl Arch,
    ) -> Option<OrdinalInBlock<'_>> {
        let (_, blocks) = self.split_at_ordinal(ordinal);
        let block_starts = (ordinal..=u16::MAX).step_by(CoordBlock::LEN);

        zip(block_starts, blocks).find_map(|(block_start, block)| {
            Some(OrdinalInBlock {
                block,
                block_start,
                index: block.position(target, arch)?,
            })
        })
    }

    /// Builds an ordinal image and inverse lookup from a cardinal tile.
    ///
    /// Equal-valued pixels are ranked in raster order.
    //
    // Any order would give the same median within one tile, but a solution
    // forwarded to the next tile must keep its rank there, so overlapping
    // tiles have to agree on the relative order of the pixels they share.
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
    pub fn transform<'s, C: OrdinalType, O: OrdinalType>(
        padded_input: PaddedView<C>,
        scratch: &'s mut TileScratch<O, C>,
        arch: impl Arch,
    ) -> OrdinalTile<'s, O> {
        let cols = padded_input.cols;
        let len = padded_input.rows * cols;
        debug_assert!(len <= usize::from(u16::MAX) + 1);

        let TileScratch {
            ordinal_image,
            items,
            coords,
            sort_tables: tables,
        } = scratch;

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
            *block = CoordBlock::new(arch.copy_coords(items));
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
