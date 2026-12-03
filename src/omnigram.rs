use std::any::type_name;
use std::iter::zip;

use bytemuck::{Pod, Zeroable};
use wide::u16x32;

use crate::geometry::{CircularRegion, TileCoord};
use crate::ordinal::OrdinalType;
use crate::sort::SeenValues;
use crate::tile::{MAX_TILE_BLOCKS, MAX_TILE_PIXELS, TileScratch};
use crate::view::{PaddedView, View};

/// Associates a cardinal pixel value with its source coordinate.
#[derive(Clone, Copy, Zeroable, Pod)]
#[repr(C)]
pub struct OmnigramItem {
    /// The pixel's value, widened to the same size for every pixel type: a
    /// narrower one would only be padded out to the coordinate's alignment.
    pub pixel: u16,
    pub coord: TileCoord,
}

/// The coordinates of one SIMD-sized range of ordinals, two bytes each.
#[derive(Clone, Copy, Zeroable, Pod)]
#[repr(C, align(128))]
#[expect(
    clippy::use_self,
    reason = "the derives repeat the field type where `Self` means nothing"
)]
pub struct CoordBlock(pub [TileCoord; CoordBlock::LEN]);

impl CoordBlock {
    /// Number of items, and so of consecutive ordinals, in each block.
    pub const LEN: usize = 64;

    /// `LEN` as an ordinal distance.
    #[expect(clippy::cast_possible_truncation)]
    pub const LEN_U16: u16 = Self::LEN as u16;

    /// An item's coordinates as one 16-bit lane, `x` then `y` in memory.
    #[inline]
    const fn lane(coord: TileCoord) -> u16 {
        u16::from_ne_bytes(coord.0.0)
    }

    /// The coordinates as 16-bit lanes, one per item.
    #[inline]
    const fn lanes(&self) -> [u16x32; 2] {
        bytemuck::must_cast(self.0)
    }

    /// The coordinates as bytes, `x` then `y` for each item.
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    const fn bytes(&self) -> [wide::u8x64; 2] {
        bytemuck::must_cast(self.0)
    }

    /// Returns a bitmask of items inside the circular window centered at `(col, row)`.
    ///
    /// Bit `i` is set when item `i` lies within the squared-distance `threshold`.
    #[inline]
    pub fn cmp(&self, region: CircularRegion<'_>) -> u64 {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        let flags = self.inside_neon(region);
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        let flags = self.inside(region);
        Self::bitmask(flags)
    }

    /// Per-item lane masks of the items inside the window.
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "the threshold fits 15 bits"
    )]
    fn inside(&self, region: CircularRegion<'_>) -> [u16x32; 2] {
        let center: wide::u8x64 = bytemuck::must_cast(u16x32::splat(Self::lane(region.center)));
        // Compared as signed, as `threshold + 1 > distance`: one instruction,
        // where an unsigned `distance <= threshold` takes two without
        // AVX-512. Both fit 15 bits: a squared distance of clamped
        // differences is at most `2 * i8::MAX²`, and the threshold is below
        // `i8::MAX²` (see `MAX_RADIUS`).
        let above = wide::i16x32::splat(region.kernel.threshold as i16 + 1);
        // Clamping the difference keeps it a valid signed byte for the
        // multiply, and a clamped difference is outside every window (see
        // `MAX_RADIUS`).
        let limit = wide::u8x64::splat(i8::MAX.cast_unsigned());
        let inside = |coords: wide::u8x64| -> u16x32 {
            let diff = abs_diff_bytes(coords, center).min(limit);
            let distance: wide::i16x32 = bytemuck::must_cast(square_pairs(diff));
            bytemuck::must_cast(above.simd_gt(distance))
        };
        // Two calls rather than `array::map`, which AArch64 builds leave out
        // of line, calling the closure through a loop per half.
        let [first, second] = self.bytes();
        [inside(first), inside(second)]
    }

    /// The largest coordinate difference whose square, twice, fits 16 bits.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    pub const NEON_MAX_DIFF: usize = (u16::MAX as usize / 2).isqrt();

    /// Per-item lane masks of the items inside the window, for NEON.
    ///
    /// NEON loads the coordinates apart, as `x`s and `y`s, so each item's
    /// squared distance is a widening multiply and a multiply-accumulate into
    /// one lane, rather than adjacent bytes squared and then added in pairs.
    /// It compares unsigned 16-bit lanes directly, so the squares need
    /// neither the clamp nor the signed compare of the portable path. The
    /// sum fits 16 bits because NEON tiles keep every difference within
    /// `NEON_MAX_DIFF`.
    ///
    /// Plain code gets all of that from LLVM: the loop over interleaved
    /// pairs vectorizes to two-way loads, `max - min` of bytes is LLVM's
    /// pattern for a byte absolute difference, and squares of widened bytes
    /// summed in 16 bits are its pattern for widening multiplies. Rust's
    /// `abs_diff` is neither absolute-difference pattern, and LLVM widens
    /// before taking it.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the threshold fits 15 bits"
    )]
    fn inside_neon(&self, region: CircularRegion<'_>) -> [u16x32; 2] {
        use crate::geometry::Vec2;
        let [x, y] = region.center.0.0;
        let threshold = region.kernel.threshold as u16;
        let mut flags = [0; Self::LEN];
        for (flag, &TileCoord(Vec2([item_x, item_y]))) in flags.iter_mut().zip(&self.0) {
            let dx = u16::from(item_x.max(x) - item_x.min(x));
            let dy = u16::from(item_y.max(y) - item_y.min(y));
            *flag = if dx * dx + dy * dy <= threshold {
                u16::MAX
            } else {
                0
            };
        }
        bytemuck::must_cast(flags)
    }

    /// Returns the position of the item located at `target`, if any.
    #[inline]
    #[expect(clippy::cast_possible_truncation)]
    fn position(&self, target: TileCoord) -> Option<u16> {
        let target = u16x32::splat(Self::lane(target));
        let matches = Self::bitmask(self.lanes().map(|coords| coords.simd_eq(target)));
        (matches != 0).then(|| matches.trailing_zeros() as u16)
    }

    /// Packs per-item lane masks, all ones or all zeros, into a bitmask with
    /// bit `i` set for item `i`.
    #[inline]
    fn bitmask(flags: [u16x32; 2]) -> u64 {
        // AVX-512BW moves a mask out of 16-bit lanes directly.
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
        let [low, high] = flags.map(|flags| u64::from(flags.to_bitmask()));
        // Elsewhere, such as AVX2, which has no movemask for 16-bit lanes,
        // truncating the lanes to bytes first gives one byte mask per 32
        // items: LLVM sees the lanes are all ones or all zeros and narrows
        // them with a saturating pack, two vectors at once. `wide`'s
        // `to_bitmask` for 16-bit lanes narrows each half on its own, which
        // takes a cross-lane extract per 16 items.
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "avx512bw"),
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        let [low, high] = {
            // Called twice rather than through `flags.map`, whose closure
            // LLVM keeps out of line, where it no longer sees the comparisons
            // that made the lanes and shifts each lane's low byte into place
            // before narrowing.
            #[inline]
            fn bits(flags: u16x32) -> u64 {
                let lanes = flags.to_array();
                #[expect(clippy::cast_possible_truncation, reason = "mask lanes")]
                let bytes = std::array::from_fn(|lane| lanes[lane] as i8);
                u64::from(wide::i8x32::new(bytes).to_bitmask())
            }
            let [first, second] = flags;
            [bits(first), bits(second)]
        };
        // Wasm's `i16x8.bitmask`, which `to_bitmask` uses, takes engines a
        // narrowing and a byte mask each; narrowing two vectors at once
        // first gives one byte mask per 16 items instead of two. Truncating
        // as above becomes a general byte shuffle instead, even clamped to
        // `i8` first as LLVM's pattern for the narrowing has it: LLVM drops
        // the clamp from lanes it knows are all ones or all zeros.
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let (low, high) = {
            use std::arch::wasm32::{i8x16_bitmask, i8x16_narrow_i16x8, v128};
            let vectors: [v128; 8] = bytemuck::must_cast(flags);
            let mask = (0..4).fold(0, |mask, pair| {
                let bytes = i8x16_narrow_i16x8(vectors[2 * pair], vectors[2 * pair + 1]);
                mask | u64::from(i8x16_bitmask(bytes)) << (16 * pair)
            });
            (mask, 0)
        };
        // NEON has no movemask. Narrowing pairs of vectors to bytes and
        // weighting each byte by its bit, three rounds of pairwise adds sum
        // eight bytes into each of the mask's bytes; `to_bitmask` instead
        // sums each eight lanes across a register and merges the results.
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        let (low, high) = {
            use std::arch::aarch64::{
                uint16x8_t, vandq_u8, vgetq_lane_u64, vld1q_u8, vpaddq_u8, vreinterpretq_u8_u16,
                vreinterpretq_u64_u8, vuzp1q_u8,
            };
            let vectors: [uint16x8_t; 8] = bytemuck::must_cast(flags);
            let weights = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
            // SAFETY: only compiled where the target enables NEON.
            let mask = unsafe {
                let mut weights = vld1q_u8(weights.as_ptr());
                // Hidden from LLVM, which otherwise sees that the weighted
                // bytes have no bits in common and splits each pairwise add
                // into two unzips and an OR. An empty, pure `asm!` hides
                // the value without touching memory, so the weights stay
                // in a register across blocks, where `black_box` would
                // store and reload them, and everything else, every block.
                std::arch::asm!(
                    "/* {weights:v} */",
                    weights = inout(vreg) weights,
                    options(pure, nomem, nostack, preserves_flags),
                );
                let bytes = |pair: usize| {
                    let [first, second] = [vectors[2 * pair], vectors[2 * pair + 1]];
                    let bytes =
                        vuzp1q_u8(vreinterpretq_u8_u16(first), vreinterpretq_u8_u16(second));
                    vandq_u8(bytes, weights)
                };
                let halves = [vpaddq_u8(bytes(0), bytes(1)), vpaddq_u8(bytes(2), bytes(3))];
                let quarters = vpaddq_u8(halves[0], halves[1]);
                let mut eighths = vpaddq_u8(quarters, quarters);
                // Hidden from LLVM like the weights: it otherwise turns this
                // pairwise add, of which only the low half is used, into a
                // narrowing, an unzip and an add.
                std::arch::asm!(
                    "/* {eighths:v} */",
                    eighths = inout(vreg) eighths,
                    options(pure, nomem, nostack, preserves_flags),
                );
                vgetq_lane_u64::<0>(vreinterpretq_u64_u8(eighths))
            };
            (mask, 0)
        };
        low | high << 32
    }
}

/// Returns each byte's distance from the same byte of `other`.
#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
#[inline]
fn abs_diff_bytes(bytes: wide::u8x64, other: wide::u8x64) -> wide::u8x64 {
    bytes.saturating_sub(other) | other.saturating_sub(bytes)
}

/// Squares each byte of `diff` and adds the two of each item into its 16-bit
/// lane. Every byte must be at most `i8::MAX`, so that the sum fits.
#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
#[inline]
fn square_pairs(diff: wide::u8x64) -> u16x32 {
    // `pmaddubsw` multiplies unsigned by signed bytes and adds adjacent
    // products, which is exactly this for bytes that are valid either way.
    // It has to be called by name: LLVM only forms it from plain code that
    // multiplies a zero- by a sign-extended byte of each even and each odd
    // byte and saturates their sum to 16 bits, and every way of writing
    // that here either lets it prove the signed byte non-negative (the
    // clamp does) and fold the extension away, or gets widened to 32 bits
    // first and lowered to `pmaddwd` at three to five times the cost.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    {
        // SAFETY: only compiled where the target enables AVX-512BW.
        unsafe { std::arch::x86_64::_mm512_maddubs_epi16(diff.into(), diff.into()) }.into()
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512bw")
    ))]
    {
        let halves: [wide::u8x32; 2] = bytemuck::must_cast(diff);
        // SAFETY: only compiled where the target enables AVX2.
        let sums = halves.map(|diff| -> wide::u16x16 {
            unsafe { std::arch::x86_64::_mm256_maddubs_epi16(diff.into(), diff.into()) }.into()
        });
        bytemuck::must_cast(sums)
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "ssse3",
        not(target_feature = "avx2")
    ))]
    {
        let quarters: [wide::u8x16; 4] = bytemuck::must_cast(diff);
        // SAFETY: only compiled where the target enables SSSE3.
        let sums = quarters.map(|diff| -> wide::u16x8 {
            unsafe { std::arch::x86_64::_mm_maddubs_epi16(diff.into(), diff.into()) }.into()
        });
        bytemuck::must_cast(sums)
    }
    // Relaxed Wasm SIMD's dot product of signed and 7-bit bytes is
    // `pmaddubsw` for bytes up to 127, which these are.
    #[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
    {
        use std::arch::wasm32::{i16x8_relaxed_dot_i8x16_i7x16, v128};
        let quarters: [v128; 4] = bytemuck::must_cast(diff);
        let sums = quarters.map(|diff| i16x8_relaxed_dot_i8x16_i7x16(diff, diff));
        bytemuck::must_cast(sums)
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "ssse3"),
        all(target_arch = "wasm32", target_feature = "relaxed-simd")
    )))]
    {
        let pairs: u16x32 = bytemuck::must_cast(diff);
        let (x, y) = (pairs & u16x32::splat(0xFF), pairs >> 8);
        x * x + y * y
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
#[derive(Clone, Copy)]
///
/// Its tables are the whole scratch arrays, of which a tile uses the first
/// `blocks` blocks: indexed by an ordinal, which is below their length by
/// its type, they need no bounds checks.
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
    /// blocks, which needs no bounds checks, as an ordinal's block is below
    /// the array's length by its type. A search never reaches past the
    /// tile's blocks: it stops at the block holding its item, and every
    /// item of a window is among the tile's.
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
    pub fn locate_coord_from(&self, ordinal: u16, target: TileCoord) -> Option<OrdinalInBlock<'_>> {
        let (_, blocks) = self.split_at_ordinal(ordinal);
        let block_starts = (ordinal..=u16::MAX).step_by(CoordBlock::LEN);

        zip(block_starts, blocks).find_map(|(block_start, block)| {
            Some(OrdinalInBlock {
                block,
                block_start,
                index: block.position(target)?,
            })
        })
    }

    /// Builds an ordinal image and inverse lookup from a cardinal tile.
    ///
    /// Equal-valued pixels are ranked in raster order. Any order would give
    /// the same median within one tile, but a solution forwarded to the next
    /// tile must keep its rank there, so overlapping tiles have to agree on
    /// the relative order of the pixels they share.
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
    pub fn transform<'s, C: OrdinalType, O: OrdinalType>(
        padded_input: PaddedView<C>,
        scratch: &'s mut TileScratch<O, C>,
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

        // Every pixel gets an ordinal below, so stale contents don't matter.
        let ordinal_image = &mut ordinal_image[..len];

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

        C::sort_tile::<O>(padded_input, &seen, tables, ordinal_image, tuples);

        // Copies the coordinates out for the searches, which read nothing
        // else and so scan half the bytes.
        for (block, items) in zip(
            &mut coords[..blocks],
            tuples.as_chunks::<{ CoordBlock::LEN }>().0,
        ) {
            // Wasm takes each eight items' coordinates in one shuffle of
            // their bytes, while LLVM narrows them from 32-bit lanes with
            // shifts and three shuffles.
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                use wide::{ShuffleExt, u8x16};
                let coord_bytes =
                    u8x16::new([2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31]);
                let items: [u8x16; CoordBlock::LEN / 4] = bytemuck::must_cast(*items);
                let coords: [u8x16; CoordBlock::LEN / 8] = std::array::from_fn(|pair| {
                    [items[2 * pair], items[2 * pair + 1]].shuffle(coord_bytes)
                });
                block.0 = bytemuck::must_cast(coords);
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            {
                block.0 = items.map(|item| item.coord);
            }
        }

        OrdinalTile {
            omnigram: Omnigram {
                items,
                coords,
                blocks,
            },
            image: View::new(ordinal_image, cols),
        }
    }
}
