//! WebAssembly with fixed-width SIMD, for byte popcounts, block bitmasks,
//! coordinate copies and lane sums.

use std::arch::wasm32::{i8x16_popcnt, u64x2_extract_lane, u64x2_splat};
use std::iter::zip;

use wide::{ShuffleExt, i8x16, i16x8, i16x16, u8x16, u16x32};

use super::Arch;
use crate::geometry::TileCoord;
use crate::omnigram::{CoordBlock, OmnigramItem};

/// WebAssembly with fixed-width SIMD.
#[derive(Clone, Copy, Default)]
pub struct Simd128;

impl Arch for Simd128 {
    /// One `i8x16.popcnt`, which LLVM doesn't form from the shifts and masks
    /// of the plain code, and which `wide` has no method for.
    #[inline]
    fn byte_popcounts(self, mask: u64) -> u64 {
        u64x2_extract_lane::<0>(i8x16_popcnt(u64x2_splat(mask)))
    }

    /// Wasm's `i16x8.bitmask`, which `to_bitmask` uses, takes engines a
    /// narrowing and a byte mask each; narrowing two vectors at once first
    /// gives one byte mask per 16 items instead of two. Truncating as the
    /// plain code does becomes a general byte shuffle instead, even clamped
    /// to `i8` first as LLVM's pattern for the narrowing has it: LLVM drops
    /// the clamp from lanes it knows are all ones or all zeros.
    #[inline]
    fn bitmask(self, flags: [u16x32; 2]) -> u64 {
        let pairs: [i16x16; 4] = bytemuck::must_cast(flags);
        zip(0.., pairs).fold(0, |mask, (pair, flags)| {
            let bytes = i8x16::from_i16x16_saturate(flags);
            mask | u64::from(bytes.to_bitmask()) << (16 * pair)
        })
    }

    /// Each eight items' coordinates in one shuffle of their bytes, where
    /// LLVM narrows them from 32-bit lanes with shifts and three shuffles.
    #[inline]
    fn copy_coords(self, items: &[OmnigramItem; CoordBlock::LEN]) -> [TileCoord; CoordBlock::LEN] {
        let coord_bytes = u8x16::new([2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31]);
        let items: [u8x16; CoordBlock::LEN / 4] = bytemuck::must_cast(*items);
        let coords: [u8x16; CoordBlock::LEN / 8] =
            std::array::from_fn(|pair| [items[2 * pair], items[2 * pair + 1]].shuffle(coord_bytes));
        bytemuck::must_cast(coords)
    }

    /// Wasm SIMD adds pairs of lanes into 32-bit lanes in one instruction,
    /// `wide`'s `dot` with ones, where LLVM, and `wide`'s `reduce_add`, take
    /// out every lane on its own.
    #[inline]
    fn sum_lanes(self, lanes: i16x8) -> i16 {
        let pairs = lanes.dot(i16x8::splat(1)).to_array();
        #[expect(clippy::cast_possible_truncation, reason = "the sum fits")]
        {
            pairs.iter().sum::<i32>() as i16
        }
    }
}
