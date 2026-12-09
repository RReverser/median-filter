//! WebAssembly with relaxed SIMD, for its dot product of bytes.

use std::arch::wasm32::{i16x8_relaxed_dot_i8x16_i7x16, v128};

use wide::{i16x8, u8x64, u16x32};

use super::Arch;
use super::simd128::Simd128;
use crate::geometry::TileCoord;
use crate::omnigram::{CoordBlock, OmnigramItem};

/// WebAssembly with relaxed SIMD, and so with fixed-width SIMD.
#[derive(Clone, Copy, Default)]
pub struct RelaxedSimd;

impl Arch for RelaxedSimd {
    const MIN_WIDE_RADIUS: Option<usize> = Simd128::MIN_WIDE_RADIUS;

    #[inline]
    fn byte_popcounts(self, mask: u64) -> u64 {
        Simd128.byte_popcounts(mask)
    }

    /// The dot product of signed and 7-bit bytes is `pmaddubsw` for bytes up
    /// to 127, which these are.
    // `wide`'s dot products are of 16-bit lanes.
    #[inline]
    fn square_pairs(self, diff: u8x64) -> u16x32 {
        let quarters: [v128; 4] = bytemuck::must_cast(diff);
        let sums = quarters.map(|diff| i16x8_relaxed_dot_i8x16_i7x16(diff, diff));
        bytemuck::must_cast(sums)
    }

    #[inline]
    fn bitmask(self, flags: [u16x32; 2]) -> u64 {
        Simd128.bitmask(flags)
    }

    #[inline]
    fn copy_coords(self, items: &[OmnigramItem; CoordBlock::LEN]) -> [TileCoord; CoordBlock::LEN] {
        Simd128.copy_coords(items)
    }

    #[inline]
    fn sum_lanes(self, lanes: i16x8) -> i16 {
        Simd128.sum_lanes(lanes)
    }
}
