//! x86-64 with AVX2, for 256-bit `pmaddubsw` and interleaves within
//! 128-bit lanes.

use std::arch::x86_64::{
    __m256i, _mm256_maddubs_epi16, _mm256_permute4x64_epi64, _mm256_unpackhi_epi8,
    _mm256_unpackhi_epi16, _mm256_unpackhi_epi32, _mm256_unpackhi_epi64, _mm256_unpacklo_epi8,
    _mm256_unpacklo_epi16, _mm256_unpacklo_epi32, _mm256_unpacklo_epi64,
};

use wide::{u8x64, u16x32};

use super::Arch;
use crate::pivot::TRANSPOSE_BLOCK;

/// x86-64 with AVX2.
#[derive(Clone, Copy, Default)]
pub struct Avx2;

impl Arch for Avx2 {
    /// `pmaddubsw`, as for SSSE3, twice as wide.
    #[inline]
    fn square_pairs(self, diff: u8x64) -> u16x32 {
        let halves: [wide::u8x32; 2] = bytemuck::must_cast(diff);
        // SAFETY: this module is only compiled where the target enables AVX2.
        let sums = halves.map(|diff| -> wide::u16x16 {
            unsafe { _mm256_maddubs_epi16(diff.into(), diff.into()) }.into()
        });
        bytemuck::must_cast(sums)
    }

    /// Each vector holds a row from each half of the block, a 128-bit lane
    /// each, and each lane's transpose leaves a step's upper rows and the
    /// step 8 later's, which one permute per vector brings together with the
    /// lower rows.
    #[inline]
    fn transpose_bytes(self, rows: [&[i8; 16]; TRANSPOSE_BLOCK]) -> [[i8; TRANSPOSE_BLOCK]; 16] {
        let rows: [__m256i; 8] =
            std::array::from_fn(|row| bytemuck::must_cast([*rows[row], *rows[row + 8]]));
        // SAFETY: this module is only compiled where the target enables AVX2.
        let pairs = std::array::from_fn(|i| unsafe {
            let (x, y) = (rows[i % 4 * 2], rows[i % 4 * 2 + 1]);
            if i < 4 {
                _mm256_unpacklo_epi8(x, y)
            } else {
                _mm256_unpackhi_epi8(x, y)
            }
        });
        let steps = transpose_lanes(pairs)
            // SAFETY: as above.
            .map(|steps| unsafe { _mm256_permute4x64_epi64::<0b11_01_10_00>(steps) });
        let halves: [[[i8; 16]; 2]; 8] = bytemuck::must_cast(steps);
        std::array::from_fn(|step| halves[step % 8][step / 8])
    }

    /// Each vector holds a row from each half of the block, so one
    /// transpose moves both halves, a 128-bit lane each.
    #[inline]
    fn transpose_words(self, rows: [&[i16; 8]; TRANSPOSE_BLOCK]) -> [[i16; TRANSPOSE_BLOCK]; 8] {
        bytemuck::must_cast(transpose_lanes(std::array::from_fn(|row| {
            bytemuck::must_cast([*rows[row], *rows[row + 8]])
        })))
    }
}

/// Transposes the 16-bit pixels of each 128-bit lane of eight vectors, as
/// `wide::u16x8::transpose` does for one lane. `wide` has no interleaves
/// within 128-bit lanes, and its shuffles with constant indices don't fold
/// into them.
#[inline]
fn transpose_lanes(rows: [__m256i; 8]) -> [__m256i; 8] {
    // SAFETY: this module is only compiled where the target enables AVX2.
    unsafe {
        let pairs: [_; 8] = std::array::from_fn(|i| {
            let (x, y) = (rows[i & !1], rows[i | 1]);
            if i % 2 == 0 {
                _mm256_unpacklo_epi16(x, y)
            } else {
                _mm256_unpackhi_epi16(x, y)
            }
        });
        let quads: [_; 8] = std::array::from_fn(|i| {
            let first = i / 4 * 4 + i % 4 / 2;
            let (x, y) = (pairs[first], pairs[first + 2]);
            if i % 2 == 0 {
                _mm256_unpacklo_epi32(x, y)
            } else {
                _mm256_unpackhi_epi32(x, y)
            }
        });
        std::array::from_fn(|i| {
            let (x, y) = (quads[i / 2], quads[i / 2 + 4]);
            if i % 2 == 0 {
                _mm256_unpacklo_epi64(x, y)
            } else {
                _mm256_unpackhi_epi64(x, y)
            }
        })
    }
}
