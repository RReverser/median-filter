//! x86-64 with AVX2, for 256-bit `pmaddubsw` and interleaves within
//! 128-bit lanes.

use std::arch::x86_64::{
    __m128i, __m256i, _mm256_maddubs_epi16, _mm256_set_m128i, _mm256_unpackhi_epi8,
    _mm256_unpackhi_epi16, _mm256_unpackhi_epi32, _mm256_unpackhi_epi64, _mm256_unpacklo_epi8,
    _mm256_unpacklo_epi16, _mm256_unpacklo_epi32, _mm256_unpacklo_epi64,
};

use wide::{i8x16, i16x8, i16x16, u8x64, u16x32, u64x4};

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
    /// each. Interleaving bytes, then pairs and quads of them, leaves each
    /// lane with eight rows of two steps, 64 bits a step, and one permute per
    /// vector brings the two lanes' halves of each step together: two whole
    /// steps per vector, in order. The interleave of 64-bit units that ends
    /// a full transpose would only part what the permute joins.
    #[inline]
    fn transpose_bytes(self, rows: [i8x16; TRANSPOSE_BLOCK]) -> [i8x16; 16] {
        let rows = join_halves(rows.map(Into::into));
        // SAFETY: this module is only compiled where the target enables AVX2.
        let pairs = std::array::from_fn(|i| unsafe {
            let (x, y) = (rows[i % 4 * 2], rows[i % 4 * 2 + 1]);
            if i < 4 {
                _mm256_unpacklo_epi8(x, y)
            } else {
                _mm256_unpackhi_epi8(x, y)
            }
        });
        let steps = interleave_units(pairs)
            .map(|steps| bytemuck::must_cast::<_, u64x4>(steps).shuffle(u64x4::new([0, 2, 1, 3])));
        bytemuck::must_cast(steps)
    }

    /// Each vector holds a row from each half of the block, so one
    /// transpose moves both halves, a 128-bit lane each.
    #[inline]
    fn transpose_words(self, rows: [i16x8; TRANSPOSE_BLOCK]) -> [i16x16; 8] {
        bytemuck::must_cast(transpose_lanes(join_halves(rows.map(Into::into))))
    }
}

/// Each row of the block's upper half with the row 8 below it, in the
/// upper 128-bit lane. `wide` joins halves only by casting, which LLVM
/// does through memory, where this is one `vinserti128` of each row as it
/// is loaded.
#[inline]
fn join_halves(rows: [__m128i; TRANSPOSE_BLOCK]) -> [__m256i; 8] {
    // SAFETY: this module is only compiled where the target enables AVX2.
    std::array::from_fn(|row| unsafe { _mm256_set_m128i(rows[row + 8], rows[row]) })
}

/// The interleaves of 16- and 32-bit units that start `transpose_lanes`, of
/// which vector `2 * j` is then the low 64-bit units of vectors `j` and
/// `j + 4` of these interleaved, and vector `2 * j + 1` their high ones.
#[inline]
fn interleave_units(rows: [__m256i; 8]) -> [__m256i; 8] {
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
        std::array::from_fn(|i| {
            let first = i / 4 * 4 + i % 4 / 2;
            let (x, y) = (pairs[first], pairs[first + 2]);
            if i % 2 == 0 {
                _mm256_unpacklo_epi32(x, y)
            } else {
                _mm256_unpackhi_epi32(x, y)
            }
        })
    }
}

/// Transposes the 16-bit pixels of each 128-bit lane of eight vectors, as
/// `wide::u16x8::transpose` does for one lane.
///
/// The interleaves are called by name. `wide`'s 256-bit interleaves
/// interleave the halves of whole vectors, a different shuffle, and it has
/// none of bytes or 16-bit units. Its two-vector shuffles with constant
/// indices fold only in part, through the byte shuffles and blends it
/// builds them from. And written as `wide`'s 128-bit interleaves of each
/// lane, which do fold into one instruction each, they stay 128-bit: LLVM
/// doesn't join the two lanes' instructions into one.
#[inline]
fn transpose_lanes(rows: [__m256i; 8]) -> [__m256i; 8] {
    let quads = interleave_units(rows);
    // SAFETY: this module is only compiled where the target enables AVX2.
    std::array::from_fn(|i| unsafe {
        let (x, y) = (quads[i / 2], quads[i / 2 + 4]);
        if i % 2 == 0 {
            _mm256_unpacklo_epi64(x, y)
        } else {
            _mm256_unpackhi_epi64(x, y)
        }
    })
}
