//! x86-64 with AVX2, for 256-bit `pmaddubsw` and interleaves within
//! 128-bit lanes.

use std::arch::x86_64::{__m256i, _mm256_maddubs_epi16};

use wide::{i8x16, i8x32, i16x16, u8x64, u16x32, u64x4};

use super::Arch;
use crate::pivot::TRANSPOSE_BLOCK;

/// x86-64 with AVX2.
#[derive(Clone, Copy, Default)]
pub struct Avx2;

impl Arch for Avx2 {
    /// `pmaddubsw`, as for SSSE3, twice as wide.
    #[inline]
    fn square_pairs(self, diff: u8x64) -> u16x32 {
        let halves: [__m256i; 2] = bytemuck::must_cast(diff);
        // SAFETY: this module is only compiled where the target enables AVX2.
        let sums = halves.map(|diff| unsafe { _mm256_maddubs_epi16(diff, diff) });
        bytemuck::must_cast(sums)
    }

    /// Each vector holds a row from each half of the block, a 128-bit lane
    /// each. Interleaving bytes, then pairs and quads of them, leaves each
    /// lane with eight rows of two steps, 64 bits a step, and one permute per
    /// vector brings the two lanes' halves of each step together: two whole
    /// steps per vector, in order. The interleave of 64-bit units that ends
    /// a full transpose would only part what the permute joins.
    #[inline]
    fn transpose_bytes(self, rows: [&[i8; 16]; TRANSPOSE_BLOCK]) -> [i8x16; 16] {
        let pairs = interleave::<1>(join_halves(rows), |k| (2 * k, 2 * k + 1));
        // The low halves' interleaves first, then the high ones'; only
        // renames registers.
        let pairs = std::array::from_fn(|i| pairs[i % 4 * 2 + i / 4]);
        let steps: [u64x4; 8] = bytemuck::must_cast(interleave_units(pairs));
        bytemuck::must_cast(steps.map(|steps| steps.shuffle(u64x4::new([0, 2, 1, 3]))))
    }

    /// Each vector holds a row from each half of the block, so one
    /// transpose moves both halves, a 128-bit lane each.
    #[inline]
    fn transpose_words(self, rows: [&[i16; 8]; TRANSPOSE_BLOCK]) -> [i16x16; 8] {
        let rows = join_halves(rows.map(bytemuck::must_cast_ref));
        bytemuck::must_cast(transpose_lanes(rows))
    }
}

/// Each row of the block's upper half with the row 8 below it, in the
/// upper 128-bit lane.
// Each vector is cast from its own two rows, because LLVM then loads both
// straight into it. It copies rows that are already in an array of vectors
// through the stack instead.
#[inline]
fn join_halves(rows: [&[i8; 16]; TRANSPOSE_BLOCK]) -> [i8x32; 8] {
    std::array::from_fn(|row| bytemuck::must_cast([*rows[row], *rows[row + 8]]))
}

/// The interleaves of 16- and 32-bit units that start `transpose_lanes`, of
/// which vector `2 * j` is then the low 64-bit units of vectors `j` and
/// `j + 4` of these interleaved, and vector `2 * j + 1` their high ones.
#[inline]
fn interleave_units(rows: [i8x32; 8]) -> [i8x32; 8] {
    let pairs = interleave::<2>(rows, |k| (2 * k, 2 * k + 1));
    interleave::<4>(pairs, |k| (k / 2 * 4 + k % 2, k / 2 * 4 + k % 2 + 2))
}

/// Transposes the 16-bit pixels of each 128-bit lane of eight vectors, as
/// `wide::u16x8::transpose` does for one lane.
#[inline]
fn transpose_lanes(rows: [i8x32; 8]) -> [i8x32; 8] {
    interleave::<8>(interleave_units(rows), |k| (k, k + 4))
}

/// Interleaves the `UNIT`-byte units of each 128-bit lane of the vectors
/// `pair(k)`, for `k` from 0 to 3: vector `2 * k` of the result from the
/// lanes' low halves, and `2 * k + 1` from their high ones.
//
// `wide`'s own 256-bit interleaves work on the halves of whole vectors,
// which is a different shuffle. Here each vector's units are spread out with
// zeros between them, and `|` puts the other vector's units there, because
// LLVM turns the whole expression into a single `vpunpck`.
#[inline]
fn interleave<const UNIT: usize>(
    rows: [i8x32; 8],
    pair: impl Fn(usize) -> (usize, usize),
) -> [i8x32; 8] {
    std::array::from_fn(|i| {
        let (x, y) = pair(i / 2);
        let [even, odd] = const {
            [
                [spread::<UNIT>(0, 0), spread::<UNIT>(0, 1)],
                [spread::<UNIT>(8, 0), spread::<UNIT>(8, 1)],
            ]
        }[i % 2];
        rows[x].swizzle_half(even) | rows[y].swizzle_half(odd)
    })
}

/// Indices for `swizzle_half` that move the eight bytes from `start` of each
/// 128-bit lane to every other unit of `UNIT` bytes, from unit `first` on,
/// and zero the units between them.
#[expect(clippy::cast_possible_truncation, reason = "indices are below 16")]
const fn spread<const UNIT: usize>(start: usize, first: usize) -> i8x32 {
    // Negative indices give zeros.
    let mut indices = [-1; 32];
    let mut i = 0;
    while i < 8 {
        let to = (i / UNIT * 2 + first) * UNIT + i % UNIT;
        let from = (start + i) as i8;
        indices[to] = from;
        indices[to + 16] = from;
        i += 1;
    }
    i8x32::new(indices)
}
