//! x86-64 with AVX-512BW, for 512-bit `pmaddubsw`, masks out of 16-bit
//! lanes and permutes of 16-bit pixels across two vectors.

use std::arch::asm;
use std::arch::x86_64::{
    __m512i, _mm512_cmplt_epi8_mask, _mm512_maddubs_epi16, _mm512_mask_add_epi8,
    _mm512_mask_sub_epi8, _mm512_setzero_si512,
};

use wide::{ShuffleExt, i8x16, i8x64, i16x8, i16x16, u8x64, u16x32};

use super::Arch;
use super::avx2::Avx2;
use crate::pivot::TRANSPOSE_BLOCK;
use crate::tile::SortPosition;

/// x86-64 with AVX-512BW, and so with AVX2.
#[derive(Clone, Copy, Default)]
pub struct Avx512;

impl Arch for Avx512 {
    const WIDE_BYTE_COUNTS: bool = true;

    /// `pmaddubsw`, as for SSSE3, four times as wide.
    #[inline]
    fn square_pairs(self, diff: u8x64) -> u16x32 {
        let diff = diff.into();
        // SAFETY: this module is only compiled where the target enables
        // AVX-512BW.
        unsafe { _mm512_maddubs_epi16(diff, diff) }.into()
    }

    /// Each comparison's mask adds or takes one from the changes of the
    /// columns it selects, in one masked instruction. `wide` has no masked
    /// operations: its comparisons give vectors, which AVX-512 makes from
    /// mask registers with a `vpmovm2b` each.
    ///
    /// Written with intrinsics, a masked add of ones is still a `select`
    /// between `change + 1` and `change` to LLVM, which rewrites it as
    /// subtracting the sign-extended mask, back in that same form. Passed
    /// through an empty `asm!`, the ones could be any vector to LLVM, and the
    /// adds stay masked.
    #[inline]
    fn byte_count_changes<const K: usize>(
        self,
        value: &[i8; 64],
        spans: [(&[i8; 64], &[i8; 64]); K],
    ) -> i8x64 {
        let mut one: __m512i = bytemuck::must_cast(i8x64::splat(1));
        // SAFETY: an empty template, which only passes `one` through.
        unsafe {
            asm!("/* {0} */", inout(zmm_reg) one, options(pure, nomem, nostack, preserves_flags));
        };
        let value: __m512i = bytemuck::must_cast(*value);
        // SAFETY: this module is only compiled where the target enables
        // AVX-512BW.
        let lower = |pixels: &[i8; 64]| unsafe {
            _mm512_cmplt_epi8_mask(bytemuck::must_cast(*pixels), value)
        };
        let change = spans.iter().fold(
            // SAFETY: as above.
            unsafe { _mm512_setzero_si512() },
            |change, (leaving, entering)| unsafe {
                let change = _mm512_mask_add_epi8(change, lower(entering), change, one);
                _mm512_mask_sub_epi8(change, lower(leaving), change, one)
            },
        );
        bytemuck::must_cast(change)
    }

    /// AVX-512BW moves a mask out of 16-bit lanes directly.
    #[inline]
    fn bitmask(self, flags: [u16x32; 2]) -> u64 {
        let [low, high] = flags.map(|flags| u64::from(flags.to_bitmask()));
        low | high << 32
    }

    /// 32 entries at a time, as `vpermt2w` carries sums across all four
    /// 128-bit lanes in one instruction a step.
    #[inline]
    fn counts_to_positions(self, entries: &mut [SortPosition]) {
        crate::sort::counts_to_positions::<u16x32, 32>(entries);
    }

    /// Byte permutes take AVX-512 VBMI, without which AVX2's interleaves do.
    #[inline]
    fn transpose_bytes(self, rows: [i8x16; TRANSPOSE_BLOCK]) -> [i8x16; 16] {
        Avx2.transpose_bytes(rows)
    }

    /// `wide`'s two-vector permutes move the block in two stages; see
    /// `permute_indices`.
    #[inline]
    fn transpose_words(self, rows: [i16x8; TRANSPOSE_BLOCK]) -> [i16x16; 8] {
        const INDICES: [[u16x32; 2]; 2] = [
            [
                u16x32::new(permute_indices(0, 0)),
                u16x32::new(permute_indices(0, 1)),
            ],
            [
                u16x32::new(permute_indices(1, 0)),
                u16x32::new(permute_indices(1, 1)),
            ],
        ];
        let rows: [u16x32; 4] = bytemuck::must_cast(rows);
        let halves: [u16x32; 4] =
            std::array::from_fn(|i| [rows[i & !1], rows[i | 1]].shuffle(INDICES[0][i % 2]));
        let steps: [u16x32; 4] =
            std::array::from_fn(|i| [halves[i / 2], halves[i / 2 + 2]].shuffle(INDICES[1][i % 2]));
        bytemuck::must_cast(steps)
    }
}

/// Indices of one of two stages of permutes that transpose 16 rows held
/// four to a vector of `LANES` pixels, each row a quarter of the vector's
/// steps, into the vector's steps of 16 rows each.
///
/// The first stage takes two vectors of four rows each into eight rows of
/// half the steps, the first or second `half`, step after step. The second
/// takes two such vectors, of the upper and lower eight rows, into all 16
/// rows of a quarter of the steps, the first or second `half` of theirs.
pub const fn permute_indices<const LANES: usize>(stage: usize, half: usize) -> [u16; LANES] {
    let steps = LANES / 4;
    let mut indices = [0; LANES];
    let mut lane = 0;
    while lane < LANES {
        let index = if stage == 0 {
            let (step, row) = (half * steps / 2 + lane / 8, lane % 8);
            row / 4 * LANES + row % 4 * steps + step
        } else {
            let (step, row) = (half * steps / 4 + lane / 16, lane % 16);
            row / 8 * LANES + step * 8 + row % 8
        };
        #[expect(clippy::cast_possible_truncation, reason = "indices are below 128")]
        {
            indices[lane] = index as u16;
        }
        lane += 1;
    }
    indices
}
