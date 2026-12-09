//! x86-64 with AVX-512 VBMI, for permutes of bytes across two vectors.

use wide::{ShuffleExt, i8x16, i8x64, i16x8, i16x16, i16x32, u8x64, u16x32};

use super::Arch;
use super::avx512::{Avx512, permute_indices};
use crate::geometry::CircularRegion;
use crate::omnigram::CoordBlock;
use crate::pivot::TRANSPOSE_BLOCK;

/// x86-64 with AVX-512 VBMI, and so with AVX-512BW.
#[derive(Clone, Copy, Default)]
pub struct Avx512Vbmi;

impl Arch for Avx512Vbmi {
    const MASKED_COUNTS: bool = Avx512::MASKED_COUNTS;
    const MIN_WIDE_RADIUS: Option<usize> = Avx512::MIN_WIDE_RADIUS;

    #[inline]
    fn square_pairs(self, diff: u8x64) -> u16x32 {
        Avx512.square_pairs(diff)
    }

    #[inline]
    fn byte_count_changes<const K: usize>(
        self,
        value: &[i8; 64],
        spans: [(&[i8; 64], &[i8; 64]); K],
    ) -> i8x64 {
        Avx512.byte_count_changes(value, spans)
    }

    #[inline]
    fn word_count_changes<const K: usize>(
        self,
        value: [i16; 32],
        spans: [([i16; 32], [i16; 32]); K],
    ) -> i16x32 {
        Avx512.word_count_changes(value, spans)
    }

    #[inline]
    fn inside(self, block: &CoordBlock, region: CircularRegion<'_>) -> [u16x32; 2] {
        Avx512.inside(block, region)
    }

    #[inline]
    fn bitmask(self, flags: [u16x32; 2]) -> u64 {
        Avx512.bitmask(flags)
    }

    #[inline]
    fn counts_to_positions(self, entries: &mut [u16]) {
        Avx512.counts_to_positions(entries);
    }

    /// `wide`'s two-vector permutes move the block in two stages, as for
    /// 16-bit pixels with AVX-512BW; see `permute_indices`.
    #[inline]
    fn transpose_bytes(self, rows: [i8x16; TRANSPOSE_BLOCK]) -> [i8x16; 16] {
        const fn narrow(indices: [u16; 64]) -> u8x64 {
            let mut bytes = [0; 64];
            let mut i = 0;
            while i < 64 {
                #[expect(clippy::cast_possible_truncation, reason = "below 128")]
                {
                    bytes[i] = indices[i] as u8;
                }
                i += 1;
            }
            u8x64::new(bytes)
        }
        const INDICES: [[u8x64; 2]; 2] = [
            [narrow(permute_indices(0, 0)), narrow(permute_indices(0, 1))],
            [narrow(permute_indices(1, 0)), narrow(permute_indices(1, 1))],
        ];
        let rows: [u8x64; 4] = bytemuck::must_cast(rows);
        let halves: [u8x64; 4] =
            std::array::from_fn(|i| [rows[i & !1], rows[i | 1]].shuffle(INDICES[0][i % 2]));
        let steps: [u8x64; 4] =
            std::array::from_fn(|i| [halves[i / 2], halves[i / 2 + 2]].shuffle(INDICES[1][i % 2]));
        bytemuck::must_cast(steps)
    }

    #[inline]
    fn transpose_words(self, rows: [i16x8; TRANSPOSE_BLOCK]) -> [i16x16; 8] {
        Avx512.transpose_words(rows)
    }
}
