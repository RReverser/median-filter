//! x86-64 with AVX-512 VBMI, for permutes of bytes across two vectors.

use wide::{ShuffleExt, u8x64, u16x32};

use super::Arch;
use super::avx512::{Avx512, permute_indices};
use crate::pivot::TRANSPOSE_BLOCK;

/// x86-64 with AVX-512 VBMI, and so with AVX-512BW.
#[derive(Clone, Copy, Default)]
pub struct Avx512Vbmi;

impl Arch for Avx512Vbmi {
    #[inline]
    fn square_pairs(self, diff: u8x64) -> u16x32 {
        Avx512.square_pairs(diff)
    }

    #[inline]
    fn bitmask(self, flags: [u16x32; 2]) -> u64 {
        Avx512.bitmask(flags)
    }

    /// `wide`'s two-vector permutes move the block in two stages, as for
    /// 16-bit pixels with AVX-512BW; see `permute_indices`.
    #[inline]
    fn transpose_bytes(self, rows: [&[i8; 16]; TRANSPOSE_BLOCK]) -> [[i8; TRANSPOSE_BLOCK]; 16] {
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
        let rows: [u8x64; 4] = std::array::from_fn(|i| {
            bytemuck::must_cast([
                *rows[4 * i],
                *rows[4 * i + 1],
                *rows[4 * i + 2],
                *rows[4 * i + 3],
            ])
        });
        let halves: [u8x64; 4] =
            std::array::from_fn(|i| [rows[i & !1], rows[i | 1]].shuffle(INDICES[0][i % 2]));
        let steps: [u8x64; 4] =
            std::array::from_fn(|i| [halves[i / 2], halves[i / 2 + 2]].shuffle(INDICES[1][i % 2]));
        bytemuck::must_cast(steps)
    }

    #[inline]
    fn transpose_words(self, rows: [&[i16; 8]; TRANSPOSE_BLOCK]) -> [[i16; TRANSPOSE_BLOCK]; 8] {
        Avx512.transpose_words(rows)
    }
}
