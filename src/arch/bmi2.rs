//! x86-64 with BMI2, for `pdep`, where the processor runs it fast.

use std::arch::x86_64::{__cpuid, _pdep_u64};

use wide::{i8x16, i8x64, i16x8, i16x16, i16x32, u8x64, u16x32};

use super::Arch;
use crate::geometry::{CircularRegion, TileCoord};
use crate::omnigram::{CoordBlock, OmnigramItem};
use crate::pivot::TRANSPOSE_BLOCK;

/// `A` on a processor that runs `pdep` in hardware.
#[derive(Clone, Copy, Default)]
pub struct FastPdep<A>(A);

impl<A: Arch> FastPdep<A> {
    /// `arch` with a fast `pdep`, if this processor runs it in hardware
    /// rather than microcode.
    ///
    /// Microcode runs it on AMD's family 17h, which is Zen, Zen+ and Zen 2,
    /// and on Hygon's family 18h, Dhyana, which licenses Zen. AMD's later
    /// families and every other vendor's processors with BMI2 run it in
    /// hardware.
    pub fn detect(arch: A) -> Option<Self> {
        // Leaf 0 names the vendor in `ebx`, `edx` and `ecx`, in that order.
        let leaf = __cpuid(0);
        let vendor: [u8; 12] = bytemuck::must_cast([leaf.ebx, leaf.edx, leaf.ecx]);
        let microcoded = match &vendor {
            b"AuthenticAMD" => 0x17,
            b"HygonGenuine" => 0x18,
            _ => return Some(Self(arch)),
        };

        // Leaf 1 gives the family in `eax`: bits 8 to 11, plus bits 20 to 27
        // when bits 8 to 11 read 0xF, as on every AMD and Hygon processor
        // since family 0Fh.
        let signature = __cpuid(1).eax;
        let base = signature >> 8 & 0xF;
        let family = if base == 0xF {
            base + (signature >> 20 & 0xFF)
        } else {
            base
        };
        (family != microcoded).then_some(Self(arch))
    }
}

impl<A: Arch> Arch for FastPdep<A> {
    const MAX_COORD_DIFF: Option<usize> = A::MAX_COORD_DIFF;
    const MASKED_COUNTS: bool = A::MASKED_COUNTS;
    const MIN_WIDE_RADIUS: Option<usize> = A::MIN_WIDE_RADIUS;

    #[inline]
    fn byte_popcounts(self, mask: u64) -> u64 {
        self.0.byte_popcounts(mask)
    }

    /// One `pdep` deposits the `n`th lowest bit of a run at the mask's
    /// `n`th set bit.
    // LLVM doesn't form `pdep` from plain code, and `wide` has only vector
    // operations.
    #[inline]
    fn nth_set_bit(self, mask: u64, n: u16) -> u16 {
        debug_assert!((1..=mask.count_ones()).contains(&u32::from(n)));
        // SAFETY: this module is only compiled where the target enables BMI2.
        let bit = unsafe { _pdep_u64(1 << (n - 1), mask) };
        #[expect(
            clippy::cast_possible_truncation,
            reason = "a bit position is below 64"
        )]
        {
            bit.trailing_zeros() as u16
        }
    }

    #[inline]
    fn inside(self, block: &CoordBlock, region: CircularRegion<'_>) -> [u16x32; 2] {
        self.0.inside(block, region)
    }

    #[inline]
    fn square_pairs(self, diff: u8x64) -> u16x32 {
        self.0.square_pairs(diff)
    }

    #[inline]
    fn byte_count_changes<const K: usize>(
        self,
        value: &[i8; 64],
        spans: [(&[i8; 64], &[i8; 64]); K],
    ) -> i8x64 {
        self.0.byte_count_changes(value, spans)
    }

    #[inline]
    fn word_count_changes<const K: usize>(
        self,
        value: [i16; 32],
        spans: [([i16; 32], [i16; 32]); K],
    ) -> i16x32 {
        self.0.word_count_changes(value, spans)
    }

    #[inline]
    fn bitmask(self, flags: [u16x32; 2]) -> u64 {
        self.0.bitmask(flags)
    }

    #[inline]
    fn copy_coords(self, items: &[OmnigramItem; CoordBlock::LEN]) -> [TileCoord; CoordBlock::LEN] {
        self.0.copy_coords(items)
    }

    #[inline]
    fn counts_to_positions(self, entries: &mut [u16]) {
        self.0.counts_to_positions(entries);
    }

    #[inline]
    fn transpose_bytes(self, rows: [i8x16; TRANSPOSE_BLOCK]) -> [i8x16; 16] {
        self.0.transpose_bytes(rows)
    }

    #[inline]
    fn transpose_words(self, rows: [i16x8; TRANSPOSE_BLOCK]) -> [i16x16; 8] {
        self.0.transpose_words(rows)
    }

    #[inline]
    fn sum_lanes(self, lanes: i16x8) -> i16 {
        self.0.sum_lanes(lanes)
    }
}
