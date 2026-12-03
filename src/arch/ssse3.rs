//! x86-64 with SSSE3, for `pmaddubsw`.

use std::arch::x86_64::_mm_maddubs_epi16;

use wide::{u8x64, u16x32};

use super::Arch;

/// x86-64 with SSSE3.
#[derive(Clone, Copy, Default)]
pub struct Ssse3;

impl Arch for Ssse3 {
    /// `pmaddubsw` multiplies unsigned by signed bytes and adds adjacent
    /// products, which is exactly this for bytes that are valid either way.
    /// It has to be called by name: `wide` has no multiply-add of bytes, and
    /// LLVM only forms it from plain code that
    /// multiplies a zero- by a sign-extended byte of each even and each odd
    /// byte and saturates their sum to 16 bits, and every way of writing
    /// that here either lets it prove the signed byte non-negative (the
    /// clamp does) and fold the extension away, or gets widened to 32 bits
    /// first and lowered to `pmaddwd` at three to five times the cost.
    #[inline]
    fn square_pairs(self, diff: u8x64) -> u16x32 {
        let quarters: [wide::u8x16; 4] = bytemuck::must_cast(diff);
        // SAFETY: this module is only compiled where the target enables SSSE3.
        let sums = quarters.map(|diff| -> wide::u16x8 {
            unsafe { _mm_maddubs_epi16(diff.into(), diff.into()) }.into()
        });
        bytemuck::must_cast(sums)
    }
}
