//! 64-bit Arm with NEON, for byte popcounts, the window test in separate `x`
//! and `y` lanes, block bitmasks and `trn` transposes.

use std::arch::aarch64::{
    uint8x16_t, uint16x8_t, vandq_u8, vcnt_u8, vcreate_u8, vget_lane_u64, vgetq_lane_u64, vld1q_u8,
    vpaddq_u8, vreinterpret_u64_u8, vreinterpretq_u8_u16, vreinterpretq_u8_u32,
    vreinterpretq_u8_u64, vreinterpretq_u16_u8, vreinterpretq_u32_u8, vreinterpretq_u64_u8,
    vtrn1q_u8, vtrn1q_u16, vtrn1q_u32, vtrn1q_u64, vtrn2q_u8, vtrn2q_u16, vtrn2q_u32, vtrn2q_u64,
    vuzp1q_u8,
};

use wide::u16x32;

use super::Arch;
use crate::geometry::{CircularRegion, TileCoord, Vec2};
use crate::omnigram::CoordBlock;
use crate::pivot::TRANSPOSE_BLOCK;

/// 64-bit Arm with NEON.
#[derive(Clone, Copy, Default)]
pub struct Neon;

impl Arch for Neon {
    /// The largest coordinate difference whose square, twice, fits 16 bits.
    const MAX_COORD_DIFF: Option<usize> = Some((u16::MAX as usize / 2).isqrt());

    /// One `cnt`, which LLVM doesn't form from the shifts and masks of the
    /// plain code.
    #[inline]
    fn byte_popcounts(self, mask: u64) -> u64 {
        // SAFETY: this module is only compiled where the target enables NEON.
        unsafe { vget_lane_u64::<0>(vreinterpret_u64_u8(vcnt_u8(vcreate_u8(mask)))) }
    }

    /// NEON loads the coordinates apart, as `x`s and `y`s, so each item's
    /// squared distance is a widening multiply and a multiply-accumulate into
    /// one lane, rather than adjacent bytes squared and then added in pairs.
    /// It compares unsigned 16-bit lanes directly, so the squares need
    /// neither the clamp nor the signed compare of the plain code. The sum
    /// fits 16 bits because tiles keep every difference within
    /// `MAX_COORD_DIFF`.
    ///
    /// Plain code gets all of that from LLVM: the loop over interleaved
    /// pairs vectorizes to two-way loads, `max - min` of bytes is LLVM's
    /// pattern for a byte absolute difference, and squares of widened bytes
    /// summed in 16 bits are its pattern for widening multiplies. Rust's
    /// `abs_diff` is neither absolute-difference pattern, and LLVM widens
    /// before taking it.
    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the threshold fits 15 bits"
    )]
    fn inside(self, block: &CoordBlock, region: CircularRegion<'_>) -> [u16x32; 2] {
        let [x, y] = region.center.0.0;
        let threshold = region.kernel.threshold as u16;
        let mut flags = [0; CoordBlock::LEN];
        for (flag, &TileCoord(Vec2([item_x, item_y]))) in flags.iter_mut().zip(&block.0) {
            let dx = u16::from(item_x.max(x) - item_x.min(x));
            let dy = u16::from(item_y.max(y) - item_y.min(y));
            *flag = if dx * dx + dy * dy <= threshold {
                u16::MAX
            } else {
                0
            };
        }
        bytemuck::must_cast(flags)
    }

    /// NEON has no movemask. Narrowing pairs of vectors to bytes and
    /// weighting each byte by its bit, three rounds of pairwise adds sum
    /// eight bytes into each of the mask's bytes; `to_bitmask` instead sums
    /// each eight lanes across a register and merges the results.
    #[inline]
    fn bitmask(self, flags: [u16x32; 2]) -> u64 {
        let vectors: [uint16x8_t; 8] = bytemuck::must_cast(flags);
        let weights = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        // SAFETY: this module is only compiled where the target enables NEON.
        unsafe {
            let mut weights = vld1q_u8(weights.as_ptr());
            // Hidden from LLVM, which otherwise sees that the weighted bytes
            // have no bits in common and splits each pairwise add into two
            // unzips and an OR. An empty, pure `asm!` hides the value
            // without touching memory, so the weights stay in a register
            // across blocks, where `black_box` would store and reload them,
            // and everything else, every block.
            std::arch::asm!(
                "/* {weights:v} */",
                weights = inout(vreg) weights,
                options(pure, nomem, nostack, preserves_flags),
            );
            let bytes = |pair: usize| {
                let [first, second] = [vectors[2 * pair], vectors[2 * pair + 1]];
                let bytes = vuzp1q_u8(vreinterpretq_u8_u16(first), vreinterpretq_u8_u16(second));
                vandq_u8(bytes, weights)
            };
            let halves = [vpaddq_u8(bytes(0), bytes(1)), vpaddq_u8(bytes(2), bytes(3))];
            let quarters = vpaddq_u8(halves[0], halves[1]);
            let mut eighths = vpaddq_u8(quarters, quarters);
            // Hidden from LLVM like the weights: it otherwise turns this
            // pairwise add, of which only the low half is used, into a
            // narrowing, an unzip and an add.
            std::arch::asm!(
                "/* {eighths:v} */",
                eighths = inout(vreg) eighths,
                options(pure, nomem, nostack, preserves_flags),
            );
            vgetq_lane_u64::<0>(vreinterpretq_u64_u8(eighths))
        }
    }

    #[inline]
    fn transpose_bytes(self, rows: [&[i8; 16]; TRANSPOSE_BLOCK]) -> [[i8; TRANSPOSE_BLOCK]; 16] {
        bytemuck::must_cast(transpose_trn::<16>(std::array::from_fn(|row| {
            bytemuck::must_cast(*rows[row])
        })))
    }

    /// Each half of the rows on its own.
    #[inline]
    fn transpose_words(self, rows: [&[i16; 8]; TRANSPOSE_BLOCK]) -> [[i16; TRANSPOSE_BLOCK]; 8] {
        let half = |half: usize| -> [[i16; 8]; 8] {
            bytemuck::must_cast(transpose_trn::<8>(std::array::from_fn(|row| {
                bytemuck::must_cast(*rows[half * 8 + row])
            })))
        };
        let (upper, lower) = (half(0), half(1));
        std::array::from_fn(|step| bytemuck::must_cast([upper[step], lower[step]]))
    }
}

/// Transposes `N` vectors of `N` pixels each, 16 bytes or 8 16-bit ones,
/// by transposing 2x2 blocks of ever wider units, as NEON's `trn`
/// instructions do. `wide`'s interleaves and transposes reach NEON through
/// halves of vectors, which take extra instructions to put back together,
/// and plain code doesn't form these shuffles.
#[inline]
fn transpose_trn<const N: usize>(rows: [uint8x16_t; N]) -> [uint8x16_t; N] {
    let mut rows = rows;
    // Each stage pairs vectors `distance` apart, in units of as many bytes
    // as a pixel times `distance`.
    let mut distance = 1;
    while distance < N {
        let unit = 16 / N * distance;
        rows = std::array::from_fn(|i| {
            let (a, b) = (rows[i & !distance], rows[i | distance]);
            let first = i & distance == 0;
            // SAFETY: this module is only compiled where the target enables
            // NEON.
            unsafe {
                match (unit, first) {
                    (1, true) => vtrn1q_u8(a, b),
                    (1, false) => vtrn2q_u8(a, b),
                    (2, true) => vreinterpretq_u8_u16(vtrn1q_u16(
                        vreinterpretq_u16_u8(a),
                        vreinterpretq_u16_u8(b),
                    )),
                    (2, false) => vreinterpretq_u8_u16(vtrn2q_u16(
                        vreinterpretq_u16_u8(a),
                        vreinterpretq_u16_u8(b),
                    )),
                    (4, true) => vreinterpretq_u8_u32(vtrn1q_u32(
                        vreinterpretq_u32_u8(a),
                        vreinterpretq_u32_u8(b),
                    )),
                    (4, false) => vreinterpretq_u8_u32(vtrn2q_u32(
                        vreinterpretq_u32_u8(a),
                        vreinterpretq_u32_u8(b),
                    )),
                    (8, true) => vreinterpretq_u8_u64(vtrn1q_u64(
                        vreinterpretq_u64_u8(a),
                        vreinterpretq_u64_u8(b),
                    )),
                    (8, false) => vreinterpretq_u8_u64(vtrn2q_u64(
                        vreinterpretq_u64_u8(a),
                        vreinterpretq_u64_u8(b),
                    )),
                    _ => unreachable!("vectors hold 16 bytes"),
                }
            }
        });
        distance *= 2;
    }
    rows
}
