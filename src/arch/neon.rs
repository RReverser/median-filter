//! 64-bit Arm with NEON, for byte popcounts, the window test in separate `x`
//! and `y` lanes, block bitmasks and `trn` transposes.

use std::arch::aarch64::{
    uint8x16_t, vandq_u8, vcnt_u8, vcreate_u8, vget_lane_u64, vgetq_lane_u64, vpaddq_u8,
    vreinterpret_u64_u8, vreinterpretq_u64_u8, vtrn1q_u8, vtrn1q_u16, vtrn1q_u32, vtrn1q_u64,
    vtrn2q_u8, vtrn2q_u16, vtrn2q_u32, vtrn2q_u64, vuzp1q_u8,
};

use bytemuck::Pod;
use wide::{i8x16, i16x8, i16x16, u16x32};

use super::Arch;
use crate::geometry::CircularRegion;
use crate::omnigram::CoordBlock;
use crate::pivot::TRANSPOSE_BLOCK;

/// 64-bit Arm with NEON.
#[derive(Clone, Copy, Default)]
pub struct Neon;

impl Arch for Neon {
    /// The largest coordinate difference whose square, twice, fits 16 bits.
    const MAX_COORD_DIFF: Option<usize> = Some((u16::MAX as usize / 2).isqrt());

    /// One `cnt`, which LLVM doesn't form from the shifts and masks of the
    /// plain code, and which `wide` has no method for.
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
    /// The default, through `square_pairs`, would work, but takes half again
    /// as many instructions per block: it splits each lane's bytes apart
    /// with masks and shifts after loading them together.
    ///
    /// This is plain code too, which LLVM compiles to those instructions:
    /// the loop over interleaved pairs vectorizes to two-way loads, `max -
    /// min` of bytes is LLVM's pattern for a byte absolute difference, and
    /// squares of widened bytes summed in 16 bits are its pattern for
    /// widening multiplies, here signed, as blocks store coordinates (see
    /// `CoordBlock`): the difference wraps to the distance as an unsigned
    /// byte. Rust's `abs_diff` is neither absolute-difference pattern, and
    /// LLVM widens before taking it.
    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the threshold fits 15 bits"
    )]
    fn inside(self, block: &CoordBlock, region: CircularRegion<'_>) -> [u16x32; 2] {
        let [x, y] = CoordBlock::signed(region.center);
        let threshold = region.kernel.threshold as u16;
        let diff = |a: i8, b: i8| u16::from(a.max(b).wrapping_sub(a.min(b)).cast_unsigned());
        let mut flags = [0; CoordBlock::LEN];
        for (flag, &[item_x, item_y]) in flags.iter_mut().zip(block.items()) {
            let (dx, dy) = (diff(item_x, x), diff(item_y, y));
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
        // Each lane's low byte, then its high one: unzipping the even bytes
        // of two vectors narrows their lanes.
        let vectors: [uint8x16_t; 8] = bytemuck::must_cast(flags);
        let mut weights: uint8x16_t =
            bytemuck::must_cast::<[u8; 16], _>(std::array::from_fn(|i| 1 << (i % 8)));
        // SAFETY: this module is only compiled where the target enables NEON.
        unsafe {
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
            let bytes: [uint8x16_t; 4] = std::array::from_fn(|pair| {
                vandq_u8(vuzp1q_u8(vectors[2 * pair], vectors[2 * pair + 1]), weights)
            });
            let halves: [uint8x16_t; 2] =
                std::array::from_fn(|half| vpaddq_u8(bytes[2 * half], bytes[2 * half + 1]));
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
    fn transpose_bytes(self, rows: [i8x16; TRANSPOSE_BLOCK]) -> [i8x16; 16] {
        bytemuck::must_cast(transpose_trn::<16>(bytemuck::must_cast(rows)))
    }

    /// Each half of the rows on its own.
    #[inline]
    fn transpose_words(self, rows: [i16x8; TRANSPOSE_BLOCK]) -> [i16x16; 8] {
        let halves: [[uint8x16_t; 8]; 2] = bytemuck::must_cast(rows);
        let [upper, lower]: [[i16x8; 8]; 2] = bytemuck::must_cast(halves.map(transpose_trn::<8>));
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
            match unit {
                1 => trn(a, b, if first { vtrn1q_u8 } else { vtrn2q_u8 }),
                2 => trn(a, b, if first { vtrn1q_u16 } else { vtrn2q_u16 }),
                4 => trn(a, b, if first { vtrn1q_u32 } else { vtrn2q_u32 }),
                8 => trn(a, b, if first { vtrn1q_u64 } else { vtrn2q_u64 }),
                _ => unreachable!("vectors hold 16 bytes"),
            }
        });
        distance *= 2;
    }
    rows
}

/// `a` and `b` transposed by `trn`, a `trn1` or `trn2` of the units of `T`.
#[inline]
fn trn<T: Pod>(a: uint8x16_t, b: uint8x16_t, trn: unsafe fn(T, T) -> T) -> uint8x16_t {
    // SAFETY: this module is only compiled where the target enables NEON.
    bytemuck::must_cast(unsafe { trn(bytemuck::must_cast(a), bytemuck::must_cast(b)) })
}
