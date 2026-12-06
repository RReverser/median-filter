//! The code that differs by processor.
//!
//! [`Arch`] has a method for each step that some processor does better with
//! its own instructions than with what the compiler makes of plain code. Its
//! default methods are that plain code, and each module here implements it
//! for one set of target features, overriding the steps those features
//! speed up and calling the implementation for the features they imply for
//! the rest. [`Native`] is the one for the target's features.
//!
//! An implementation is a zero-sized token passed by value down to where its
//! methods are called, so that the filter is compiled once for each
//! implementation it may run with: the target's, and on x86-64 with BMI2,
//! that one with a fast `pdep` too, which takes asking the processor.

use wide::{i8x16, i8x64, i16x8, i16x16, i16x32, u8x64, u16x32};

use crate::geometry::{CircularRegion, TileCoord};
use crate::omnigram::{CoordBlock, OmnigramItem};
use crate::pivot::TRANSPOSE_BLOCK;
use crate::tile::SortPosition;

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod avx2;
#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
mod avx512;
#[cfg(all(target_arch = "x86_64", target_feature = "avx512vbmi"))]
mod avx512vbmi;
#[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
mod bmi2;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon;
#[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
mod relaxed_simd;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod simd128;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "ssse3",
    not(target_feature = "avx2")
))]
mod ssse3;

/// The implementation for the target's features.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512vbmi"))]
pub type Native = avx512vbmi::Avx512Vbmi;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512bw",
    not(target_feature = "avx512vbmi")
))]
pub type Native = avx512::Avx512;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    not(target_feature = "avx512bw")
))]
pub type Native = avx2::Avx2;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "ssse3",
    not(target_feature = "avx2")
))]
pub type Native = ssse3::Ssse3;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub type Native = neon::Neon;
#[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
pub type Native = relaxed_simd::RelaxedSimd;
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(target_feature = "relaxed-simd")
))]
pub type Native = simd128::Simd128;
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "ssse3"),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
pub type Native = Portable;

/// `Native` with a fast `pdep`, where the target has BMI2; elsewhere
/// `Native` itself, which `fast_pdep` never returns.
#[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
pub type NativeWithPdep = bmi2::FastPdep<Native>;
#[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
pub type NativeWithPdep = Native;

/// `Native` with a fast `pdep`, if this processor has one.
///
/// Zen 1 and 2 report BMI2, but run `pdep` in microcode for up to hundreds
/// of cycles, so the processor is asked once per filter.
#[inline]
#[cfg_attr(
    not(all(target_arch = "x86_64", target_feature = "bmi2")),
    expect(
        clippy::missing_const_for_fn,
        reason = "there is nothing to ask without BMI2"
    )
)]
pub fn fast_pdep() -> Option<NativeWithPdep> {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        bmi2::FastPdep::detect(Native::default())
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        None
    }
}

/// The plain code alone, which LLVM vectorizes as it can.
#[derive(Clone, Copy, Default)]
#[cfg_attr(
    any(
        all(target_arch = "x86_64", target_feature = "ssse3"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ),
    allow(dead_code, reason = "only tests use it where the target has SIMD")
)]
pub struct Portable;

impl Arch for Portable {}

/// Steps that take each processor's own instructions to do well, done
/// with plain code by default.
pub trait Arch: Copy + Default + Send + Sync + 'static {
    /// The largest difference between coordinates that `inside` handles, if
    /// it doesn't handle them all.
    const MAX_COORD_DIFF: Option<usize> = None;

    /// The set bits of each byte of `mask`, in that byte.
    ///
    /// LLVM's vectorizers count the bits of bytes loaded from memory, but
    /// the bytes of a word in a register reach them as shifts and
    /// truncations, which they vectorize as such before counting. `wide`
    /// has no byte popcount.
    #[inline]
    fn byte_popcounts(self, mask: u64) -> u64 {
        // The first steps of the parallel popcount ("Counting bits set, in
        // parallel", https://graphics.stanford.edu/~seander/bithacks.html#CountBitsSetParallel,
        // and Hacker's Delight, section 5-1), which adds up neighbouring
        // fields of bits, each step twice as wide, in place. A pair of bits
        // `ab` holds `2a + b`, so taking `a` away leaves `a + b`, the pair's
        // count. Masked sums of neighbouring pairs then give each nibble's
        // count, and of nibbles each byte's, which fits its low nibble, so
        // that one is added without masking first. The full popcount goes on
        // to sum the bytes, which these counts are wanted for apart.
        let pairs = mask - ((mask >> 1) & 0x5555_5555_5555_5555);
        let nibbles = (pairs & 0x3333_3333_3333_3333) + ((pairs >> 2) & 0x3333_3333_3333_3333);
        (nibbles + (nibbles >> 4)) & 0x0F0F_0F0F_0F0F_0F0F
    }

    /// Returns the bit position of the one-based `n`th set bit in `mask`.
    #[inline]
    fn nth_set_bit(self, mask: u64, n: u16) -> u16 {
        debug_assert!((1..=mask.count_ones()).contains(&u32::from(n)));
        broadword_select(mask, self.byte_popcounts(mask), n)
    }

    /// Per-item lane masks of the items of `block` inside the window.
    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "the threshold fits 15 bits"
    )]
    fn inside(self, block: &CoordBlock, region: CircularRegion<'_>) -> [u16x32; 2] {
        let center: i8x64 = bytemuck::must_cast(u16x32::splat(CoordBlock::lane(region.center)));
        // Compared as signed, as `threshold + 1 > distance`: one instruction,
        // where an unsigned `distance <= threshold` takes two without
        // AVX-512. Both fit 15 bits: a squared distance of clamped
        // differences is at most `2 * i8::MAX²`, and the threshold is below
        // `i8::MAX²` (see `MAX_RADIUS`).
        let above = i16x32::splat(region.kernel.threshold as i16 + 1);
        // The coordinates order as signed bytes (see `CoordBlock`). Of the
        // two saturating differences, the one that isn't negative is the
        // smaller as unsigned bytes, and is the distance clamped to
        // `i8::MAX`. Clamping keeps it a valid signed byte for the multiply,
        // and a clamped difference is outside every window (see
        // `MAX_RADIUS`).
        let inside = |coords: i8x64| -> u16x32 {
            let [ahead, behind]: [u8x64; 2] =
                bytemuck::must_cast([coords.saturating_sub(center), center.saturating_sub(coords)]);
            let diff = ahead.min(behind);
            let distance: i16x32 = bytemuck::must_cast(self.square_pairs(diff));
            bytemuck::must_cast(above.simd_gt(distance))
        };
        // Two calls rather than `array::map`, whose closure builds with
        // several codegen units, as by default, leave out of line, calling
        // it through a loop per half.
        let [first, second] = block.bytes();
        [inside(first), inside(second)]
    }

    /// Squares each byte of `diff` and adds the two of each item into its
    /// 16-bit lane. Every byte must be at most `i8::MAX`, so that the sum
    /// fits.
    #[inline]
    fn square_pairs(self, diff: u8x64) -> u16x32 {
        let pairs: u16x32 = bytemuck::must_cast(diff);
        let (x, y) = (pairs & u16x32::splat(0xFF), pairs >> 8);
        x * x + y * y
    }

    /// Packs per-item lane masks, all ones or all zeros, into a bitmask with
    /// bit `i` set for item `i`.
    ///
    /// Truncating the lanes to bytes first gives one byte mask per 32 items,
    /// as on AVX2, which has no movemask for 16-bit lanes: LLVM sees the
    /// lanes are all ones or all zeros and narrows them with a saturating
    /// pack, two vectors at once. `wide`'s `to_bitmask` for 16-bit lanes
    /// narrows each half on its own, which takes a cross-lane extract per 16
    /// items.
    #[inline]
    fn bitmask(self, flags: [u16x32; 2]) -> u64 {
        // Called twice rather than through `flags.map`, whose closure LLVM
        // keeps out of line, where it no longer sees the comparisons that
        // made the lanes and shifts each lane's low byte into place before
        // narrowing.
        #[inline]
        fn bits(flags: u16x32) -> u64 {
            let lanes = flags.to_array();
            #[expect(clippy::cast_possible_truncation, reason = "mask lanes")]
            let bytes = std::array::from_fn(|lane| lanes[lane] as i8);
            u64::from(wide::i8x32::new(bytes).to_bitmask())
        }
        let [first, second] = flags;
        bits(first) | bits(second) << 32
    }

    /// The coordinates of a block's items.
    #[inline]
    fn copy_coords(self, items: &[OmnigramItem; CoordBlock::LEN]) -> [TileCoord; CoordBlock::LEN] {
        items.map(|item| item.coord)
    }

    /// Whether count updates go through `byte_count_changes`, 64 columns at a
    /// time rather than 32 in half-width vectors, and `word_count_changes`.
    /// AVX-512 compares into mask registers, which only its masked adds take
    /// without an extra instruction per comparison; elsewhere the plain
    /// comparisons of the narrower vectors cost less per column.
    const MASKED_COUNTS: bool = false;

    /// For each of 64 columns, how many of `spans`' entering pixels are below
    /// its value, less how many of their leaving pixels are. `spans` must be
    /// at most `i8::MAX`, so that the change fits.
    #[inline]
    fn byte_count_changes<const K: usize>(
        self,
        value: &[i8; 64],
        spans: [(&[i8; 64], &[i8; 64]); K],
    ) -> i8x64 {
        let value = i8x64::new(*value);
        let lower = |pixels: &[i8; 64]| i8x64::new(*pixels).simd_lt(value);
        // A true comparison is all ones, or -1.
        spans
            .iter()
            .fold(i8x64::ZERO, |change, (leaving, entering)| {
                change - lower(entering) + lower(leaving)
            })
    }

    /// For each of 32 columns, how many of `spans`' entering pixels are below
    /// its value, less how many of their leaving pixels are.
    #[inline]
    fn word_count_changes<const K: usize>(
        self,
        value: [i16; 32],
        spans: [([i16; 32], [i16; 32]); K],
    ) -> i16x32 {
        let value = i16x32::new(value);
        let lower = |pixels: [i16; 32]| i16x32::new(pixels).simd_lt(value);
        // A true comparison is all ones, or -1.
        spans
            .iter()
            .fold(i16x32::ZERO, |change, &(leaving, entering)| {
                change - lower(entering) + lower(leaving)
            })
    }

    /// Replaces each count in `entries` with the sum of those before it, 16
    /// entries at a time: wider vectors take a two-source permute of 16-bit
    /// lanes across 128-bit lanes, which AVX2 lacks.
    #[inline]
    fn counts_to_positions(self, entries: &mut [SortPosition]) {
        crate::sort::counts_to_positions::<wide::u16x16, 16>(entries);
    }

    /// Transposes a block of 16 rows by 16 steps of byte pixels.
    ///
    /// Two 16-bit transposes of pairs of rows' bytes, interleaved into one
    /// 16-bit lane each.
    #[inline]
    fn transpose_bytes(self, rows: [i8x16; TRANSPOSE_BLOCK]) -> [i8x16; 16] {
        let rows: [wide::u8x16; 16] = bytemuck::must_cast(rows);
        let pairs = |unpack: fn(wide::u8x16, wide::u8x16) -> wide::u8x16| {
            let pairs: [wide::u8x16; 8] =
                std::array::from_fn(|pair| unpack(rows[2 * pair], rows[2 * pair + 1]));
            bytemuck::must_cast(pairs)
        };
        bytemuck::must_cast([
            wide::u16x8::transpose(pairs(wide::u8x16::unpack_low)),
            wide::u16x8::transpose(pairs(wide::u8x16::unpack_high)),
        ])
    }

    /// Transposes a block of 16 rows by 8 steps of 16-bit pixels, each half
    /// of the rows on its own.
    #[inline]
    fn transpose_words(self, rows: [i16x8; TRANSPOSE_BLOCK]) -> [i16x16; 8] {
        let [upper, lower]: [[wide::u16x8; 8]; 2] = bytemuck::must_cast(rows);
        // Two calls rather than `array::map`, as in `inside`.
        let [upper, lower]: [[i16x8; 8]; 2] =
            bytemuck::must_cast([wide::u16x8::transpose(upper), wide::u16x8::transpose(lower)]);
        std::array::from_fn(|step| bytemuck::must_cast([upper[step], lower[step]]))
    }

    /// The sum of `lanes`, which is known to fit them.
    ///
    /// On x86 and NEON LLVM reduces this in vector shuffles and adds, or a
    /// single `addv`. Wasm has neither, and there it takes out every lane on
    /// its own.
    #[inline]
    fn sum_lanes(self, lanes: i16x8) -> i16 {
        lanes.to_array().iter().sum()
    }
}

/// Returns the bit position of the one-based `n`th set bit in `mask`, given
/// the set bits of each of its bytes, without branches.
///
/// Vigna's broadword select ("Broadword implementation of rank/select
/// queries", 2008): adds up the set bits of each byte, and of each byte
/// with those below it, in one register; finds the byte holding the bit by
/// comparing all eight sums at once; then looks the bit up within it.
#[inline]
#[expect(clippy::cast_possible_truncation, reason = "positions are below 64")]
fn broadword_select(mask: u64, bytes: u64, n: u16) -> u16 {
    /// One in every byte.
    const BYTE_ONES: u64 = u64::from_ne_bytes([1; 8]);
    /// For each byte value and each rank below 8, the position of the set
    /// bit with that rank, counting from zero.
    const IN_BYTE: [[u8; 8]; 256] = {
        let mut table = [[0; 8]; 256];
        let mut byte = 0;
        while byte < 256 {
            let mut rank = 0;
            let mut bit: u8 = 0;
            while bit < 8 {
                if byte >> bit & 1 == 1 {
                    table[byte][rank] = bit;
                    rank += 1;
                }
                bit += 1;
            }
            byte += 1;
        }
        table
    };

    let rank = u64::from(n) - 1;
    // Byte `i` of this holds the set bits of bytes `0..=i`.
    let sums = bytes.wrapping_mul(BYTE_ONES);
    // The top bit of byte `i` is set where those number at most `rank`: the
    // bytes wholly below the one sought.
    let below = (((rank * BYTE_ONES) | (BYTE_ONES << 7)) - sums) & (BYTE_ONES << 7);
    // Eight times how many there are: the sought byte's first bit.
    let shift = ((below >> 7).wrapping_mul(BYTE_ONES) >> 53) & !7;
    // The rank within that byte, below 8 since the byte holds the bit.
    let in_byte = rank - ((sums << 8) >> shift & 0xFF);
    shift as u16 + u16::from(IN_BYTE[(mask >> shift & 0xFF) as usize][in_byte as usize & 7])
}

#[cfg(test)]
mod tests {
    use std::iter::zip;

    use super::{Arch, Native, Portable, SortPosition, fast_pdep};
    use crate::geometry::{CircularRegion, TileCoord, Vec2};
    use crate::kernel::CircularKernel;
    use crate::omnigram::CoordBlock;

    /// Every way to select a bit agrees with counting bits one at a time,
    /// for every set bit of masks from a fixed pseudo-random sequence and of
    /// masks with a single run of set bits.
    #[test]
    fn nth_set_bit() {
        fn check(arch: impl Arch) {
            let reference = |mask: u64, n: u16| {
                (0..64)
                    .filter(|&bit| mask >> bit & 1 == 1)
                    .nth(usize::from(n) - 1)
                    .unwrap()
            };
            let mut state = 0x9E37_79B9_7F4A_7C15_u64;
            let random = std::iter::from_fn(|| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                Some(state)
            });
            let runs = (0..64)
                .flat_map(|start| (1..=64 - start).map(move |len| u64::MAX >> (64 - len) << start));
            for mask in random.take(10_000).chain(runs).chain([u64::MAX]) {
                for n in 1..=u16::try_from(mask.count_ones()).unwrap() {
                    assert_eq!(
                        arch.nth_set_bit(mask, n),
                        reference(mask, n),
                        "mask {mask:#x}, n {n}"
                    );
                }
            }
        }
        check(Portable);
        check(Native::default());
        if let Some(arch) = fast_pdep() {
            check(arch);
        }
    }

    /// Every architecture's window test agrees with exact squared distances,
    /// for items at every coordinate, around centers at both ends of the
    /// range and in its middle, at the smallest and largest radii a kernel is made for.
    #[test]
    fn inside() {
        fn check<A: Arch>(arch: A) {
            let max_diff = A::MAX_COORD_DIFF.unwrap_or(usize::MAX);
            for radius in [1, 5, crate::MAX_RADIUS as usize] {
                let kernel = CircularKernel::new(radius);
                for center in [[0, 0], [0, 255], [255, 0], [127, 128], [200, 17]] {
                    let center = TileCoord(Vec2(center));
                    let region = CircularRegion {
                        kernel: &kernel,
                        center,
                    };
                    for start in (0..256 * 256).step_by(CoordBlock::LEN) {
                        let coords: [TileCoord; CoordBlock::LEN] = std::array::from_fn(|i| {
                            let [x, y] = u16::try_from(start + i).unwrap().to_le_bytes();
                            TileCoord(Vec2([x, y.wrapping_mul(97)]))
                        });
                        let block = CoordBlock::new(coords);
                        let expected = coords.iter().rev().fold(0, |mask, item| {
                            let distance: usize = zip(item.0.0, center.0.0)
                                .map(|(a, b)| usize::from(a.abs_diff(b)).pow(2))
                                .sum();
                            mask << 1 | u64::from(distance <= kernel.threshold)
                        });
                        // Only items as near the center as tiles keep them.
                        let checked = coords.iter().rev().fold(0, |mask, item| {
                            let near = zip(item.0.0, center.0.0)
                                .all(|(a, b)| usize::from(a.abs_diff(b)) <= max_diff);
                            mask << 1 | u64::from(near)
                        });
                        assert_eq!(
                            arch.bitmask(arch.inside(&block, region)) & checked,
                            expected & checked,
                            "radius {radius}, center {:?}, from item {start}",
                            center.0.0,
                        );
                    }
                }
            }
        }
        check(Portable);
        check(Native::default());
    }

    /// Every architecture's prefix sums agree with summing one entry at a
    /// time, past whole vectors and through counts that wrap.
    #[test]
    fn byte_count_changes() {
        fn check(arch: impl Arch) {
            #[expect(clippy::cast_possible_truncation, reason = "pseudo-random bytes")]
            let bytes = |seed: u32| -> [i8; 64] {
                std::array::from_fn(|i| {
                    ((i as u32).wrapping_mul(2_654_435_761) ^ seed).rotate_left(13) as i8
                })
            };
            let value = bytes(0);
            let pixels: [[i8; 64]; 8] =
                std::array::from_fn(|i| bytes(u32::try_from(i).unwrap() + 1));
            let spans: [_; 4] = std::array::from_fn(|i| (&pixels[2 * i], &pixels[2 * i + 1]));
            let changes = arch.byte_count_changes(&value, spans).to_array();
            for (lane, change) in changes.into_iter().enumerate() {
                let below = |pixels: &[i8; 64]| i8::from(pixels[lane] < value[lane]);
                let expected: i8 = spans
                    .iter()
                    .map(|(leaving, entering)| below(entering) - below(leaving))
                    .sum();
                assert_eq!(change, expected, "lane {lane}");
            }
        }
        check(Portable);
        check(Native::default());
    }

    #[test]
    fn word_count_changes() {
        fn check(arch: impl Arch) {
            #[expect(clippy::cast_possible_truncation, reason = "pseudo-random words")]
            let words = |seed: u32| -> [i16; 32] {
                std::array::from_fn(|i| {
                    ((i as u32).wrapping_mul(2_654_435_761) ^ seed).rotate_left(13) as i16
                })
            };
            let value = words(0);
            let pixels: [[i16; 32]; 8] =
                std::array::from_fn(|i| words(u32::try_from(i).unwrap() + 1));
            let spans: [_; 4] = std::array::from_fn(|i| (pixels[2 * i], pixels[2 * i + 1]));
            let changes = arch.word_count_changes(value, spans).to_array();
            for (lane, change) in changes.into_iter().enumerate() {
                let below = |pixels: &[i16; 32]| i16::from(pixels[lane] < value[lane]);
                let expected: i16 = spans
                    .iter()
                    .map(|(leaving, entering)| below(entering) - below(leaving))
                    .sum();
                assert_eq!(change, expected, "lane {lane}");
            }
        }
        check(Portable);
        check(Native::default());
    }

    #[test]
    fn counts_to_positions() {
        fn check(arch: impl Arch) {
            let counts: Vec<SortPosition> = (0..200_u16)
                .map(|i| i.wrapping_mul(40_503).rotate_left(5))
                .collect();
            let mut positions = counts.clone();
            arch.counts_to_positions(&mut positions);
            let mut position: SortPosition = 0;
            for (count, expected) in zip(counts, positions) {
                assert_eq!(expected, position);
                position = position.wrapping_add(count);
            }
        }
        check(Portable);
        check(Native::default());
        if let Some(arch) = fast_pdep() {
            check(arch);
        }
    }

    /// Every way to transpose a block agrees with moving its pixels one at
    /// a time.
    #[test]
    fn transposes() {
        fn check(arch: impl Arch) {
            let bytes: [[i8; 16]; 16] = std::array::from_fn(|row| {
                std::array::from_fn(|step| u8::try_from(row * 16 + step).unwrap().cast_signed())
            });
            let steps: [[i8; 16]; 16] =
                bytemuck::must_cast(arch.transpose_bytes(bytemuck::must_cast(bytes)));
            assert_eq!(
                steps,
                std::array::from_fn(|step| std::array::from_fn(|row| bytes[row][step]))
            );

            let words: [[i16; 8]; 16] = std::array::from_fn(|row| {
                std::array::from_fn(|step| i16::try_from(row * 8 + step).unwrap())
            });
            let steps: [[i16; 16]; 8] =
                bytemuck::must_cast(arch.transpose_words(bytemuck::must_cast(words)));
            assert_eq!(
                steps,
                std::array::from_fn(|step| std::array::from_fn(|row| words[row][step]))
            );
        }
        check(Portable);
        check(Native::default());
        if let Some(arch) = fast_pdep() {
            check(arch);
        }
    }
}
