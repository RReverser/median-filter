#[expect(clippy::cast_possible_truncation)]
pub const fn count_ones(x: u64) -> u16 {
    x.count_ones() as u16
}

/// How to find the position of a mask's `n`th set bit on this processor.
///
/// One `pdep` where the processor has a fast one. Zen 1 and 2 report BMI2,
/// but run `pdep` in microcode for up to hundreds of cycles, so they, and
/// targets without BMI2, take `nth_bit_pos_broadword` instead. The
/// processor is asked once per filter, and the answer passed down by value.
#[derive(Clone, Copy)]
pub struct BitSelect {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    fast_pdep: bool,
}

impl BitSelect {
    /// Asks the processor which way is faster.
    #[cfg_attr(
        not(all(target_arch = "x86_64", target_feature = "bmi2")),
        allow(
            clippy::missing_const_for_fn,
            reason = "there is nothing to ask without BMI2"
        )
    )]
    pub fn detect() -> Self {
        Self {
            #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
            fast_pdep: Self::has_fast_pdep(),
        }
    }

    /// Whether this processor runs `pdep` in hardware rather than microcode.
    ///
    /// Microcode runs it on AMD's family 17h, which is Zen, Zen+ and Zen 2,
    /// and on Hygon's family 18h, Dhyana, which licenses Zen. AMD's later
    /// families and every other vendor's processors with BMI2 run it in
    /// hardware.
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    fn has_fast_pdep() -> bool {
        use std::arch::x86_64::__cpuid;

        // Leaf 0 names the vendor in `ebx`, `edx` and `ecx`, in that order.
        let leaf = __cpuid(0);
        let vendor: [u8; 12] = bytemuck::must_cast([leaf.ebx, leaf.edx, leaf.ecx]);
        let microcoded = match &vendor {
            b"AuthenticAMD" => 0x17,
            b"HygonGenuine" => 0x18,
            _ => return true,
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
        family != microcoded
    }

    /// Returns the bit position of the one-based `n`th set bit in `mask`.
    #[inline]
    #[cfg_attr(
        not(all(target_arch = "x86_64", target_feature = "bmi2")),
        allow(clippy::unused_self, reason = "there is only one way without BMI2")
    )]
    pub fn nth(self, mask: u64, n: u16) -> u16 {
        debug_assert!((1..=mask.count_ones()).contains(&u32::from(n)));
        #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
        if self.fast_pdep {
            // SAFETY: the `cfg` above guarantees BMI2.
            let bit = unsafe { std::arch::x86_64::_pdep_u64(1 << (n - 1), mask) };
            #[expect(
                clippy::cast_possible_truncation,
                reason = "a bit position is below 64"
            )]
            return bit.trailing_zeros() as u16;
        }
        nth_bit_pos_broadword(mask, n)
    }
}

/// Returns the bit position of the one-based `n`th set bit in `mask`,
/// without `pdep`, and without branches.
///
/// Vigna's broadword select ("Broadword implementation of rank/select
/// queries", 2008): adds up the set bits of each byte, and of each byte
/// with those below it, in one register; finds the byte holding the bit by
/// comparing all eight sums at once; then looks the bit up within it.
#[inline]
#[expect(clippy::cast_possible_truncation, reason = "positions are below 64")]
fn nth_bit_pos_broadword(mask: u64, n: u16) -> u16 {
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
    let bytes = byte_popcounts(mask);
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

/// The set bits of each byte of `mask`, in that byte.
#[inline]
#[cfg_attr(
    not(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )),
    expect(clippy::missing_const_for_fn, reason = "not const with SIMD")
)]
fn byte_popcounts(mask: u64) -> u64 {
    // NEON and wasm SIMD count each byte's bits in one instruction, which
    // LLVM doesn't form from the shifts and masks below. Its vectorizers
    // count the bits of bytes loaded from memory, but the bytes of a word in
    // a register reach them as shifts and truncations, which they vectorize
    // as such before counting. `wide` has no byte popcount.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use std::arch::aarch64::{vcnt_u8, vcreate_u8, vget_lane_u64, vreinterpret_u64_u8};
        // SAFETY: only compiled where the target enables NEON.
        unsafe { vget_lane_u64::<0>(vreinterpret_u64_u8(vcnt_u8(vcreate_u8(mask)))) }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use std::arch::wasm32::{i8x16_popcnt, u64x2_extract_lane, u64x2_splat};
        u64x2_extract_lane::<0>(i8x16_popcnt(u64x2_splat(mask)))
    }
    #[cfg(not(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        // Set bits per pair, nibble and byte.
        let pairs = mask - ((mask >> 1) & 0x5555_5555_5555_5555);
        let nibbles = (pairs & 0x3333_3333_3333_3333) + ((pairs >> 2) & 0x3333_3333_3333_3333);
        (nibbles + (nibbles >> 4)) & 0x0F0F_0F0F_0F0F_0F0F
    }
}

#[cfg(test)]
mod tests {
    use super::nth_bit_pos_broadword;

    /// The broadword select agrees with counting bits one at a time, for
    /// every set bit of masks from a fixed pseudo-random sequence and of
    /// masks with a single run of set bits.
    #[test]
    fn broadword_select() {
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
                    nth_bit_pos_broadword(mask, n),
                    reference(mask, n),
                    "mask {mask:#x}, n {n}"
                );
            }
        }
    }
}
