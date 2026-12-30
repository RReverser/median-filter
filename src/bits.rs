#[expect(clippy::cast_possible_truncation)]
pub const fn count_ones(x: u64) -> u16 {
    x.count_ones() as u16
}

/// Returns the bit position of the one-based `n`th set bit in `mask`.
#[inline]
pub fn nth_set_bit(mask: u64, n: u16) -> u32 {
    debug_assert!((1..=mask.count_ones()).contains(&u32::from(n)));
    pdep::nth_one(mask, u32::from(n) - 1)
}
