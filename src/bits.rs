#[expect(clippy::cast_possible_truncation)]
pub const fn count_ones(x: u64) -> u16 {
    x.count_ones() as u16
}
