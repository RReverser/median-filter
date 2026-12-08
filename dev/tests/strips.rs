//! `StripFilter` gives the same pixels as `percentile_filter_with_edges` on
//! the whole image, with either edges, whatever the strips' height.

use image::{ImageBuffer, Luma, Pixel, Rgba};
use median_filter::{Edges, StripFilter, percentile_filter_with_edges};
use proptest::prelude::*;
use proptest::property_test;
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

/// Filters random noise of pixels `$P`, of subpixels `$C`, both ways, with
/// each of the edges.
macro_rules! check {
    ($P:ty, $C:ty, ($width:expr, $height:expr, $seed:expr), $radius:expr, $strip_rows:expr) => {{
        type P = $P;
        let (width, height, radius, strip_rows): (u32, u32, u32, u32) =
            ($width, $height, $radius, $strip_rows);
        let len = (width * height) as usize * usize::from(P::CHANNEL_COUNT);
        let mut random = SmallRng::seed_from_u64($seed);
        let pixels = (0..len).map(|_| random.random::<$C>()).collect::<Vec<_>>();
        let row_len = width as usize * usize::from(P::CHANNEL_COUNT);
        for edges in [Edges::Zero, Edges::Clip] {
            let mut expected =
                ImageBuffer::<P, _>::from_vec(width, height, pixels.clone()).unwrap();
            percentile_filter_with_edges(&mut expected, radius, 0.5, edges).unwrap();

            let mut filter =
                StripFilter::<P>::new(width, height, radius, 0.5, edges, strip_rows).unwrap();
            let mut given = 0;
            let mut actual = Vec::with_capacity(len);
            while let Some(mut strip) = filter.next_strip() {
                let n = strip.len();
                strip.copy_from_slice(&pixels[given..given + n]);
                given += n;
                let finished = strip.commit();
                assert_eq!(finished.first_row() * row_len, actual.len());
                for row in finished.rows() {
                    actual.extend_from_slice(row);
                }
            }
            assert!(
                actual == *expected.as_raw(),
                "{width}×{height}, r={radius}, strips of {strip_rows}, {edges:?}"
            );
        }
    }};
}

/// On a pool's only thread, the filter runs its tiles there rather than wait
/// for another thread to.
#[test]
fn one_thread_pool() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| check!(Luma<u8>, u8, (200, 200, 1), 20, 16));
}

fn size() -> impl Strategy<Value = (u32, u32, u64)> {
    (0u32..=300, 0u32..=300, any::<u64>())
}

#[property_test(config = ProptestConfig::with_cases(256))]
fn luma8(
    #[strategy = size()] (width, height, seed): (u32, u32, u64),
    #[strategy = 0u32..=124] radius: u32,
    #[strategy = 1u32..=70] strip_rows: u32,
) {
    check!(Luma<u8>, u8, (width, height, seed), radius, strip_rows);
}

#[property_test(config = ProptestConfig::with_cases(256))]
fn luma16(
    #[strategy = size()] (width, height, seed): (u32, u32, u64),
    #[strategy = 0u32..=124] radius: u32,
    #[strategy = 1u32..=70] strip_rows: u32,
) {
    check!(Luma<u16>, u16, (width, height, seed), radius, strip_rows);
}

#[property_test(config = ProptestConfig::with_cases(256))]
fn rgba8(
    #[strategy = size()] (width, height, seed): (u32, u32, u64),
    #[strategy = 0u32..=124] radius: u32,
    #[strategy = 1u32..=70] strip_rows: u32,
) {
    check!(Rgba<u8>, u8, (width, height, seed), radius, strip_rows);
}
