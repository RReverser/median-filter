//! `MedianFilter::strips` gives the same pixels as `MedianFilter::apply` on
//! the whole image, with either edges.

use image::{ImageBuffer, Luma, Pixel, Rgba};
use median_filter::{Edges, MAX_RADIUS, MedianFilter};
use proptest::prelude::*;
use proptest::property_test;
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

/// Filters random noise of pixels `$P`, of subpixels `$C`, both ways, with
/// each of the edges.
macro_rules! check {
    ($P:ty, $C:ty, ($width:expr, $height:expr, $seed:expr), $radius:expr) => {{
        type P = $P;
        let (width, height, radius): (u32, u32, u32) = ($width, $height, $radius);
        let len = (width * height) as usize * usize::from(P::CHANNEL_COUNT);
        let mut random = SmallRng::seed_from_u64($seed);
        let pixels = (0..len).map(|_| random.random::<$C>()).collect::<Vec<_>>();
        for edges in [Edges::Zero, Edges::Clip] {
            let filter = MedianFilter::new(radius).unwrap().edges(edges);
            let mut expected =
                ImageBuffer::<P, _>::from_vec(width, height, pixels.clone()).unwrap();
            filter.apply(&mut expected);

            // Each strip whole, or in every part the filter lends out before
            // a commit, or a few rows at a time.
            let whole = u32::MAX..=u32::MAX;
            for (parts, most) in [(false, whole.clone()), (true, whole), (false, 1..=40)] {
                let mut filter = filter.strips::<P>(width, height);
                let mut pixels = &pixels[..];
                let mut actual = Vec::with_capacity(len);
                // Rows given and returned, which strips and runs of rows
                // must come in the order of.
                let (mut given, mut returned) = (0, 0);
                loop {
                    let asked = random.random_range(most.clone());
                    let mut strip = filter.next_rows(asked);
                    if strip.height() == 0 {
                        break;
                    }
                    assert!(strip.height() <= asked);
                    while strip.height() > 0 {
                        assert_eq!(strip.width(), width);
                        let (rows, rest) = pixels.split_at(strip.len());
                        strip.copy_from_slice(rows);
                        pixels = rest;
                        given += strip.height();
                        if !parts {
                            break;
                        }
                        strip = filter.next_strip();
                    }
                    for rows in filter.commit().wait() {
                        assert_eq!(rows.width(), width);
                        assert!(rows.height() > 0);
                        returned += rows.height();
                        assert!(returned <= given);
                        actual.extend_from_slice(&rows);
                    }
                }
                assert!(
                    actual == *expected.as_raw() && (given, returned) == (height, height),
                    "{width}×{height}, r={radius}, {edges:?}, parts: {parts}, at most {most:?}: gave {given} rows, got {returned}"
                );
            }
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
    pool.install(|| check!(Luma<u8>, u8, (200, 600, 1), 20));
}

/// A radius of zero, which leaves the image as it is, and empty images, which
/// the random sizes rarely hit.
#[test]
fn edge_cases() {
    for (width, height, radius) in [
        (200, 300, 0),
        (0, 300, 5),
        (200, 0, 5),
        (0, 0, 0),
        (1, 1, 0),
    ] {
        check!(Luma<u8>, u8, (width, height, 1), radius);
        check!(Luma<u16>, u16, (width, height, 1), radius);
        check!(Rgba<u8>, u8, (width, height, 1), radius);
    }
}

/// Commits dropped before they complete give up their rows, but the filter
/// goes on: the last commit returns the image's last rows, as `apply` gives
/// them.
#[test]
fn dropped_commits() {
    let (width, height, radius) = (200, 600, 20);
    let mut random = SmallRng::seed_from_u64(1);
    let pixels = (0..width * height)
        .map(|_| random.random::<u8>())
        .collect::<Vec<_>>();
    let filter = MedianFilter::new(radius).unwrap();
    let mut expected = ImageBuffer::<Luma<u8>, _>::from_vec(width, height, pixels.clone()).unwrap();
    filter.apply(&mut expected);

    let mut filter = filter.strips::<Luma<u8>>(width, height);
    let mut pixels = &pixels[..];
    let mut last = Vec::new();
    loop {
        let mut strip = filter.next_strip();
        if strip.height() == 0 {
            break;
        }
        let (given, rest) = pixels.split_at(strip.len());
        strip.copy_from_slice(given);
        pixels = rest;
        let commit = filter.commit();
        if pixels.is_empty() {
            last = commit
                .wait()
                .into_iter()
                .flat_map(|rows| rows.into_raw())
                .copied()
                .collect();
        }
    }
    assert!(!last.is_empty());
    assert!(last == expected.as_raw()[expected.len() - last.len()..]);
}

/// Dropping a filter partway through doesn't wait for its running tiles,
/// and filters made after it still work. With a pool of one thread, the
/// tiles run only after the drop.
#[test]
fn dropped_filters() {
    let (width, height, radius) = (200u32, 600u32, 20);
    let pixels = vec![7u8; (width * height) as usize];
    let filter = MedianFilter::new(radius).unwrap();
    let drop_partway = || {
        for strips in 1..4 {
            let mut filter = filter.strips::<Luma<u8>>(width, height);
            let mut pixels = &pixels[..];
            for _ in 0..strips {
                let mut strip = filter.next_strip();
                let (given, rest) = pixels.split_at(strip.len());
                strip.copy_from_slice(given);
                pixels = rest;
                drop(filter.commit());
            }
        }
    };
    drop_partway();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(drop_partway);
    pool.install(|| check!(Luma<u8>, u8, (width, height, 1), radius));
}

fn size() -> impl Strategy<Value = (u32, u32, u64)> {
    (0u32..=300, 0u32..=300, any::<u64>())
}

#[property_test(config = ProptestConfig::with_cases(256))]
fn luma8(
    #[strategy = size()] (width, height, seed): (u32, u32, u64),
    #[strategy = 0u32..=MAX_RADIUS] radius: u32,
) {
    check!(Luma<u8>, u8, (width, height, seed), radius);
}

#[property_test(config = ProptestConfig::with_cases(256))]
fn luma16(
    #[strategy = size()] (width, height, seed): (u32, u32, u64),
    #[strategy = 0u32..=MAX_RADIUS] radius: u32,
) {
    check!(Luma<u16>, u16, (width, height, seed), radius);
}

#[property_test(config = ProptestConfig::with_cases(256))]
fn rgba8(
    #[strategy = size()] (width, height, seed): (u32, u32, u64),
    #[strategy = 0u32..=MAX_RADIUS] radius: u32,
) {
    check!(Rgba<u8>, u8, (width, height, seed), radius);
}
