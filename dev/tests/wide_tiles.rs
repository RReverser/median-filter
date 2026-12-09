//! At the largest radii, tiles number their pixels' coordinates in 16 bits
//! and their ordinals by block. Each pixel checked gets the value at the
//! percentile of its window, as a sort of the window's pixels gives it.
use image::{ImageBuffer, Luma, Primitive};
use median_filter::{Edges, MAX_RADIUS, MedianFilter};
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

/// The percentiles each image is filtered at.
const PERCENTILES: [f32; 3] = [0.0, 0.5, 0.9];

/// Pseudo-random samples below `levels`, the same on every run.
fn samples<T: Primitive>(len: usize, levels: u32, seed: u64) -> Vec<T> {
    let mut random = SmallRng::seed_from_u64(seed);
    std::iter::repeat_with(move || T::from(random.random_range(0..levels)).unwrap())
        .take(len)
        .collect()
}

/// The pixels of the circle of `radius` around `(x, y)`: those of
/// `image`, and zeros for those outside it unless `edges` clips them.
///
/// The circle holds the offsets whose squared distance is at most
/// `(radius + 0.5)²` rounded down, as the crate's kernel has it.
fn window<T: Primitive>(
    image: &ImageBuffer<Luma<T>, Vec<T>>,
    radius: u32,
    edges: Edges,
    (x, y): (u32, u32),
) -> Vec<T> {
    let threshold = (radius as f32 + 0.5).powi(2) as i64;
    let radius = i64::from(radius);
    let mut window = Vec::new();
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            if dx * dx + dy * dy > threshold {
                continue;
            }
            let (wx, wy) = (i64::from(x) + dx, i64::from(y) + dy);
            let inside = (0..i64::from(image.width())).contains(&wx)
                && (0..i64::from(image.height())).contains(&wy);
            if inside {
                window.push(image.get_pixel(wx as u32, wy as u32)[0]);
            } else if edges == Edges::Zero {
                window.push(T::zero());
            }
        }
    }
    window
}

/// The value at `percentile` of `window`, at the crate's rank:
/// `percentile * (count - 1) + 1.5` rounded down, counted from 1. Selects
/// it, reordering `window`, rather than sorting all of it.
fn at_percentile<T: Primitive>(window: &mut [T], percentile: f32) -> T {
    let rank = percentile.mul_add((window.len() - 1) as f32, 1.5) as usize;
    *window
        .select_nth_unstable_by(rank - 1, |a, b| a.partial_cmp(b).unwrap())
        .1
}

/// Whether to check `(x, y)`: every 31st pixel in raster order, which, the
/// width being no multiple of 31, falls in every column and row, and so
/// beside every seam between tiles. Windows this large take a while to
/// gather.
const fn checked((x, y): (u32, u32), width: u32) -> bool {
    (y * width + x).is_multiple_of(31)
}

/// Filters pseudo-random images several tiles wide and tall, of many
/// levels and of few, at each radius, edge mode and percentile, and checks
/// the pixels `checked` picks against their windows.
///
/// `apply` is `MedianFilter::apply` for `T`, whose bound this test can't
/// name.
fn check<T: Primitive + std::fmt::Debug>(
    max_level: u32,
    apply: impl Fn(&MedianFilter, &mut ImageBuffer<Luma<T>, Vec<T>>),
) {
    let (width, height) = (530, 470);
    for radius in [110, MAX_RADIUS] {
        for levels in [3, max_level] {
            let seed = u64::from(radius) * 65_537 + u64::from(levels);
            let data = samples::<T>((width * height) as usize, levels, seed);
            let image = ImageBuffer::<Luma<T>, _>::from_raw(width, height, data).unwrap();
            for edges in [Edges::Zero, Edges::Clip] {
                let outputs = PERCENTILES.map(|percentile| {
                    let filter = MedianFilter::new(radius).unwrap();
                    let filter = filter.percentile(percentile).unwrap().edges(edges);
                    let mut output = image.clone();
                    apply(&filter, &mut output);
                    output
                });
                for (x, y, _) in image.enumerate_pixels() {
                    if !checked((x, y), width) {
                        continue;
                    }
                    let mut window = window(&image, radius, edges, (x, y));
                    for (percentile, output) in PERCENTILES.iter().zip(&outputs) {
                        assert_eq!(
                            output.get_pixel(x, y)[0],
                            at_percentile(&mut window, *percentile),
                            "radius {radius}, {levels} levels, {edges:?}, \
                             percentile {percentile}, pixel ({x}, {y})"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn bytes_match_the_window() {
    check::<u8>(256, MedianFilter::apply);
}

#[test]
fn words_match_the_window() {
    check::<u16>(65_536, MedianFilter::apply);
}
