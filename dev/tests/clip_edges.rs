//! With `Edges::Clip`, each pixel gets the value at the percentile of its
//! window's pixels in the image alone, as a sort of those pixels gives it.
use image::{ImageBuffer, Luma, Primitive};
use median_filter::{Edges, MedianFilter};
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

/// The percentiles each image is filtered at.
const PERCENTILES: [f32; 4] = [0.0, 0.25, 0.5, 1.0];

/// Pseudo-random samples below `levels`, the same on every run. Few levels
/// give many ties, zeros among them, which tie with the padding too.
fn samples<T: Primitive>(len: usize, levels: u32, seed: u64) -> Vec<T> {
    let mut random = SmallRng::seed_from_u64(seed);
    std::iter::repeat_with(move || T::from(random.random_range(0..levels)).unwrap())
        .take(len)
        .collect()
}

/// The pixels of `image` within the circle of `radius` around `(x, y)`,
/// sorted.
///
/// The circle holds the offsets whose squared distance is at most
/// `(radius + 0.5)²` rounded down, and 1 at radius 1, as the crate's kernel
/// has it.
fn clipped_window<T: Primitive>(
    image: &ImageBuffer<Luma<T>, Vec<T>>,
    radius: u32,
    (x, y): (u32, u32),
) -> Vec<T> {
    let threshold = if radius == 1 {
        1
    } else {
        (radius as f32 + 0.5).powi(2) as i64
    };
    let radius = i64::from(radius);
    let mut window = Vec::new();
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            let (wx, wy) = (i64::from(x) + dx, i64::from(y) + dy);
            let inside = (0..i64::from(image.width())).contains(&wx)
                && (0..i64::from(image.height())).contains(&wy);
            if dx * dx + dy * dy <= threshold && inside {
                window.push(image.get_pixel(wx as u32, wy as u32)[0]);
            }
        }
    }
    window.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
    window
}

/// The value at `percentile` of the sorted `window`, at the crate's rank:
/// `percentile * (count - 1) + 1.5` rounded down, counted from 1.
fn at_percentile<T: Copy>(window: &[T], percentile: f32) -> T {
    let rank = percentile.mul_add((window.len() - 1) as f32, 1.5) as usize;
    window[rank - 1]
}

/// Filters pseudo-random images of each size and radius, of many levels and
/// of few, at each of `PERCENTILES`, and checks every pixel against its
/// clipped window.
///
/// The sizes give images smaller than a window, narrower or shorter than
/// one, and wide and tall enough for several tiles in both directions. The
/// largest image skips the largest radius, whose windows would take the
/// test minutes to sort.
///
/// `apply` is `MedianFilter::apply` for `T`, whose bound this test can't
/// name.
fn check<T: Primitive + std::fmt::Debug>(
    max_level: u32,
    apply: impl Fn(&MedianFilter, &mut ImageBuffer<Luma<T>, Vec<T>>),
) {
    let sizes: [(u32, u32); 5] = [(1, 1), (5, 3), (37, 23), (23, 140), (300, 211)];
    for (width, height) in sizes {
        for radius in [1, 2, 5, 16, 40] {
            if width == 300 && radius == 40 {
                continue;
            }
            for levels in [4, max_level] {
                let seed = [width, height, radius, levels]
                    .into_iter()
                    .fold(0, |seed, value| seed * 65_537 + u64::from(value));
                let data = samples::<T>((width * height) as usize, levels, seed);
                let image = ImageBuffer::<Luma<T>, _>::from_raw(width, height, data).unwrap();
                let outputs = PERCENTILES.map(|percentile| {
                    let filter = MedianFilter::new(radius).unwrap();
                    let filter = filter.percentile(percentile).unwrap().edges(Edges::Clip);
                    let mut output = image.clone();
                    apply(&filter, &mut output);
                    output
                });
                for (x, y, _) in image.enumerate_pixels() {
                    let window = clipped_window(&image, radius, (x, y));
                    for (percentile, output) in PERCENTILES.iter().zip(&outputs) {
                        assert_eq!(
                            output.get_pixel(x, y)[0],
                            at_percentile(&window, *percentile),
                            "{width}x{height}, radius {radius}, {levels} levels, \
                             percentile {percentile}, pixel ({x}, {y})"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn bytes_match_the_clipped_window() {
    check::<u8>(256, MedianFilter::apply);
}

#[test]
fn words_match_the_clipped_window() {
    check::<u16>(65_536, MedianFilter::apply);
}
