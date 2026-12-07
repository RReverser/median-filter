//! Times `StripFilter` against `percentile_filter` of the whole image on
//! `rincon.png`, in ABBA order, and the peak memory each allocates.
//!
//! Whole image: the decoded image is copied into a buffer of its own, as a
//! decoder would write it, filtered, and every row read, as an encoder would.
//! Strips: each strip is copied in, committed, and the rows it finishes read.
//!
//! Run with `cargo run --release --example strips_abba [strip rows] [rounds]`.

use median_filter::{Edges, StripFilter, percentile_filter};
use peak_alloc::PeakAlloc;
use std::hint::black_box;
use std::time::{Duration, Instant};

#[global_allocator]
static PEAK_ALLOC: PeakAlloc = PeakAlloc;

/// Runs `f`, and returns its result, time, and the most it allocated at once
/// beyond what was allocated before.
fn measure<T>(f: impl FnOnce() -> T) -> (T, Duration, usize) {
    let base = PEAK_ALLOC.current_usage();
    PEAK_ALLOC.reset_peak_usage();
    let start = Instant::now();
    let result = f();
    let time = start.elapsed();
    (result, time, PEAK_ALLOC.peak_usage() - base)
}

fn sum<C: Copy + Into<u64>>(row: &[C]) -> u64 {
    row.iter().map(|&c| c.into()).sum()
}

fn median<T: Ord + Copy>(mut values: Vec<T>) -> T {
    values.sort_unstable();
    values[values.len() / 2]
}

macro_rules! compare {
    ($name:literal, $P:ty, $image:expr, $strip_rows:expr, $rounds:expr) => {{
        let image = $image;
        let (width, height) = image.dimensions();
        let row_len = image.as_raw().len() / height as usize;
        let strip_rows = $strip_rows;
        for radius in [3, 5, 10, 25, 50, 100] {
            let a = || {
                let mut copy = image.clone();

                percentile_filter(&mut copy, radius, 0.5).unwrap();
                copy.chunks(row_len).map(sum).sum::<u64>()
            };
            let b = || {
                let mut filter = StripFilter::<$P>::new(width, height, radius, 0.5, Edges::Zero, strip_rows).unwrap();
                let mut given = 0;
                let mut total = 0;
                while let Some(mut strip) = filter.next_strip() {
                    let n = strip.len();
                    strip.copy_from_slice(&image.as_raw()[given..given + n]);
                    given += n;
                    total += strip.commit().rows().map(sum).sum::<u64>();
                }
                total
            };
            // Warm-up, and the check that both give the same pixels.
            assert_eq!(black_box(a()), black_box(b()), "{} r={radius}", $name);
            let (mut times_a, mut times_b) = (Vec::new(), Vec::new());
            let (mut peak_a, mut peak_b) = (0, 0);
            for _ in 0..$rounds {
                for run_a in [true, false, false, true] {
                    let (_, time, peak) = if run_a {
                        measure(|| black_box(a()))
                    } else {
                        measure(|| black_box(b()))
                    };
                    if run_a {
                        times_a.push(time);
                        peak_a = peak_a.max(peak);
                    } else {
                        times_b.push(time);
                        peak_b = peak_b.max(peak);
                    }
                }
            }
            let (a, b) = (median(times_a), median(times_b));
            println!(
                "{:<9} r={radius:<3} whole {:>7.1} ms {:>6.1} MiB | strips {:>7.1} ms {:>6.2} MiB | strips/whole {:.3}",
                $name,
                a.as_secs_f64() * 1e3,
                peak_a as f64 / 1048576.0,
                b.as_secs_f64() * 1e3,
                peak_b as f64 / 1048576.0,
                b.as_secs_f64() / a.as_secs_f64(),
            );
        }
    }};
}

fn main() {
    let mut args = std::env::args().skip(1);
    let strip_rows: u32 = args.next().map_or(16, |s| s.parse().unwrap());
    let rounds: usize = args.next().map_or(10, |s| s.parse().unwrap());
    let rincon = image::open(concat!(env!("CARGO_MANIFEST_DIR"), "/examples/rincon.png")).unwrap();
    println!(
        "{}×{}, strips of {strip_rows} rows, {rounds} ABBA rounds, {} threads, medians",
        rincon.width(),
        rincon.height(),
        rayon::current_num_threads()
    );
    compare!(
        "Luma<u8>",
        image::Luma<u8>,
        rincon.to_luma8(),
        strip_rows,
        rounds
    );
    compare!(
        "Luma<u16>",
        image::Luma<u16>,
        rincon.to_luma16(),
        strip_rows,
        rounds
    );
    compare!(
        "Rgb<u8>",
        image::Rgb<u8>,
        rincon.to_rgb8(),
        strip_rows,
        rounds
    );
}
