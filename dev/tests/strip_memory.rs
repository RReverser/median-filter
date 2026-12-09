//! Dropping a `StripFilter` partway through frees all of its memory once its
//! running tiles finish. In a file of its own, so that no other test
//! allocates meanwhile.

use std::time::{Duration, Instant};

use image::Luma;
use median_filter::MedianFilter;
use peak_alloc::PeakAlloc;

#[global_allocator]
static ALLOC: PeakAlloc = PeakAlloc;

/// Gives the filter strips until `strips` are committed, or the image ends,
/// and drops it.
fn filter(strips: usize) {
    let (width, height) = (300, 900);
    let mut filter = MedianFilter::new(30)
        .unwrap()
        .strips::<Luma<u8>>(width, height);
    for _ in 0..strips {
        let mut strip = filter.next_strip();
        if strip.height() == 0 {
            break;
        }
        strip.fill(7);
        drop(filter.commit());
    }
}

#[test]
fn dropped_filters_free_their_memory() {
    // Starts Rayon's pool, and anything else allocated once.
    filter(usize::MAX);
    let before = ALLOC.current_usage();
    for strips in [1, 2, 3, 5] {
        filter(strips);
    }
    let start = Instant::now();
    while ALLOC.current_usage() > before {
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "{} bytes still allocated",
            ALLOC.current_usage() - before
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}
