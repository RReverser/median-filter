use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use median_filter::{ffi, median_filter};
use std::hint::black_box;
use tracing_profile::IttApiLayer;

fn bench_median(c: &mut Criterion) {
    use tracing_subscriber::prelude::*;

    let _subscriber = tracing_subscriber::registry()
        .with(IttApiLayer::new())
        .set_default();

    // Load fixed example image from repository
    let img = &black_box(
        image::open("examples/rincon.png")
            .expect("failed to open examples/rincon.png")
            .into_luma8(),
    );

    let radii = [25u32, 50u32, 100u32];

    let mut group = c.benchmark_group("median_filter");
    group.sample_size(40);
    for r in &radii {
        group.bench_with_input(BenchmarkId::new("imageproc", r), r, move |b, &r| {
            b.iter(move || imageproc::filter::median_filter(img, r, r));
        });

        group.bench_with_input(BenchmarkId::new("cpp", r), r, move |b, &r| {
            b.iter(move || ffi::median_filter_u8(img, r));
        });

        group.bench_with_input(BenchmarkId::new("rust", r), r, move |b, &r| {
            b.iter(move || median_filter(img, r));
        });
    }
    group.finish();
}

criterion_group!(benches, bench_median);
criterion_main!(benches);
