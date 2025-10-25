use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use image::GrayImage;
use median_filter::{ffi, median_filter};
use std::hint::black_box;

fn bench_median(c: &mut Criterion) {
    // Load fixed example image from repository
    let img = black_box(
        image::open("examples/rincon.png")
            .expect("failed to open examples/rincon.png")
            .into_luma8(),
    );

    let radii = [25u32, 50u32, 100u32];

    let mut group = c.benchmark_group("median_filter");
    group.sample_size(40);
    for r in &radii {
        group.bench_with_input(BenchmarkId::new("imageproc", r), r, |b, &r| {
            b.iter(|| {
                // call imageproc implementation
                let out = imageproc::filter::median_filter(&img, r, r);
                black_box(out);
            });
        });

        group.bench_with_input(BenchmarkId::new("cpp", r), r, |b, &r| {
            b.iter(|| {
                // call C++ implementation via FFI
                let out: GrayImage = ffi::median_filter_u8(&img, r);
                black_box(out);
            });
        });

        group.bench_with_input(BenchmarkId::new("rust", r), r, |b, &r| {
            b.iter(|| {
                // call Rust implementation
                let out: GrayImage = median_filter(&img, r);
                black_box(out);
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench_median);
criterion_main!(benches);
