use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use image::GrayImage;
use median_filter::{median_filter, median_filter_cpp_rs};
use std::hint::black_box;

fn bench_median(c: &mut Criterion) {
    // Load fixed example image from repository
    let img = black_box(
        image::open("examples/rincon.png")
            .expect("failed to open examples/rincon.png")
            .to_luma8(),
    );

    let radii = [5u32, 10u32, 50u32];

    let mut group = c.benchmark_group("median_filter_vs_cpp");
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
                let out: GrayImage = median_filter_cpp_rs(&img, r);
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
