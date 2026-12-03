use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use median_filter::{ffi, median_filter};
use mimalloc::MiMalloc;
use std::hint::black_box;

#[global_allocator]
static ALLOC: MiMalloc = MiMalloc;

fn bench_median(c: &mut Criterion) {
    // Load fixed example image from repository
    let img =
        black_box(image::open("examples/rincon.png").expect("failed to open examples/rincon.png"));

    let img_u8 = &img.to_luma8();
    let img_u16 = &img.into_luma16();

    let radii = [1u32, 2, 4, 8, 16, 25, 50, 100];

    let mut group = c.benchmark_group("median_filter");
    group.sample_size(40);
    for r in &radii {
        group.bench_with_input(BenchmarkId::new("imageproc", r), r, move |b, &r| {
            b.iter(move || imageproc::filter::median_filter(img_u8, r, r));
        });

        group.bench_with_input(BenchmarkId::new("cpp_u16", r), r, move |b, &r| {
            b.iter(move || ffi::percentile_filter_u16(img_u16, r, 0.5));
        });

        group.bench_with_input(BenchmarkId::new("cpp", r), r, move |b, &r| {
            b.iter(move || ffi::percentile_filter_u8(img_u8, r, 0.5));
        });

        group.bench_with_input(BenchmarkId::new("rust_u16", r), r, move |b, &r| {
            b.iter(move || median_filter(img_u16, r).unwrap());
        });

        group.bench_with_input(BenchmarkId::new("rust", r), r, move |b, &r| {
            b.iter(move || median_filter(img_u8, r).unwrap());
        });
    }
    group.finish();
}

criterion_group!(benches, bench_median);
criterion_main!(benches);
