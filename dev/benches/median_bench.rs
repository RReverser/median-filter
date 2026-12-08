use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group};
#[cfg(feature = "itk")]
use image::{ImageBuffer, Luma};
use median_filter::{Edges, MedianFilter, median_filter};
use median_filter_dev::ffi;
use mimalloc::MiMalloc;
use std::hint::black_box;

#[global_allocator]
static ALLOC: MiMalloc = MiMalloc;

#[cfg(feature = "webgpu")]
thread_local! {
    /// The device, on the thread that times it: a browser's WebGPU objects
    /// stay on the thread that made them.
    static GPU: &'static median_filter::webgpu::GpuFilter = {
        let gpu = block_on(median_filter::webgpu::GpuFilter::new()).expect("a GPU adapter");
        // Which GPU, or software renderer, the times are of, and what it
        // granted, which sizes the filter's batches and picks its scan.
        let device = gpu.device();
        let limits = device.limits();
        eprintln!(
            "WebGPU adapter: {:?}\nWebGPU features: {:?}, storage binding {} B, buffer {} B",
            device.adapter_info(),
            device.features(),
            limits.max_storage_buffer_binding_size,
            limits.max_buffer_size,
        );
        Box::leak(Box::new(gpu))
    };
}

#[cfg(all(feature = "webgpu", not(target_os = "emscripten")))]
use pollster::block_on;

/// Waits for `future`. In a browser, WebGPU's results arrive on this
/// thread's event loop, which `pollster` would never let run, so this
/// suspends the Wasm instead, with JSPI, until the future's waker runs; see
/// `jspi.js`.
#[cfg(all(feature = "webgpu", target_os = "emscripten"))]
fn block_on<F: Future>(future: F) -> F::Output {
    use std::task::{Context, Poll, Wake, Waker};

    unsafe extern "C" {
        fn median_bench_wait();
        fn median_bench_wake();
    }
    struct JsWaker;
    impl Wake for JsWaker {
        fn wake(self: std::sync::Arc<Self>) {
            // SAFETY: a function of `jspi.js`, with no arguments.
            unsafe { median_bench_wake() }
        }
    }
    let waker = Waker::from(std::sync::Arc::new(JsWaker));
    let mut context = Context::from_waker(&waker);
    let mut future = std::pin::pin!(future);
    loop {
        if let Poll::Ready(output) = future.as_mut().poll(&mut context) {
            return output;
        }
        // SAFETY: as above.
        unsafe { median_bench_wait() }
    }
}

fn bench_median(c: &mut Criterion) {
    // Load fixed example image from repository
    let img =
        black_box(image::open("examples/rincon.png").expect("failed to open examples/rincon.png"));

    // Leaked, for the routines below to own copies of them.
    let img_u8: &'static _ = Box::leak(Box::new(img.to_luma8()));
    let img_u16: &'static _ = Box::leak(Box::new(img.into_luma16()));
    // This crate filters in place, and the C++ code and ITK into images of
    // their own: each routine gets a copy of the image to filter, made
    // before it is timed, as a caller that keeps the original makes one.

    let radii = [3u32, 5, 10, 25, 50, 75, 100];

    let mut group = c.benchmark_group("median_filter");
    group.sample_size(20);
    for r in radii {
        // ITK's rank filter has the same circular window as this crate, so
        // `check` compares them, once per radius and depth, and only if ITK is
        // timed there.
        #[cfg(feature = "itk")]
        let (check_u8, check_u16) = (std::sync::Once::new(), std::sync::Once::new());

        type Routine = Box<dyn FnMut() + Send>;
        let mut bench = |name: &str, check: Option<&dyn Fn()>, setup: &dyn Fn() -> Routine| {
            group.bench_with_input(BenchmarkId::new(name, r), &r, |b, _| {
                if let Some(check) = check {
                    check();
                }
                b.iter_batched_ref(setup, |f| f(), BatchSize::LargeInput);
            });
        };
        bench("cpp", None, &|| {
            Box::new(move || drop(black_box(ffi::percentile_filter_u8(img_u8, r, 0.5))))
        });
        bench("cpp_u16", None, &|| {
            Box::new(move || drop(black_box(ffi::percentile_filter_u16(img_u16, r, 0.5))))
        });
        bench("rust", None, &|| {
            let mut image = img_u8.clone();
            Box::new(move || median_filter(black_box(&mut image), r).unwrap())
        });
        bench("rust_u16", None, &|| {
            let mut image = img_u16.clone();
            Box::new(move || median_filter(black_box(&mut image), r).unwrap())
        });
        let clip = MedianFilter::new(r).unwrap().edges(Edges::Clip);
        bench("clip", None, &|| {
            let (mut image, clip) = (img_u8.clone(), clip.clone());
            Box::new(move || clip.apply(black_box(&mut image)))
        });
        bench("clip_u16", None, &|| {
            let (mut image, clip) = (img_u16.clone(), clip.clone());
            Box::new(move || clip.apply(black_box(&mut image)))
        });
        // The WebGPU prototype, with its uploads and readback, checked against
        // this crate's output first, as on the device it's timed on.
        #[cfg(feature = "webgpu")]
        let check_gpu_u8 = || {
            let (mut ours, mut gpu_out) = (img_u8.clone(), img_u8.clone());
            median_filter(&mut ours, r).unwrap();
            block_on(GPU.with(|gpu| *gpu).median_filter(&mut gpu_out, r)).unwrap();
            assert!(gpu_out == ours, "WebGPU, 8 bits, r={r}");
        };
        #[cfg(feature = "webgpu")]
        let check_gpu_u16 = || {
            let (mut ours, mut gpu_out) = (img_u16.clone(), img_u16.clone());
            median_filter(&mut ours, r).unwrap();
            block_on(GPU.with(|gpu| *gpu).median_filter(&mut gpu_out, r)).unwrap();
            assert!(gpu_out == ours, "WebGPU, 16 bits, r={r}");
        };
        #[cfg(feature = "webgpu")]
        bench("webgpu", Some(&check_gpu_u8), &|| {
            let mut image = img_u8.clone();
            Box::new(move || {
                let gpu = GPU.with(|gpu| *gpu);
                block_on(gpu.median_filter(black_box(&mut image), r)).unwrap();
            })
        });
        #[cfg(feature = "webgpu")]
        bench("webgpu_u16", Some(&check_gpu_u16), &|| {
            let mut image = img_u16.clone();
            Box::new(move || {
                let gpu = GPU.with(|gpu| *gpu);
                block_on(gpu.median_filter(black_box(&mut image), r)).unwrap();
            })
        });
        #[cfg(feature = "itk")]
        bench(
            "itk",
            Some(&|| {
                check_u8.call_once(|| {
                    let mut ours = img_u8.clone();
                    median_filter(&mut ours, r).unwrap();
                    check(img_u8, &ours, r);
                })
            }),
            &|| Box::new(move || drop(black_box(itk_median(img_u8, r)))),
        );
        #[cfg(feature = "itk")]
        bench(
            "itk_u16",
            Some(&|| {
                check_u16.call_once(|| {
                    let mut ours = img_u16.clone();
                    median_filter(&mut ours, r).unwrap();
                    check(img_u16, &ours, r);
                })
            }),
            &|| Box::new(move || drop(black_box(itk_median(img_u16, r)))),
        );
    }
    group.finish();
}

/// The pixels of a `width` by `height` image at least `margin` from its edges.
#[cfg(feature = "itk")]
fn interior<T: Copy>(image: &[T], width: u32, height: u32, margin: u32) -> Vec<T> {
    let (width, height, margin) = (width as usize, height as usize, margin as usize);
    let rows = image.chunks(width).skip(margin).take(height - 2 * margin);
    rows.flat_map(|row| &row[margin..width - margin])
        .copied()
        .collect()
}

#[cfg(feature = "itk")]
unsafe extern "C" {
    fn itk_median_u8(
        src: *const u8,
        dst: *mut u8,
        width: u32,
        height: u32,
        radius: u32,
        threshold: u32,
        threads: u32,
    );
    fn itk_median_u16(
        src: *const u16,
        dst: *mut u16,
        width: u32,
        height: u32,
        radius: u32,
        threshold: u32,
        threads: u32,
    );
}

/// Checks that ITK's rank filter agrees with this crate's output `ours` away
/// from the edges, where each handles them its own way.
#[cfg(feature = "itk")]
fn check<P: ItkPixel>(image: &ImageBuffer<Luma<P>, Vec<P>>, ours: &[P], r: u32) {
    let (width, height) = image.dimensions();
    assert!(
        interior(&itk_median(image, r), width, height, r) == interior(ours, width, height, r),
        "ITK, {} bits, r={r}",
        size_of::<P>() * 8
    );
}

/// Pixels ITK's rank filter takes.
#[cfg(feature = "itk")]
trait ItkPixel: image::Primitive {
    /// The ITK filter of `width` by `height` pixels `src` into `dst`.
    unsafe fn filter(
        src: *const Self,
        dst: *mut Self,
        width: u32,
        height: u32,
        radius: u32,
        threshold: u32,
        threads: u32,
    );
}

#[cfg(feature = "itk")]
impl ItkPixel for u8 {
    unsafe fn filter(
        src: *const u8,
        dst: *mut u8,
        width: u32,
        height: u32,
        radius: u32,
        threshold: u32,
        threads: u32,
    ) {
        unsafe { itk_median_u8(src, dst, width, height, radius, threshold, threads) }
    }
}

#[cfg(feature = "itk")]
impl ItkPixel for u16 {
    unsafe fn filter(
        src: *const u16,
        dst: *mut u16,
        width: u32,
        height: u32,
        radius: u32,
        threshold: u32,
        threads: u32,
    ) {
        unsafe { itk_median_u16(src, dst, width, height, radius, threshold, threads) }
    }
}

/// ITK's rank filter at the median, with this crate's circular window: the
/// offsets whose squared distance is at most `(radius + 0.5)²`, rounded down.
#[cfg(feature = "itk")]
fn itk_median<P: ItkPixel>(image: &ImageBuffer<Luma<P>, Vec<P>>, radius: u32) -> Vec<P> {
    let (width, height) = image.dimensions();
    let mut out = vec![P::zero(); image.len()];
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a small radius"
    )]
    let threshold = (radius as f32 + 0.5).powi(2) as u32;
    let threads = u32::try_from(rayon::current_num_threads()).unwrap();
    // SAFETY: both buffers hold `width * height` pixels.
    unsafe {
        P::filter(
            image.as_ptr(),
            out.as_mut_ptr(),
            width,
            height,
            radius,
            threshold,
            threads,
        );
    }
    out
}

/// Under Emscripten, mounts the browser's origin private file system where
/// Criterion saves its results, `target/criterion` from the root, which
/// otherwise only lasts as long as the page, for the next run to compare with.
/// The `runner` in `.cargo/config.toml` keeps Chrome's profile between runs.
#[cfg(target_os = "emscripten")]
fn keep_results() {
    unsafe extern "C" {
        fn wasmfs_create_opfs_backend() -> *mut std::ffi::c_void;
        fn wasmfs_create_directory(
            path: *const std::ffi::c_char,
            mode: u32,
            backend: *mut std::ffi::c_void,
        ) -> i32;
    }
    // SAFETY: a C string, and a backend the call before makes.
    let status = unsafe {
        wasmfs_create_directory(c"/target".as_ptr(), 0o777, wasmfs_create_opfs_backend())
    };
    assert_eq!(status, 0, "failed to mount the origin private file system");
}

fn main() {
    #[cfg(target_os = "emscripten")]
    keep_results();
    benches();
    Criterion::default().configure_from_args().final_summary();
}

criterion_group!(benches, bench_median);
