//! The WebGPU prototype gives the same output as the CPU filter. Needs a GPU
//! adapter, such as Mesa's software Vulkan driver, lavapipe:
//!
//! ```bash
//! cargo test --release -p median-filter-dev --features webgpu --test webgpu
//! ```
//!
//! Not under Emscripten: the tests block on `pollster`, which never lets the
//! browser's event loop deliver WebGPU's results, and share one device across
//! threads, which a browser's isn't. The benchmark checks the output there
//! instead, before timing.
#![cfg(all(feature = "webgpu", not(target_os = "emscripten")))]

use image::{ImageBuffer, Luma, Pixel, Primitive, Rgba};
use median_filter::webgpu::{GpuFilter, wgpu};
use median_filter::{Edges, MedianFilter, percentile_filter};
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use std::sync::LazyLock;

static GPU: LazyLock<GpuFilter> =
    LazyLock::new(|| pollster::block_on(GpuFilter::new()).expect("a GPU adapter"));

/// A filter on a device without subgroups, even where the adapter has them,
/// so that both of the shader's prefix sums are tested.
static WITHOUT_SUBGROUPS: LazyLock<GpuFilter> = LazyLock::new(|| {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions::default())
            .await
            .expect("a GPU adapter");
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default())
            .await
            .unwrap();
        GpuFilter::from_device(device, queue)
    })
});

/// Pseudo-random samples, the same on every run.
fn samples<T: Primitive>(len: usize, seed: u64) -> Vec<T> {
    let mut random = SmallRng::seed_from_u64(seed);
    std::iter::repeat_with(move || {
        let sample: u16 = random.random();
        T::from(sample).unwrap_or_else(|| T::from(sample >> 8).unwrap())
    })
    .take(len)
    .collect()
}

/// Filters `image` on the CPU and on both GPU filters, and compares. A macro,
/// as the crate's bound on samples is not public.
macro_rules! check {
    ($image:expr, $radius:expr, $percentile:expr) => {{
        let image = $image;
        let (radius, percentile) = ($radius, $percentile);
        let mut expected = image.clone();
        percentile_filter(&mut expected, radius, percentile).unwrap();
        for (gpu, name) in [(&*GPU, "default"), (&*WITHOUT_SUBGROUPS, "subgroup-less")] {
            let mut actual = image.clone();
            pollster::block_on(gpu.percentile_filter(&mut actual, radius, percentile)).unwrap();
            let wrong = expected
                .pixels()
                .zip(actual.pixels())
                .filter(|(e, a)| e != a)
                .count();
            assert_eq!(
                wrong,
                0,
                "{wrong} of {}×{} pixels differ on the {name} device at radius {radius}, percentile {percentile}",
                image.width(),
                image.height()
            );
        }
    }};
}

/// The same as `check!`, with windows clipped to the image.
macro_rules! check_clip {
    ($image:expr, $radius:expr, $percentile:expr) => {{
        let image = $image;
        let (radius, percentile) = ($radius, $percentile);
        let filter = MedianFilter::new(radius)
            .unwrap()
            .percentile(percentile)
            .unwrap()
            .edges(Edges::Clip);
        let mut expected = image.clone();
        filter.apply(&mut expected);
        for (gpu, name) in [(&*GPU, "default"), (&*WITHOUT_SUBGROUPS, "subgroup-less")] {
            let mut actual = image.clone();
            pollster::block_on(gpu.apply(&filter, &mut actual)).unwrap();
            let wrong: Vec<_> = expected
                .enumerate_pixels()
                .zip(actual.pixels())
                .filter(|((_, _, e), a)| e != a)
                .collect();
            assert!(
                wrong.is_empty(),
                "{} of {}×{} pixels differ, clipped, on the {name} device at radius {radius}, percentile {percentile}, first {:?}",
                wrong.len(),
                image.width(),
                image.height(),
                wrong.first(),
            );
        }
    }};
}

/// Radii across the tile sizes and seed rows the filter picks, from the
/// smallest tiles up, and the extremes.
const RADII: [u32; 10] = [1, 2, 7, 15, 16, 30, 48, 49, 90, 124];

#[test]
fn random_8_bit() {
    for (i, &radius) in RADII.iter().enumerate() {
        let (width, height) = (150 + 7 * i as u32, 97 + 13 * i as u32);
        let data = samples(width as usize * height as usize, u64::from(radius));
        let image = ImageBuffer::<Luma<u8>, _>::from_raw(width, height, data).unwrap();
        for percentile in [0.0, 0.3, 0.5, 1.0] {
            check!(image.clone(), radius, percentile);
        }
    }
}

#[test]
fn random_16_bit() {
    for (i, &radius) in RADII.iter().enumerate() {
        let (width, height) = (131 + 11 * i as u32, 160 - 5 * i as u32);
        let data = samples(width as usize * height as usize, 100 + u64::from(radius));
        let image = ImageBuffer::<Luma<u16>, _>::from_raw(width, height, data).unwrap();
        for percentile in [0.0, 0.7, 0.5, 1.0] {
            check!(image.clone(), radius, percentile);
        }
    }
}

/// Windows clipped to the image, which each take their own rank where they
/// cross its edges, at every percentile, on images smaller than a window too.
#[test]
fn clipped() {
    for (i, &radius) in RADII.iter().enumerate() {
        let (width, height) = (60 + 23 * i as u32, 140 - 11 * i as u32);
        let data = samples(
            width as usize * height as usize * 4,
            200 + u64::from(radius),
        );
        let rgba = ImageBuffer::<Rgba<u8>, _>::from_raw(width, height, data).unwrap();
        let data = samples(width as usize * height as usize, 300 + u64::from(radius));
        let luma = ImageBuffer::<Luma<u16>, _>::from_raw(width, height, data).unwrap();
        for percentile in [0.0, 0.3, 0.5, 0.7, 1.0] {
            check_clip!(rgba.clone(), radius, percentile);
            check_clip!(luma.clone(), radius, percentile);
        }
    }
}

/// An image of more tiles than a batch holds, so that tiles reuse the
/// scratch of those before them, which they rely on to be left cleared.
#[test]
fn several_batches() {
    let photo = image::open(concat!(env!("CARGO_MANIFEST_DIR"), "/examples/rincon.png")).unwrap();
    let crop = photo.crop_imm(600, 600, 800, 800);
    for radius in [3, 30] {
        check!(crop.to_rgb16(), radius, 0.5);
    }
}

/// A photo's smooth areas and edges, rather than noise, with alpha.
#[test]
fn photo_rgba() {
    let photo = image::open(concat!(env!("CARGO_MANIFEST_DIR"), "/examples/rincon.png")).unwrap();
    let crop = photo.crop_imm(900, 1000, 300, 260);
    for &radius in &RADII {
        check!(crop.to_rgba8(), radius, 0.5);
        check!(crop.to_rgba16(), radius, 0.5);
    }
    // Alpha is left alone.
    let mut image: ImageBuffer<Rgba<u8>, _> = crop.to_rgba8();
    image.pixels_mut().for_each(|p| p.channels_mut()[3] = 77);
    pollster::block_on(GPU.median_filter(&mut image, 5)).unwrap();
    assert!(image.pixels().all(|p| p.channels()[3] == 77));
}
