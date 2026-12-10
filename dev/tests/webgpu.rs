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
use median_filter::{Edges, MAX_RADIUS, MedianFilter, percentile_filter};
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
        // `WGPU_ADAPTER_NAME`'s adapter, as `GpuFilter::new` takes.
        let adapter = wgpu::util::initialize_adapter_from_env_or_default(&instance, None)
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
const RADII: [u32; 10] = [1, 2, 7, 15, 16, 30, 48, 49, 90, MAX_RADIUS];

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

/// Filters `image` from one texture into another on `gpu`, and reads the
/// target back.
fn filter_texture(
    gpu: &GpuFilter,
    filter: &MedianFilter,
    image: &ImageBuffer<Rgba<u8>, Vec<u8>>,
) -> ImageBuffer<Rgba<u8>, Vec<u8>> {
    use wgpu::util::DeviceExt;
    let (device, queue) = (gpu.device(), gpu.queue());
    let (width, height) = image.dimensions();
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let texture = |usage, data: Option<&[u8]>| {
        let descriptor = wgpu::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage,
            view_formats: &[],
        };
        match data {
            Some(data) => device.create_texture_with_data(
                queue,
                &descriptor,
                wgpu::util::TextureDataOrder::LayerMajor,
                data,
            ),
            None => device.create_texture(&descriptor),
        }
    };
    let source = texture(wgpu::TextureUsages::TEXTURE_BINDING, Some(image.as_raw()));
    let target = texture(
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        None,
    );
    gpu.apply_texture(filter, &source, &target, false).unwrap();

    // Rows padded to the alignment a copy out of a texture needs.
    let row = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(row * height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: None,
            },
        },
        size,
    );
    queue.submit([encoder.finish()]);
    readback.map_async(wgpu::MapMode::Read, .., |result| result.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = readback.get_mapped_range(..).unwrap();
    let pixels = mapped
        .chunks_exact(row as usize)
        .flat_map(|padded| &padded[..width as usize * 4])
        .copied()
        .collect();
    ImageBuffer::from_raw(width, height, pixels).unwrap()
}

/// Filtering a texture into a texture gives the CPU filter's output, with the
/// source's alpha, on both devices, with either edges.
#[test]
fn texture() {
    let photo = image::open(concat!(env!("CARGO_MANIFEST_DIR"), "/examples/rincon.png")).unwrap();
    let mut image = photo.crop_imm(900, 1000, 300, 260).to_rgba8();
    // Alpha of every value, which the draw must keep as it is.
    for (pixel, alpha) in image.pixels_mut().zip(samples::<u8>(300 * 260, 7)) {
        pixel.channels_mut()[3] = alpha;
    }
    for (radius, edges) in [0, 1, 7, 30, MAX_RADIUS]
        .into_iter()
        .flat_map(|radius| [(radius, Edges::Zero), (radius, Edges::Clip)])
    {
        let filter = MedianFilter::new(radius).unwrap().edges(edges);
        let mut expected = image.clone();
        filter.apply(&mut expected);
        for (gpu, name) in [(&*GPU, "default"), (&*WITHOUT_SUBGROUPS, "subgroup-less")] {
            let actual = filter_texture(gpu, &filter, &image);
            let wrong = expected
                .pixels()
                .zip(actual.pixels())
                .filter(|(e, a)| e != a)
                .count();
            assert_eq!(
                wrong, 0,
                "{wrong} pixels differ on the {name} device at radius {radius}, {edges:?} edges"
            );
        }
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
