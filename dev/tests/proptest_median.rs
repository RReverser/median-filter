use color_backtrace::BacktracePrinter;
use color_backtrace::default_output_stream;
use image::ImageBuffer;
use image::Luma;
use image::Primitive;
use median_filter::{FilterError, MedianFilter, median_filter};
use median_filter_dev::ffi;
use proptest::prelude::*;
use proptest::property_test;
use std::fmt;
use std::fmt::Debug;

#[derive(PartialEq)]
struct PrintableImg<T: Primitive>(ImageBuffer<Luma<T>, Vec<T>>);

impl<T: Primitive + Debug> fmt::Debug for PrintableImg<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for row in self.0.rows() {
            writeln!(f)?;
            for pixel in row {
                pixel[0].fmt(f)?;
            }
        }
        Ok(())
    }
}

fn random_img<T: Primitive + Debug>(max_size: u32) -> impl Strategy<Value = PrintableImg<T>> {
    (0u32..=max_size, 0u32..=max_size).prop_flat_map(|(width, height)| {
        proptest::collection::vec(
            proptest::bool::ANY.prop_map(|b| if b { T::zero() } else { T::one() }),
            (width * height) as usize,
        )
        .prop_map(move |pixels| PrintableImg(ImageBuffer::from_vec(width, height, pixels).unwrap()))
    })
}

#[ctor::ctor(unsafe)]
fn init() {
    tracing_subscriber::fmt::init();

    BacktracePrinter::default()
        .add_frame_filter(Box::new(|frames| {
            // only preserve my own frames
            frames.retain(|frame| !frame.is_dependency_code());
        }))
        .install(default_output_stream());
}

// Forwarded solution with a 64-aligned ordinal used to over-count a whole block.
#[test]
fn regression_aligned_forwarded_pivot_u16() {
    let rows: Vec<&str> = include_str!("aligned_pivot_74x97_r33.txt")
        .lines()
        .collect();
    let (width, height) = (rows[0].len() as u32, rows.len() as u32);
    let pixels = rows
        .iter()
        .flat_map(|row| row.bytes().map(|b| u16::from(b - b'0')))
        .collect();
    let img = PrintableImg(ImageBuffer::<Luma<u16>, _>::from_vec(width, height, pixels).unwrap());
    let cpp = ffi::percentile_filter_u16(&img.0, 33, 0.5);
    let mut rust = img.0.clone();
    median_filter(&mut rust, 33).unwrap();
    assert_eq!(PrintableImg(rust), PrintableImg(cpp));
}

// A solution forwarded between tiles must keep its rank among equal pixels,
// which an unstable sort broke for the largest (256x256) tiles. Unlike the
// random images below, this one is larger than the window, so the result
// isn't just the zero padding.
#[test]
fn regression_forwarded_ties_in_full_tile() {
    let img = image::open("examples/rincon.png").unwrap().to_luma8();
    let img = image::imageops::crop_imm(&img, 700, 700, 160, 160).to_image();
    let cpp = ffi::percentile_filter_u8(&img, 96, 0.5);
    let mut rust = img.clone();
    median_filter(&mut rust, 96).unwrap();
    assert!(rust == cpp);
}

// Percentiles other than the median through whole tiles of a photo, which
// the small random images below don't reach.
#[test]
fn photo_percentiles() {
    let img = image::open("examples/rincon.png").unwrap();
    let u8_img = image::imageops::crop_imm(&img.to_luma8(), 600, 900, 400, 300).to_image();
    let u16_img = image::imageops::crop_imm(&img.to_luma16(), 600, 900, 400, 300).to_image();
    for radius in [3, 20, 60] {
        for percentile in [0.0, 0.1, 0.25, 0.9, 1.0] {
            let filter = MedianFilter::new(radius)
                .unwrap()
                .percentile(percentile)
                .unwrap();
            let cpp = ffi::percentile_filter_u8(&u8_img, radius, percentile);
            let mut rust = u8_img.clone();
            filter.apply(&mut rust);
            assert!(rust == cpp, "u8, radius {radius}, percentile {percentile}");
            let cpp = ffi::percentile_filter_u16(&u16_img, radius, percentile);
            let mut rust = u16_img.clone();
            filter.apply(&mut rust);
            assert!(rust == cpp, "u16, radius {radius}, percentile {percentile}");
        }
    }
}

/// Percentiles across the whole range, with its ends and the median
/// included as often as the rest.
fn percentile() -> impl Strategy<Value = f32> {
    prop_oneof![Just(0.0), Just(0.5), Just(1.0), 0.0f32..=1.0]
}

// Note: Rust is a port of `fast_isotropic_median_filter_simple.cc`, but the
// reference here is the full C++ implementation. The two only differ in how
// ordinals are quantized: the full one switches `u8` images to 16-bit ordinals
// above radius 36 (Rust: 32), which affects speed but not the output.
#[property_test]
fn test_u8(
    #[strategy = random_img(100)] img: PrintableImg<u8>,
    #[strategy = 1u32..=100] radius: u32,
    #[strategy = percentile()] percentile: f32,
) {
    let cpp = ffi::percentile_filter_u8(&img.0, radius, percentile);
    let mut rust = img.0.clone();
    let filter = MedianFilter::new(radius)
        .unwrap()
        .percentile(percentile)
        .unwrap();
    filter.apply(&mut rust);
    prop_assert_eq!(PrintableImg(rust), PrintableImg(cpp));
}

#[property_test]
fn test_u16(
    #[strategy = random_img(100)] img: PrintableImg<u16>,
    #[strategy = 1u32..=100] radius: u32,
    #[strategy = percentile()] percentile: f32,
) {
    let cpp = ffi::percentile_filter_u16(&img.0, radius, percentile);
    let mut rust = img.0.clone();
    let filter = MedianFilter::new(radius)
        .unwrap()
        .percentile(percentile)
        .unwrap();
    filter.apply(&mut rust);
    prop_assert_eq!(PrintableImg(rust), PrintableImg(cpp));
}

#[test]
fn rejects_radius_above_maximum() {
    let img = ImageBuffer::<Luma<u8>, _>::new(4, 4);
    assert!(median_filter(&mut img.clone(), median_filter::MAX_RADIUS).is_ok());
    assert_eq!(
        median_filter(&mut img.clone(), median_filter::MAX_RADIUS + 1).err(),
        Some(FilterError::RadiusTooLarge)
    );
}

#[test]
fn rejects_percentile_outside_unit_range() {
    let filter = MedianFilter::new(1).unwrap();
    for percentile in [0.0, 1.0] {
        assert!(filter.clone().percentile(percentile).is_ok());
    }
    for percentile in [-0.01, 1.01, f32::NAN] {
        assert_eq!(
            filter.clone().percentile(percentile).err(),
            Some(FilterError::InvalidPercentile)
        );
    }
}
