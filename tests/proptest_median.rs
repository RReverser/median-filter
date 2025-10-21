use color_backtrace::BacktracePrinter;
use color_backtrace::default_output_stream;
use image::GrayImage;
use median_filter::ffi::median_filter_cpp_rs;
use median_filter::median_filter;
use proptest::prelude::*;
use proptest::property_test;
use std::fmt;

#[derive(PartialEq)]
struct PrintableImg(GrayImage);

impl fmt::Debug for PrintableImg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for row in self.0.rows() {
            writeln!(f)?;
            for pixel in row {
                write!(f, "{:02X} ", pixel[0])?;
            }
        }
        Ok(())
    }
}

fn random_img(max_width: u32, max_height: u32) -> impl Strategy<Value = PrintableImg> {
    (0u32..=max_width, 0u32..=max_height).prop_flat_map(|(width, height)| {
        proptest::collection::vec(proptest::num::u8::ANY, (width * height) as usize).prop_map(
            move |pixels| PrintableImg(GrayImage::from_vec(width, height, pixels).unwrap()),
        )
    })
}

#[ctor::ctor]
fn init() {
    BacktracePrinter::default()
        .add_frame_filter(Box::new(|frames| {
            // only preserve my own frames
            frames.retain(|frame| {
                frame
                    .filename
                    .as_deref()
                    .is_some_and(|f| f.starts_with(env!("CARGO_MANIFEST_DIR")))
            });
        }))
        .install(default_output_stream());
}

#[property_test]
fn prop_median_filter_matches_cpp(
    #[strategy = random_img(5, 5)] img: PrintableImg,
    #[strategy = 0u32..=5] radius: u32,
) {
    let cpp = median_filter_cpp_rs(&img.0, radius);
    let rust = median_filter(&img.0, radius);
    prop_assert_eq!(PrintableImg(rust), PrintableImg(cpp));
}
