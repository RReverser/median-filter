//! Writes the cases `dev/tests/wasm` checks the JavaScript bindings against: RGBA
//! inputs, and each one's native result, with red, green and blue filtered
//! on their own and alpha kept, as `percentileFilter` does. Cases without a
//! percentile check its default, the median.
//!
//! Usage: `cargo run --release --bin wasm_cases -- <directory>`

use image::{GrayImage, Luma};
use median_filter::percentile_filter;
use std::fmt::Write;

/// A fixed pseudo-random sequence.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A plane of pseudo-random bytes, kept to the bits of `mask`.
    fn plane(&mut self, width: u32, height: u32, mask: u8) -> GrayImage {
        GrayImage::from_fn(width, height, |_, _| {
            Luma([(self.next() >> 56) as u8 & mask])
        })
    }
}

fn main() {
    let directory = std::env::args()
        .nth(1)
        .expect("usage: wasm_cases <directory>");
    std::fs::create_dir_all(&directory).unwrap();
    let mut manifest = String::new();
    let mut case = |name: &str, planes: [GrayImage; 4], radius: u32, percentile: Option<f32>| {
        let (width, height) = planes[0].dimensions();
        let interleave = |planes: &[GrayImage; 4]| -> Vec<u8> {
            (0..planes[0].as_raw().len())
                .flat_map(|i| planes.iter().map(move |plane| plane.as_raw()[i]))
                .collect()
        };
        let [red, green, blue, alpha] = &planes;
        let expected = [red, green, blue].map(|plane| {
            let mut plane = plane.clone();
            percentile_filter(&mut plane, radius, percentile.unwrap_or(0.5)).unwrap();
            plane
        });
        let expected = [
            expected[0].clone(),
            expected[1].clone(),
            expected[2].clone(),
            alpha.clone(),
        ];
        std::fs::write(format!("{directory}/{name}.in"), interleave(&planes)).unwrap();
        std::fs::write(format!("{directory}/{name}.out"), interleave(&expected)).unwrap();
        let percentile = percentile.map_or(String::new(), |p| format!(r#", "percentile": {p}"#));
        writeln!(
            manifest,
            r#"  {{"name": "{name}", "width": {width}, "height": {height}, "radius": {radius}{percentile}}},"#
        )
        .unwrap();
    };

    // A photo in red, mirrored in green, with pseudo-random blue and alpha.
    let photo = image::open(concat!(env!("CARGO_MANIFEST_DIR"), "/examples/rincon.png"))
        .unwrap()
        .to_luma8();
    let (width, height) = photo.dimensions();
    let mirrored = GrayImage::from_fn(width, height, |x, y| *photo.get_pixel(width - 1 - x, y));
    let mut random = Random(0x1234_5678);
    let (blue, alpha) = (
        random.plane(width, height, 0xF0),
        random.plane(width, height, 0xFF),
    );
    for radius in [1, 8, 25, 50, 100] {
        let planes = [photo.clone(), mirrored.clone(), blue.clone(), alpha.clone()];
        case(&format!("photo-r{radius}"), planes, radius, None);
    }
    // Other percentiles, the extremes included.
    for percentile in [0.0, 0.1, 0.5, 0.9, 1.0] {
        let planes = [photo.clone(), mirrored.clone(), blue.clone(), alpha.clone()];
        case(
            &format!("photo-r8-p{percentile}"),
            planes,
            8,
            Some(percentile),
        );
    }

    // Pseudo-random images of awkward sizes, so that tiles end in every way.
    let mut random = Random(0x9E37_79B9_7F4A_7C15);
    for (width, height, radius) in [
        (1, 1, 1),
        (3, 7, 2),
        (37, 29, 5),
        (130, 61, 9),
        (257, 255, 20),
        (511, 300, 63),
    ] {
        let planes = [0xFF, 0xF0, 0x80, 0xFF].map(|mask| random.plane(width, height, mask));
        case(
            &format!("random-{width}x{height}-r{radius}"),
            planes,
            radius,
            None,
        );
    }

    manifest.truncate(manifest.trim_end_matches([',', '\n']).len());
    std::fs::write(
        format!("{directory}/manifest.json"),
        format!("[\n{manifest}\n]\n"),
    )
    .unwrap();
}
