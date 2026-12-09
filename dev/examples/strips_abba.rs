//! Times `MedianFilter::strips` against `MedianFilter::apply` to the whole
//! image on `rincon.png`, in ABBA order, and the peak memory each allocates.
//!
//! Each run decodes the image from a PNG or JPEG in memory, of the pixel type
//! it filters, and reads every filtered row, as an encoder would. Whole
//! image: the file is decoded into a buffer of the whole image, which is
//! filtered. Strips: the file's rows are decoded straight into each strip,
//! which is committed, and the rows it finishes read.
//!
//! Run with `cargo run --release --example strips_abba [rounds]`.

use median_filter::MedianFilter;
use peak_alloc::PeakAlloc;
use std::hint::black_box;
use std::io::Cursor;
use std::time::{Duration, Instant};
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;
use zune_jpeg::{JpegDecoder, ScanlineReadStatus};

#[global_allocator]
static PEAK_ALLOC: PeakAlloc = PeakAlloc;

/// Runs `f`, and returns its result, time, and the most it allocated at once
/// beyond what was allocated before.
fn measure<T>(f: impl FnOnce() -> T) -> (T, Duration, usize) {
    let base = PEAK_ALLOC.current_usage();
    PEAK_ALLOC.reset_peak_usage();
    let start = Instant::now();
    let result = f();
    let time = start.elapsed();
    (result, time, PEAK_ALLOC.peak_usage() - base)
}

fn sum<C: Copy + Into<u64>>(row: &[C]) -> u64 {
    row.iter().map(|&c| c.into()).sum()
}

fn median<T: Ord + Copy>(mut values: Vec<T>) -> T {
    values.sort_unstable();
    values[values.len() / 2]
}

/// The subpixels of decoded rows, which a PNG stores big-endian, in native
/// order.
fn from_be<C: bytemuck::Pod>(subpixels: &mut [C]) {
    if size_of::<C>() == 2 {
        for subpixel in bytemuck::cast_slice_mut::<_, u16>(subpixels) {
            *subpixel = u16::from_be(*subpixel);
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Format {
    Png,
    Jpeg,
}

impl Format {
    const fn image_format(self) -> image::ImageFormat {
        match self {
            Self::Png => image::ImageFormat::Png,
            Self::Jpeg => image::ImageFormat::Jpeg,
        }
    }
}

/// A JPEG decoder of `jpeg` that outputs `channels` channels.
fn jpeg_decoder(jpeg: &[u8], channels: usize) -> JpegDecoder<Cursor<&[u8]>> {
    let colorspace = if channels == 1 {
        ColorSpace::Luma
    } else {
        ColorSpace::RGB
    };
    let options = DecoderOptions::default().jpeg_set_out_colorspace(colorspace);
    JpegDecoder::new_with_options(Cursor::new(jpeg), options)
}

/// Decodes all of `file`, of `format` and `channels` channels, into
/// `pixels`.
fn decode<C: bytemuck::Pod>(format: Format, file: &[u8], channels: usize, pixels: &mut [C]) {
    match format {
        Format::Png => {
            let mut reader = png::Decoder::new(Cursor::new(file)).read_info().unwrap();
            reader.next_frame(bytemuck::cast_slice_mut(pixels)).unwrap();
            from_be(pixels);
        }
        Format::Jpeg => {
            jpeg_decoder(file, channels)
                .decode_into(bytemuck::cast_slice_mut(pixels))
                .unwrap();
        }
    }
}

/// Calls `f` with a function that decodes the next rows of `file`, of
/// `format` and `channels` channels, into the slice it is given, which holds
/// whole rows of `row_len` subpixels.
fn decode_rows<C: bytemuck::Pod, R>(
    format: Format,
    file: &[u8],
    channels: usize,
    row_len: usize,
    f: impl FnOnce(&mut dyn FnMut(&mut [C])) -> R,
) -> R {
    match format {
        Format::Png => {
            let mut reader = png::Decoder::new(Cursor::new(file)).read_info().unwrap();
            f(&mut |rows| {
                for row in rows.chunks_mut(row_len) {
                    reader.read_row(bytemuck::cast_slice_mut(row)).unwrap();
                    from_be(row);
                }
            })
        }
        Format::Jpeg => {
            let mut decoder = jpeg_decoder(file, channels);
            let mut scanlines = decoder.scanline_output();
            let row_bytes = row_len * size_of::<C>();
            f(&mut |rows| {
                let mut rows = bytemuck::cast_slice_mut::<_, u8>(rows);
                while !rows.is_empty() {
                    match scanlines.read_scanlines(rows, row_bytes).unwrap() {
                        ScanlineReadStatus::RowsProcessed { rows: read } => {
                            rows = &mut rows[read * row_bytes..];
                        }
                        _ => panic!("the JPEG ends before its last row"),
                    }
                }
            })
        }
    }
}

macro_rules! compare {
    ($format:expr, $name:literal, $P:ty, $image:expr, $rounds:expr) => {{
        type P = $P;
        let format: Format = $format;
        let image = $image;
        let (width, height) = image.dimensions();
        let row_len = image.as_raw().len() / height as usize;
        let channels = row_len / width as usize;
        let mut file = Vec::new();
        image
            .write_to(&mut Cursor::new(&mut file), format.image_format())
            .unwrap();
        drop(image);
        let name = format!("{} {}", format.image_format().extensions_str()[0], $name);
        for radius in [3, 5, 10, 25, 50, 100] {
            let filter = MedianFilter::new(radius).unwrap();
            let a = || {
                let mut pixels = vec![Default::default(); row_len * height as usize];
                decode(format, &file, channels, &mut pixels);
                let mut image = image::ImageBuffer::<P, _>::from_raw(width, height, pixels).unwrap();
                filter.apply(&mut image);
                image.chunks(row_len).map(sum).sum::<u64>()
            };
            let b = || {
                decode_rows(format, &file, channels, row_len, |decode| {
                    let mut filter = filter.strips::<P>(width, height);
                    let mut total = 0;
                    loop {
                        let mut strip = filter.next_strip();
                        if strip.height() == 0 {
                            break;
                        }
                        decode(&mut strip);
                        for rows in filter.commit().wait() {
                            total += sum(&rows);
                        }
                    }
                    total
                })
            };
            // Warm-up, and the check that both give the same pixels.
            assert_eq!(black_box(a()), black_box(b()), "{name} r={radius}");
            let (mut times_a, mut times_b) = (Vec::new(), Vec::new());
            let (mut peak_a, mut peak_b) = (0, 0);
            for _ in 0..$rounds {
                for run_a in [true, false, false, true] {
                    let (_, time, peak) = if run_a {
                        measure(|| black_box(a()))
                    } else {
                        measure(|| black_box(b()))
                    };
                    if run_a {
                        times_a.push(time);
                        peak_a = peak_a.max(peak);
                    } else {
                        times_b.push(time);
                        peak_b = peak_b.max(peak);
                    }
                }
            }
            let (a, b) = (median(times_a), median(times_b));
            println!(
                "{name:<13} r={radius:<3} whole {:>7.1} ms {:>6.1} MiB | strips {:>7.1} ms {:>6.2} MiB | strips/whole {:.3}",
                a.as_secs_f64() * 1e3,
                peak_a as f64 / 1048576.0,
                b.as_secs_f64() * 1e3,
                peak_b as f64 / 1048576.0,
                b.as_secs_f64() / a.as_secs_f64(),
            );
        }
    }};
}

fn main() {
    let mut args = std::env::args().skip(1);
    let rounds: usize = args.next().map_or(10, |s| s.parse().unwrap());
    let rincon = image::open(concat!(env!("CARGO_MANIFEST_DIR"), "/examples/rincon.png")).unwrap();
    println!(
        "{}×{}, {rounds} ABBA rounds, {} threads, medians",
        rincon.width(),
        rincon.height(),
        rayon::current_num_threads()
    );
    compare!(
        Format::Png,
        "Luma<u8>",
        image::Luma<u8>,
        rincon.to_luma8(),
        rounds
    );
    compare!(
        Format::Png,
        "Luma<u16>",
        image::Luma<u16>,
        rincon.to_luma16(),
        rounds
    );
    compare!(
        Format::Png,
        "Rgb<u8>",
        image::Rgb<u8>,
        rincon.to_rgb8(),
        rounds
    );
    compare!(
        Format::Jpeg,
        "Luma<u8>",
        image::Luma<u8>,
        rincon.to_luma8(),
        rounds
    );
    compare!(
        Format::Jpeg,
        "Rgb<u8>",
        image::Rgb<u8>,
        rincon.to_rgb8(),
        rounds
    );
}
