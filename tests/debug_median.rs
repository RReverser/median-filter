use color_backtrace::{BacktracePrinter, default_output_stream};
use image::GrayImage;
use median_filter::{median_filter, median_filter_cpp_rs};

#[test]
fn test_debug_median() {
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

    let w = 6;
    let h = 6;
    let radius = 3;

    let test_img = GrayImage::from_fn(w, h, |x, y| image::Luma([(x + y * w) as u8]));

    println!("Test image:");
    for y in 0..h {
        for x in 0..w {
            print!("{:3} ", test_img.get_pixel(x, y)[0]);
        }
        println!();
    }

    println!("\nTesting with radius: {}", radius);

    // Test C++ implementation
    println!("\n--- C++ Implementation ---");
    let cpp_result = median_filter_cpp_rs(&test_img, radius);
    println!(
        "C++ output ({}x{}):",
        cpp_result.width(),
        cpp_result.height()
    );
    for y in 0..cpp_result.height() {
        for x in 0..cpp_result.width() {
            print!("{:3} ", cpp_result.get_pixel(x, y)[0]);
        }
        println!();
    }

    // Test Rust implementation
    println!("\n--- Rust Implementation ---");
    let rust_result = median_filter(&test_img, radius);
    println!(
        "Rust output ({}x{}):",
        rust_result.width(),
        rust_result.height()
    );
    for y in 0..rust_result.height() {
        for x in 0..rust_result.width() {
            print!("{:3} ", rust_result.get_pixel(x, y)[0]);
        }
        println!();
    }

    // Compare results
    // println!("\n--- Comparison ---");
    // let mut matches = 0;
    // let mut mismatches = 0;
    // for y in 0..rust_result.height() {
    //     for x in 0..rust_result.width() {
    //         let rust_val = rust_result.get_pixel(x, y)[0];
    //         let cpp_val = cpp_result.get_pixel(x, y)[0];
    //         if rust_val == cpp_val {
    //             matches += 1;
    //         } else {
    //             mismatches += 1;
    //             println!(
    //                 "Mismatch at ({}, {}): Rust={}, C++={}",
    //                 x, y, rust_val, cpp_val
    //             );
    //         }
    //     }
    // }
    // println!("Matches: {}, Mismatches: {}", matches, mismatches);
    // assert_eq!(
    //     mismatches, 0,
    //     "Found {} mismatches between Rust and C++ implementations",
    //     mismatches
    // );
}
