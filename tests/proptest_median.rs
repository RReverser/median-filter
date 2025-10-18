use image::{GrayImage, Luma};
use median_filter::ffi::median_filter_cpp_rs;
use median_filter::median_filter;
use proptest::prelude::*;

proptest! {
    #[test]
    fn prop_median_filter_matches_cpp(
        (w, h) in (1u32..=9, 1u32..=9),
        radius in 0u32..=4,
        pixels in proptest::collection::vec(0u8..=255, 1..=81)
    ) {
        let mut img = GrayImage::new(w, h);
        for (i, p) in pixels.iter().enumerate().take((w*h) as usize) {
            let x = (i as u32) % w;
            let y = (i as u32) / w;
            if y < h {
                img.put_pixel(x, y, Luma([*p]));
            }
        }
        let rust = median_filter(&img, radius);
        let cpp = median_filter_cpp_rs(&img, radius);
        if rust != cpp {
            println!("Rust output:");
            for y in 0..h {
                for x in 0..w {
                    print!("{:3} ", rust.get_pixel(x, y)[0]);
                }
                println!();
            }
            println!("C++ output:");
            for y in 0..h {
                for x in 0..w {
                    print!("{:3} ", cpp.get_pixel(x, y)[0]);
                }
                println!();
            }
        }
        prop_assert_eq!(rust, cpp);
    }
}
