use image::{GrayImage, Luma};

pub fn median_filter(img: &GrayImage, radius: u32) -> GrayImage {
    let (w, h) = img.dimensions();
    let diameter = 2usize * (radius as usize) + 1usize;
    let mut out = GrayImage::new(w, h);

    if w == 0 || h == 0 {
        return out;
    }
    // If the window doesn't fully fit anywhere, do nothing (matches C++ behavior)
    if w < diameter as u32 || h < diameter as u32 {
        return out;
    }

    // naive median computation that matches the C++ behavior: only writes pixels
    // where the full window fits (i.e., x in [0, W-diameter], y in [0, H-diameter]).
    for y in 0..=h.saturating_sub(diameter as u32) {
        for x in 0..=w.saturating_sub(diameter as u32) {
            let mut window: Vec<u8> = Vec::with_capacity(diameter * diameter);
            for yy in 0..diameter {
                for xx in 0..diameter {
                    let px = img.get_pixel(x + xx as u32, y + yy as u32)[0];
                    window.push(px);
                }
            }
            window.sort_unstable();
            let median = window[window.len() / 2];
            out.put_pixel(x, y, Luma([median]));
        }
    }
    out
}

pub mod ffi {
    use image::GrayImage;

    #[link(name = "wavelet_matrix_cpp")]
    unsafe extern "C" {
        // signature defined in wavelet_wrapper.cpp
        fn median_filter_cpp(
            src: *const u8,
            dst: *mut u8,
            W: u32,
            H: u32,
            src_step: u32,
            dst_step: u32,
            radius: u32,
        );
    }

    pub fn median_filter_cpp_rs(img: &GrayImage, radius: u32) -> GrayImage {
        let (w, h) = img.dimensions();
        let src_step = w;
        let dst_step = w;
        let mut out = GrayImage::new(w, h);

        // pass raw pointers to C++
        let src_buf = img.as_raw();
        let dst_buf = out.as_mut();

        unsafe {
            let src_ptr = src_buf.as_ptr();
            let dst_ptr = dst_buf.as_mut_ptr();
            // call C++ implementation
            median_filter_cpp(src_ptr, dst_ptr, w, h, src_step, dst_step, radius);
        }
        out
    }
}

pub use ffi::median_filter_cpp_rs;
