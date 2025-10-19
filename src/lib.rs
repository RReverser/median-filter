use image::{GrayImage, Luma};

mod wavelet;
use crate::wavelet::WM2D;

pub fn median_filter(img: &GrayImage, radius: u32) -> GrayImage {
    let (w_u, h_u) = img.dimensions();
    let w = w_u as usize;
    let h = h_u as usize;
    let mut out = GrayImage::new(w_u, h_u);

    if w == 0 || h == 0 {
        return out;
    }

    // If the full window doesn't fit anywhere, return zeros (matches original C++ behavior)
    let diameter = 2usize * (radius as usize) + 1usize;
    if w < diameter || h < diameter {
        return out;
    }

    // Use WM2D (wavelet-matrix) implementation translated from C++
    let src_buf = img.as_raw();
    let mut wm = WM2D::new();
    wm.construct(src_buf, h, w, w, 8);

    let mut dst_buf = vec![0u8; w * h];
    wm.median_cut_border(radius as usize, &mut dst_buf, w);

    for y in 0..h {
        for x in 0..w {
            out.put_pixel(x as u32, y as u32, Luma([dst_buf[y * w + x]]));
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
