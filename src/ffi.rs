use image::{GenericImageView, GrayImage};

#[link(name = "fast_median_cpp")]
unsafe extern "C-unwind" {
    pub(crate) fn median_filter_cpp(
        src: *const u8,
        dst: *mut u8,
        W: u32,
        H: u32,
        src_step: u32,
        dst_step: u32,
        radius: u32,
    );
}

#[must_use]
pub fn median_filter_cpp_rs(img: &GrayImage, radius: u32) -> GrayImage {
    let mut out = img.buffer_like();

    unsafe {
        median_filter_cpp(
            img.as_ptr(),
            out.as_mut_ptr(),
            img.width(),
            img.height(),
            img.width(),
            out.width(),
            radius,
        );
    }
    out
}
