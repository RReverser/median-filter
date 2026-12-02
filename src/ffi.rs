use image::{GenericImageView, GrayImage, ImageBuffer, Luma};

#[link(name = "fast_median_cpp")]
unsafe extern "C" {
    fn median_filter_cpp_u8(
        src: *const u8,
        dst: *mut u8,
        W: u32,
        H: u32,
        src_step: u32,
        dst_step: u32,
        radius: u32,
        percentile: f32,
    );

    fn median_filter_cpp_u16(
        src: *const u16,
        dst: *mut u16,
        W: u32,
        H: u32,
        src_step: u32,
        dst_step: u32,
        radius: u32,
        percentile: f32,
    );
}

#[must_use]
pub fn percentile_filter_u8(img: &GrayImage, radius: u32, percentile: f32) -> GrayImage {
    let mut out = img.buffer_like();
    unsafe {
        median_filter_cpp_u8(
            img.as_ptr(),
            out.as_mut_ptr(),
            img.width(),
            img.height(),
            img.width(),
            out.width(),
            radius,
            percentile,
        );
    }
    out
}

#[must_use]
pub fn percentile_filter_u16(
    img: &ImageBuffer<Luma<u16>, Vec<u16>>,
    radius: u32,
    percentile: f32,
) -> ImageBuffer<Luma<u16>, Vec<u16>> {
    let mut out = img.buffer_like();
    unsafe {
        median_filter_cpp_u16(
            img.as_ptr(),
            out.as_mut_ptr(),
            img.width(),
            img.height(),
            img.width(),
            out.width(),
            radius,
            percentile,
        );
    }
    out
}
