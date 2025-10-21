use image::GrayImage;

#[link(name = "fast_median_cpp")]
unsafe extern "C" {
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

#[must_use] 
pub fn median_filter_cpp_rs(img: &GrayImage, radius: u32) -> GrayImage {
    let (w, h) = img.dimensions();
    let src_step = w;
    let dst_step = w;
    let mut out = GrayImage::new(w, h);

    let src_buf = img.as_raw();
    let dst_buf = out.as_mut();

    unsafe {
        let src_ptr = src_buf.as_ptr();
        let dst_ptr = dst_buf.as_mut_ptr();
        median_filter_cpp(src_ptr, dst_ptr, w, h, src_step, dst_step, radius);
    }
    out
}
