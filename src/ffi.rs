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

    pub(crate) fn ordinal_transform_simple_u8(
        cardinal_input: *const u8,
        ordinal_output: *mut u16,
        sorted_values: *mut u8,
        sorted_coords: *mut u16,
        width: usize,
        height: usize,
        cardinal_stride: usize,
        ordinal_stride: usize,
    );

    pub(crate) fn ordinal_transform_simple_u16(
        cardinal_input: *const u16,
        ordinal_output: *mut u16,
        sorted_values: *mut u16,
        sorted_coords: *mut u16,
        width: usize,
        height: usize,
        cardinal_stride: usize,
        ordinal_stride: usize,
    );

    pub(crate) fn solve_first_pixel_u8(
        ordinal_input: *const u8,
        rank: u16,
        support: usize,
        omnigram: *const u16,
        inset: *const u8,
        ordinal_to_cardinal_lut: *const u8,
        pivot: *mut u8,
        count: *mut u16,
        cardinal_output: *mut u8,
        col: usize,
        input_width: usize,
        input_height: usize,
        output_width: usize,
        output_height: usize,
        ordinal_stride: usize,
        cardinal_stride: usize,
    );

    pub(crate) fn solve_first_pixel_u16(
        ordinal_input: *const u8,
        rank: u16,
        support: usize,
        omnigram: *const u16,
        inset: *const u8,
        ordinal_to_cardinal_lut: *const u16,
        pivot: *mut u8,
        count: *mut u16,
        cardinal_output: *mut u16,
        col: usize,
        input_width: usize,
        input_height: usize,
        output_width: usize,
        output_height: usize,
        ordinal_stride: usize,
        cardinal_stride: usize,
    );

    pub(crate) fn solve_first_row_u8(
        ordinal_input: *const u8,
        rank: u16,
        support: usize,
        omnigram: *const u16,
        inset: *const u8,
        ordinal_to_cardinal_lut: *const u8,
        pivot: *mut u8,
        count: *mut u16,
        cardinal_output: *mut u8,
        input_width: usize,
        input_height: usize,
        output_width: usize,
        output_height: usize,
        ordinal_stride: usize,
        cardinal_stride: usize,
    );

    pub(crate) fn solve_first_row_u16(
        ordinal_input: *const u8,
        rank: u16,
        support: usize,
        omnigram: *const u16,
        inset: *const u8,
        ordinal_to_cardinal_lut: *const u16,
        pivot: *mut u8,
        count: *mut u16,
        cardinal_output: *mut u16,
        input_width: usize,
        input_height: usize,
        output_width: usize,
        output_height: usize,
        ordinal_stride: usize,
        cardinal_stride: usize,
    );

    pub(crate) fn search_up_down(
        col: usize,
        row: usize,
        threshold: usize,
        rank: u16,
        omnigram: *const u16,
        pivot: *mut u8,
        count: *mut u16,
    ) -> u16;

    pub(crate) fn threshold_for_radius(radius: i32) -> i32;

    pub(crate) fn transpose_first_rows_u8(
        ordinal_input: *const u8,
        width: usize,
        height: usize,
        stride: usize,
        radius: i32,
        inset: *const u8,
        inset_length: usize,
        pixels_left: *mut u8,
        pixels_left_length: usize,
        pixels_right: *mut u8,
        pixels_right_length: usize,
    );

    pub(crate) fn transpose_first_rows_u16(
        ordinal_input: *const u16,
        width: usize,
        height: usize,
        stride: usize,
        radius: i32,
        inset: *const u8,
        inset_length: usize,
        pixels_left: *mut u16,
        pixels_left_length: usize,
        pixels_right: *mut u16,
        pixels_right_length: usize,
    );
}

#[must_use]
pub fn median_filter_cpp_rs(img: &GrayImage, radius: u32) -> GrayImage {
    let src = img.as_flat_samples();
    let mut out = img.buffer_like();
    let dst = out.as_flat_samples_mut();

    unsafe {
        median_filter_cpp(
            src.samples.as_ptr(),
            dst.samples.as_mut_ptr(),
            img.width(),
            img.height(),
            img.width(),
            img.width(),
            radius,
        );
    }
    out
}
