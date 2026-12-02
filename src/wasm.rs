//! JavaScript bindings, for `wasm32` builds.

use crate::median_filter;
use image::GrayImage;
use js_sys::Uint8ClampedArray;
use std::iter::zip;
use wasm_bindgen::{Clamped, prelude::*};
use web_sys::ImageData;

/// Applies a circular-window median filter of `radius` to the red, green and
/// blue of `image`, each on its own with zeros beyond the edges, and keeps
/// its alpha. Returns the result as a new `ImageData`.
///
/// # Errors
///
/// Throws if `radius` is above the largest the filter supports.
#[wasm_bindgen(js_name = medianFilter)]
pub fn median_filter_image_data(image: &ImageData, radius: u32) -> Result<ImageData, JsValue> {
    let (width, height) = (image.width(), image.height());
    let Clamped(mut rgba) = image.data();
    for channel in 0..3 {
        let plane = rgba.iter().skip(channel).step_by(4).copied().collect();
        let plane = GrayImage::from_raw(width, height, plane)
            .ok_or_else(|| JsError::new("`ImageData` holds fewer pixels than its size"))?;
        let filtered = median_filter(&plane, radius).map_err(JsError::from)?;
        for (pixel, &value) in zip(rgba.iter_mut().skip(channel).step_by(4), filtered.as_raw()) {
            *pixel = value;
        }
    }
    // Copied out of the module's memory first: `ImageData` keeps the array
    // it is given, and a view into memory that Rust frees on return would
    // be overwritten by the next allocation.
    let rgba = Uint8ClampedArray::from(rgba.as_slice());
    ImageData::new_with_js_u8_clamped_array_and_sh(&rgba, width, height)
}
