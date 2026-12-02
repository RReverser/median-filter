//! JavaScript bindings, for `wasm32` builds.
//!
//! `js/index.js` wraps these for use from a page: it runs them on a Web
//! Worker, after starting the thread pool there. Threads need atomics, so
//! the module is built with nightly Rust, `-Z build-std=panic_abort,std` and
//! the target features `.cargo/config.toml` sets, and pages that use it
//! need cross-origin isolation. `js/build.sh` builds it with and without
//! relaxed SIMD, and the wrapper loads whichever the engine supports.

use crate::median_filter;
use image::GrayImage;
use js_sys::Uint8ClampedArray;
use rayon::prelude::*;
use std::iter::zip;
use wasm_bindgen::{Clamped, prelude::*};
use web_sys::ImageData;

pub use wasm_bindgen_rayon::init_thread_pool;

/// Applies a circular-window median filter of `radius` to the red, green and
/// blue of `image`, each on its own with zeros beyond the edges, and keeps
/// its alpha. Returns the result as a new `ImageData`.
///
/// # Errors
///
/// Throws if `image` holds a different number of pixels than its size says,
/// or if `radius` is above the largest the filter supports.
///
/// # Panics
///
/// Never: the size is checked before the channels are split out.
#[wasm_bindgen(js_name = medianFilter)]
pub fn median_filter_image_data(image: &ImageData, radius: u32) -> Result<ImageData, JsValue> {
    let (width, height) = (image.width(), image.height());
    let Clamped(mut rgba) = image.data();
    if rgba.len() != 4 * width as usize * height as usize {
        return Err(
            JsError::new("`ImageData` holds a different number of pixels than its size").into(),
        );
    }
    // The channels are independent, so they are filtered side by side.
    let filtered = (0..3)
        .into_par_iter()
        .map(|channel| {
            let plane = rgba.iter().skip(channel).step_by(4).copied().collect();
            let plane = GrayImage::from_raw(width, height, plane).expect("size checked above");
            median_filter(&plane, radius)
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(JsError::from)?;
    for (channel, filtered) in filtered.iter().enumerate() {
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
