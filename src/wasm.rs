//! JavaScript bindings, for `wasm32` builds.
//!
//! `js/index.js` wraps these for use from a page: it runs them on a Web
//! Worker, after starting the thread pool there. Threads need atomics, so
//! the module is built with nightly Rust, `-Z build-std=panic_abort,std` and
//! the target features `.cargo/config.toml` sets, and pages that use it
//! need cross-origin isolation. `js/build.sh` builds it with and without
//! relaxed SIMD, and the wrapper loads whichever the engine supports.

use crate::{MAX_RADIUS, median_filter};
use image::RgbaImage;
use js_sys::Uint8ClampedArray;
use wasm_bindgen::{Clamped, prelude::*};
use web_sys::ImageData;

pub use wasm_bindgen_rayon::init_thread_pool;

/// The largest radius `medianFilter` accepts.
#[wasm_bindgen(js_name = maxRadius)]
#[must_use]
#[expect(
    clippy::missing_const_for_fn,
    reason = "`wasm_bindgen` can't export a `const fn`"
)]
pub fn max_radius() -> u32 {
    MAX_RADIUS
}

/// Applies a circular-window median filter of `radius` to the red, green and
/// blue of `image`, each on its own with zeros beyond the edges, and keeps
/// its alpha. Returns the result as a new `ImageData`.
///
/// # Errors
///
/// Throws if `image` holds a different number of pixels than its size says,
/// or if `radius` is above the largest the filter supports.
#[wasm_bindgen(js_name = medianFilter)]
pub fn median_filter_image_data(image: &ImageData, radius: u32) -> Result<ImageData, JsValue> {
    let (width, height) = (image.width(), image.height());
    let Clamped(rgba) = image.data();
    let Some(rgba) = RgbaImage::from_raw(width, height, rgba)
        .filter(|rgba| rgba.len() == 4 * width as usize * height as usize)
    else {
        return Err(
            JsError::new("`ImageData` holds a different number of pixels than its size").into(),
        );
    };
    let filtered = median_filter(&rgba, radius).map_err(JsError::from)?;
    // Copied out of the module's memory first: `ImageData` keeps the array
    // it is given, and a view into memory that Rust frees on return would
    // be overwritten by the next allocation.
    let rgba = Uint8ClampedArray::from(filtered.as_raw().as_slice());
    ImageData::new_with_js_u8_clamped_array_and_sh(&rgba, width, height)
}
