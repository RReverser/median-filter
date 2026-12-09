//! JavaScript bindings, for `wasm32` builds.
//!
//! `js/index.js` wraps these for use from a page: it runs them on a Web
//! Worker, after starting the thread pool there. Threads need atomics, so
//! the module is built with nightly Rust, which rebuilds the standard library
//! with the target features `.cargo/config.toml` sets, and pages that use it
//! need cross-origin isolation. `pnpm build` builds it with and without
//! relaxed SIMD, and the wrapper loads whichever the engine supports.

use crate::{Edges, MAX_RADIUS, MedianFilter};
use image::Rgba;
use js_sys::Uint8ClampedArray;
use wasm_bindgen::prelude::*;
use web_sys::ImageData;

#[cfg(target_os = "unknown")]
pub use wasm_bindgen_rayon::init_thread_pool;

/// Rows of the image copied into the module's memory, and filtered, at a
/// time.
const STRIP_ROWS: u32 = 16;

/// The largest radius `percentileFilter` accepts.
#[wasm_bindgen(js_name = maxRadius)]
#[must_use]
#[expect(
    clippy::missing_const_for_fn,
    reason = "`wasm_bindgen` can't export a `const fn`"
)]
pub fn max_radius() -> u32 {
    MAX_RADIUS
}

/// Applies a circular-window percentile filter of `radius` to the red, green
/// and blue of `image`, and keeps its alpha. Returns a new `ImageData`.
///
/// Each channel's pixels are replaced, on their own, with the value at
/// `percentile` of that channel's values in the circle around them that are
/// in the image: 0.0 for the smallest, 0.5 for the median and 1.0 for the
/// largest.
///
/// Copies the image into the module's memory a strip of rows at a time, and
/// the rows each strip finishes out of it, while the threads filter.
///
/// # Errors
///
/// Throws if `radius` is above the largest the filter supports, or if
/// `percentile` is outside `0.0..=1.0` or NaN.
#[wasm_bindgen(js_name = percentileFilter)]
pub fn percentile_filter_image_data(
    image: &ImageData,
    radius: u32,
    percentile: f32,
) -> Result<ImageData, JsValue> {
    let (width, height) = (image.width(), image.height());
    // The array itself, which `ImageData::data` would copy into the
    // module's memory whole.
    let input: Uint8ClampedArray = js_sys::Reflect::get(image, &"data".into())?.unchecked_into();
    let len = width * height * 4;
    if input.length() < len {
        return Err(JsError::new("`ImageData` holds fewer pixels than its size").into());
    }
    let filter = MedianFilter::new(radius)
        .and_then(|filter| filter.percentile(percentile))
        .map_err(JsError::from)?
        .edges(Edges::Clip);
    let mut filter = filter.strips::<Rgba<u8>>(width, height, STRIP_ROWS);
    let output = Uint8ClampedArray::new_with_length(len);
    // Where the next strip comes from in the input, and the next finished
    // row goes in the output: rows finish in order.
    let (mut given, mut at) = (0, 0);
    while let Some(mut strip) = filter.next_strip() {
        #[expect(clippy::cast_possible_truncation, reason = "within the image's length")]
        let end = given + strip.len() as u32;
        input.subarray(given, end).copy_to(&mut strip);
        given = end;
        for run in strip.commit().runs() {
            #[expect(clippy::cast_possible_truncation, reason = "within the image's length")]
            let end = at + run.len() as u32;
            output.subarray(at, end).copy_from(run);
            at = end;
        }
    }
    ImageData::new_with_js_u8_clamped_array_and_sh(&output, width, height)
}
