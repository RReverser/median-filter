//! JavaScript bindings, for `wasm32` builds.
//!
//! `js/index.js` wraps these for a page to call on its main thread, which
//! they never block: they await the thread pool's work instead. The wrapper
//! does everything it can in JavaScript: it reads each image into the
//! module's memory, and makes `ImageData`s of the rows that come back.
//!
//! The threads need atomics, so the module is built with nightly Rust, which
//! rebuilds the standard library with the target features
//! `.cargo/config.toml` sets, and pages that use it must be cross-origin
//! isolated. `pnpm build` builds it with and without relaxed SIMD, and the
//! wrapper loads whichever the engine supports.

use crate::{Edges, MAX_RADIUS, MedianFilter};
use image::Rgba;
use std::panic::AssertUnwindSafe;
use std::ptr;
use wasm_bindgen::prelude::*;

#[cfg(target_os = "unknown")]
pub use wasm_bindgen_rayon::init_thread_pool;

/// The largest radius the filter accepts.
#[wasm_bindgen(js_name = maxRadius)]
#[must_use]
#[expect(
    clippy::missing_const_for_fn,
    reason = "`wasm_bindgen` can't export a `const fn`"
)]
pub fn max_radius() -> u32 {
    MAX_RADIUS
}

/// A view of `slice` in the module's memory. JavaScript may write through it
/// only if `slice` came from a `&mut`.
fn view(slice: *const [u8]) -> js_sys::Uint8Array {
    let memory: js_sys::WebAssembly::Memory = wasm_bindgen::memory().unchecked_into();
    // Of the memory's current buffer, as the memory may have grown.
    #[expect(clippy::cast_possible_truncation, reason = "a `wasm32` address")]
    js_sys::Uint8Array::new_with_byte_offset_and_length(
        &memory.buffer(),
        slice.cast::<u8>() as u32,
        slice.len() as u32,
    )
}

/// Applies a circular-window percentile filter of `radius` to the red, green
/// and blue of an image of `width` by `height` RGBA pixels, and keeps alpha.
///
/// Each channel is filtered on its own: each pixel's value becomes the value
/// at `percentile` among that channel's values in the circle around it,
/// within the image. 0.0 picks the smallest, 0.5 the median and 1.0 the
/// largest.
///
/// Reads the image a strip of rows at a time, and returns the finished rows,
/// top to bottom, as soon as each strip makes them final:
///
/// - `read(y, rows, view)` must copy `rows` rows of the image, from row `y`,
///   into `view`, or return a promise that does.
/// - `write(view)` must copy a run of finished rows out of `view`.
///
/// Each `view` is of the module's memory, and is only valid until the call
/// returns or its promise settles. If `read` or `write` throws, or the
/// promise rejects, the filter stops and rejects with that error.
///
/// # Errors
///
/// Throws if `radius` is above the largest the filter supports, if
/// `percentile` is outside `0.0..=1.0` or NaN, or as `read` or `write` does.
#[wasm_bindgen(js_name = percentileFilterStrips)]
#[expect(clippy::future_not_send, reason = "JavaScript runs it on its thread")]
pub async fn percentile_filter_strips(
    width: u32,
    height: u32,
    radius: u32,
    percentile: f32,
    read: js_sys::Function,
    write: js_sys::Function,
) -> Result<(), JsValue> {
    let filter = MedianFilter::new(radius)
        .and_then(|filter| filter.percentile(percentile))
        .map_err(JsError::from)?
        .edges(Edges::Clip);
    // Emscripten's exports unwind a panic into a rejected promise, and need
    // their futures to be unwind-safe: this one is, as the panic drops it,
    // and with it the filter, which nothing then sees.
    AssertUnwindSafe(async move {
        let row_len = width as usize * 4;
        let mut strips = filter.strips::<Rgba<u8>>(width, height);
        // The next row to read.
        let mut given = 0;
        loop {
            let strip = strips.next_strip();
            if strip.is_empty() {
                break;
            }
            #[expect(clippy::cast_possible_truncation, reason = "within the image's height")]
            let rows = (strip.len() / row_len) as u32;
            let reading = read.call3(
                &JsValue::UNDEFINED,
                &given.into(),
                &rows.into(),
                &view(ptr::from_mut(strip)),
            )?;
            if let Some(reading) = reading.dyn_ref::<js_sys::Promise>() {
                wasm_bindgen_futures::JsFuture::from(reading.clone()).await?;
            }
            given += rows;
            for run in strips.commit().await.runs() {
                write.call1(&JsValue::UNDEFINED, &view(run))?;
            }
        }
        Ok(())
    })
    .await
}
