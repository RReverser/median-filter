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
use web_sys::{ImageData, OffscreenCanvas, OffscreenCanvasRenderingContext2d};

#[cfg(target_os = "unknown")]
pub use wasm_bindgen_rayon::init_thread_pool;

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

/// The filter of `percentileFilter` and `percentileFilterCanvas`.
fn filter(radius: u32, percentile: f32) -> Result<MedianFilter, JsValue> {
    Ok(MedianFilter::new(radius)
        .and_then(|filter| filter.percentile(percentile))
        .map_err(JsError::from)?
        .edges(Edges::Clip))
}

/// Filters an image of `width` by `height` RGBA pixels a strip at a time:
/// `read(y, rows)` copies the image's `rows` rows from row `y` into the
/// slice it is given, and `write(y, rows)` the filtered ones from the slice
/// it is given, in order.
fn filter_strips(
    filter: &MedianFilter,
    (width, height): (u32, u32),
    mut read: impl FnMut(u32, u32, &mut [u8]) -> Result<(), JsValue>,
    mut write: impl FnMut(u32, u32, &[u8]) -> Result<(), JsValue>,
) -> Result<(), JsValue> {
    let row_len = width as usize * 4;
    let mut filter = filter.strips::<Rgba<u8>>(width, height);
    // The next row to read, and to write: rows finish in order.
    let (mut given, mut at) = (0, 0);
    while let Some(mut strip) = filter.next_strip() {
        #[expect(clippy::cast_possible_truncation, reason = "within the image's height")]
        let rows = (strip.len() / row_len) as u32;
        read(given, rows, &mut strip)?;
        given += rows;
        for run in strip.commit().runs() {
            #[expect(clippy::cast_possible_truncation, reason = "within the image's height")]
            let rows = (run.len() / row_len) as u32;
            write(at, rows, run)?;
            at += rows;
        }
    }
    Ok(())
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
    let filter = filter(radius, percentile)?;
    let (width, height) = (image.width(), image.height());
    // The array itself, which `ImageData::data` would copy into the
    // module's memory whole.
    let input: Uint8ClampedArray = js_sys::Reflect::get(image, &"data".into())?.unchecked_into();
    let row_len = width * 4;
    if input.length() < row_len * height {
        return Err(JsError::new("`ImageData` holds fewer pixels than its size").into());
    }
    let output = Uint8ClampedArray::new_with_length(row_len * height);
    filter_strips(
        &filter,
        (width, height),
        |y, rows, strip| {
            input
                .subarray(y * row_len, (y + rows) * row_len)
                .copy_to(strip);
            Ok(())
        },
        |y, rows, run| {
            output
                .subarray(y * row_len, (y + rows) * row_len)
                .copy_from(run);
            Ok(())
        },
    )?;
    ImageData::new_with_js_u8_clamped_array_and_sh(&output, width, height)
}

/// Filters `canvas` in place, as `percentileFilter` does an `ImageData`.
///
/// Reads a strip of rows at a time with `getImageData`, and writes the rows
/// each finishes with `putImageData`, so the whole image is never in an
/// `ImageData`.
///
/// # Errors
///
/// Throws as `percentileFilter` does, and if `canvas` has no 2D context.
#[wasm_bindgen(js_name = percentileFilterCanvas)]
pub fn percentile_filter_canvas(
    canvas: &OffscreenCanvas,
    radius: u32,
    percentile: f32,
) -> Result<(), JsValue> {
    let filter = filter(radius, percentile)?;
    let context: OffscreenCanvasRenderingContext2d = canvas
        .get_context("2d")?
        .ok_or_else(|| JsError::new("the canvas has no 2D context"))?
        .unchecked_into();
    let (width, height) = (canvas.width(), canvas.height());
    filter_strips(
        &filter,
        (width, height),
        |y, rows, strip| {
            let image =
                context.get_image_data(0.0, f64::from(y), f64::from(width), f64::from(rows))?;
            let data: Uint8ClampedArray =
                js_sys::Reflect::get(&image, &"data".into())?.unchecked_into();
            data.copy_to(strip);
            Ok(())
        },
        |y, rows, run| put_rows(&context, width, y, rows, run),
    )
}

/// Puts `rows` rows of `width` RGBA pixels from `run` into `context` at row
/// `y`.
fn put_rows(
    context: &OffscreenCanvasRenderingContext2d,
    width: u32,
    y: u32,
    rows: u32,
    run: &[u8],
) -> Result<(), JsValue> {
    // A copy out of the module's memory, which `ImageData` can't view, as it
    // is shared.
    #[expect(clippy::cast_possible_truncation, reason = "within the image's length")]
    let data = Uint8ClampedArray::new_with_length(run.len() as u32);
    data.copy_from(run);
    let image = ImageData::new_with_js_u8_clamped_array_and_sh(&data, width, rows)?;
    context.put_image_data(&image, 0.0, f64::from(y))
}
