//! JavaScript bindings, for `wasm32` builds.
//!
//! `js/index.js` wraps these for use from a page: it runs them on a Web
//! Worker, after starting the thread pool there. Threads need atomics, so
//! the module is built with nightly Rust, `-Z build-std=panic_abort,std` and
//! the target features `.cargo/config.toml` sets, and pages that use it
//! need cross-origin isolation. `js/build.sh` builds it with and without
//! relaxed SIMD, and the wrapper loads whichever the engine supports.

use crate::{MAX_RADIUS, median_filter};
use image::GrayImage;
use js_sys::Uint8ClampedArray;
use rayon::prelude::*;
use std::marker::PhantomData;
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
    // The channels are independent, so they are filtered side by side, and
    // each task writes its own back as soon as it is ready.
    let [red, green, blue, _alpha] = Channel::split(&mut rgba);
    [red, green, blue]
        .into_par_iter()
        .try_for_each(|mut channel| {
            let plane =
                GrayImage::from_raw(width, height, channel.read()).expect("size checked above");
            median_filter(&plane, radius).map(|filtered| channel.write(filtered.as_raw()))
        })
        .map_err(JsError::from)?;
    // Copied out of the module's memory first: `ImageData` keeps the array
    // it is given, and a view into memory that Rust frees on return would
    // be overwritten by the next allocation.
    let rgba = Uint8ClampedArray::from(rgba.as_slice());
    ImageData::new_with_js_u8_clamped_array_and_sh(&rgba, width, height)
}

/// One channel of an RGBA image: every fourth byte, from the channel's own.
/// Its bytes interleave with the other channels', so no slice can hold them
/// apart from the others', but each channel can be read and written on its
/// own thread.
struct Channel<'a> {
    start: *mut u8,
    pixels: usize,
    image: PhantomData<&'a mut [u8]>,
}

// SAFETY: a `Channel` is the only access to its bytes while it lives, as if
// it held a `&mut` to each of them.
unsafe impl Send for Channel<'_> {}

impl<'a> Channel<'a> {
    /// The red, green, blue and alpha of the whole pixels in `rgba`.
    fn split(rgba: &'a mut [u8]) -> [Self; 4] {
        let start = rgba.as_mut_ptr();
        let pixels = rgba.len() / 4;
        std::array::from_fn(|channel| Self {
            start: start.wrapping_add(channel),
            pixels,
            image: PhantomData,
        })
    }

    /// The channel's bytes, in order.
    fn read(&self) -> Vec<u8> {
        // SAFETY: the `pixels` bytes 4 apart from `start` are this channel's
        // and within the image, which `split` borrows for as long as this.
        (0..self.pixels)
            .map(|pixel| unsafe { *self.start.add(4 * pixel) })
            .collect()
    }

    /// Replaces the channel's bytes, in order, with `values`.
    fn write(&mut self, values: &[u8]) {
        for (pixel, &value) in values.iter().take(self.pixels).enumerate() {
            // SAFETY: as in `read`.
            unsafe { *self.start.add(4 * pixel) = value };
        }
    }
}
