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
use std::iter::zip;
use wasm_bindgen::{Clamped, prelude::*};
use web_sys::ImageData;
use wide::u8x16;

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
    // The channels are split out of whole pixels and back, and filtered
    // side by side in between.
    let [red, green, blue, alpha] = split_channels(&rgba);
    let [red, green, blue] = [red, green, blue]
        .into_par_iter()
        .map(|plane| {
            let plane = GrayImage::from_raw(width, height, plane).expect("size checked above");
            median_filter(&plane, radius).map(GrayImage::into_raw)
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(JsError::from)?
        .try_into()
        .expect("three channels");
    join_channels(&mut rgba, [&red, &green, &blue, &alpha]);
    // Copied out of the module's memory first: `ImageData` keeps the array
    // it is given, and a view into memory that Rust frees on return would
    // be overwritten by the next allocation.
    let rgba = Uint8ClampedArray::from(rgba.as_slice());
    ImageData::new_with_js_u8_clamped_array_and_sh(&rgba, width, height)
}

/// Sixteen pixels' worth of bytes, in four vectors.
type Block = [u8x16; 4];

/// Interleaves the first vector with the third, and the second with the
/// fourth. Indexing a block's bytes with six bits, vector then lane, this
/// rotates each byte's index left by one bit, so twice takes the channels'
/// bytes into pixels and four times takes pixels' bytes into channels.
/// LLVM forms no better shuffles for wasm from plain code, which it
/// vectorizes into a byte at a time.
fn interleave([first, second, third, fourth]: Block) -> Block {
    [
        u8x16::unpack_low(first, third),
        u8x16::unpack_high(first, third),
        u8x16::unpack_low(second, fourth),
        u8x16::unpack_high(second, fourth),
    ]
}

/// The red, green, blue and alpha of the pixels in `rgba`, each in order.
fn split_channels(rgba: &[u8]) -> [Vec<u8>; 4] {
    let mut channels: [Vec<u8>; 4] = std::array::from_fn(|_| vec![0; rgba.len() / 4]);
    let (blocks, pixels) = rgba.as_chunks::<64>();
    let [red, green, blue, alpha] = channels
        .each_mut()
        .map(|channel| channel.as_chunks_mut::<16>());
    let vectors = zip(zip(red.0, green.0), zip(blue.0, alpha.0));
    for (block, ((red, green), (blue, alpha))) in zip(blocks, vectors) {
        let block = bytemuck::must_cast(*block);
        [*red, *green, *blue, *alpha] =
            bytemuck::must_cast(interleave(interleave(interleave(interleave(block)))));
    }
    let values = zip(zip(red.1, green.1), zip(blue.1, alpha.1));
    for (&[pixel_red, pixel_green, pixel_blue, pixel_alpha], ((red, green), (blue, alpha))) in
        zip(pixels.as_chunks::<4>().0, values)
    {
        [*red, *green, *blue, *alpha] = [pixel_red, pixel_green, pixel_blue, pixel_alpha];
    }
    channels
}

/// Writes `channels`, as `split_channels` returns them, back into `rgba`.
fn join_channels(rgba: &mut [u8], channels: [&[u8]; 4]) {
    let (blocks, pixels) = rgba.as_chunks_mut::<64>();
    let [red, green, blue, alpha] = channels.map(<[u8]>::as_chunks::<16>);
    let vectors = zip(zip(red.0, green.0), zip(blue.0, alpha.0));
    for (block, ((red, green), (blue, alpha))) in zip(blocks, vectors) {
        let channels = [red, green, blue, alpha].map(|&bytes| u8x16::new(bytes));
        *block = bytemuck::must_cast(interleave(interleave(channels)));
    }
    let values = zip(zip(red.1, green.1), zip(blue.1, alpha.1));
    for (pixel, ((&red, &green), (&blue, &alpha))) in zip(pixels.as_chunks_mut::<4>().0, values) {
        *pixel = [red, green, blue, alpha];
    }
}
