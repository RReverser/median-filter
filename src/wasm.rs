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
use std::panic::AssertUnwindSafe;
use wasm_bindgen::prelude::*;
use web_sys::{
    ImageBitmap, ImageData, OffscreenCanvas, OffscreenCanvasRenderingContext2d,
    WebGl2RenderingContext as Gl,
};

#[cfg(target_os = "unknown")]
pub use wasm_bindgen_rayon::init_thread_pool;

/// The largest radius the filters accept.
#[wasm_bindgen(js_name = maxRadius)]
#[must_use]
#[expect(
    clippy::missing_const_for_fn,
    reason = "`wasm_bindgen` can't export a `const fn`"
)]
pub fn max_radius() -> u32 {
    MAX_RADIUS
}

/// The filter of `radius` and `percentile` the exports apply.
fn filter(radius: u32, percentile: f32) -> Result<MedianFilter, JsValue> {
    Ok(MedianFilter::new(radius)
        .and_then(|filter| filter.percentile(percentile))
        .map_err(JsError::from)?
        .edges(Edges::Clip))
}

/// Filters an image of `width` by `height` RGBA pixels a strip at a time:
/// `read(y, rows, strip)` copies the image's `rows` rows from row `y` into
/// `strip`, or returns a promise that does, which nothing else touches
/// meanwhile, and `write(y, rows)` the filtered ones from the slice it is
/// given, in order.
async fn filter_strips(
    filter: &MedianFilter,
    (width, height): (u32, u32),
    mut read: impl FnMut(u32, u32, &mut [u8]) -> Result<Option<js_sys::Promise>, JsValue>,
    mut write: impl FnMut(u32, u32, &[u8]) -> Result<(), JsValue>,
) -> Result<(), JsValue> {
    // Emscripten's exports unwind a panic into a rejected promise, and need
    // their futures to be unwind-safe: this one is, as the panic drops it,
    // and with it the filter, which nothing then sees.
    AssertUnwindSafe(async move {
        let row_len = width as usize * 4;
        let mut strips = filter.strips::<Rgba<u8>>(width, height);
        // The next row to read, and to write: rows finish in order.
        let (mut given, mut at) = (0, 0);
        while let Some(mut strip) = strips.next_strip() {
            #[expect(clippy::cast_possible_truncation, reason = "within the image's height")]
            let rows = (strip.len() / row_len) as u32;
            if let Some(reading) = read(given, rows, &mut strip)? {
                wasm_bindgen_futures::JsFuture::from(reading).await?;
            }
            given += rows;
            for run in strip.commit().await.runs() {
                #[expect(clippy::cast_possible_truncation, reason = "within the image's height")]
                let rows = (run.len() / row_len) as u32;
                write(at, rows, run)?;
                at += rows;
            }
        }
        Ok(())
    })
    .await
}

/// A view of `slice` in the module's memory, which can be posted to another
/// thread.
fn memory_view(slice: &mut [u8]) -> js_sys::Uint8Array {
    let memory: js_sys::WebAssembly::Memory = wasm_bindgen::memory().unchecked_into();
    // Of the memory's current buffer, as the memory may have grown.
    #[expect(clippy::cast_possible_truncation, reason = "a `wasm32` address")]
    js_sys::Uint8Array::new_with_byte_offset_and_length(
        &memory.buffer(),
        slice.as_mut_ptr() as u32,
        slice.len() as u32,
    )
}

/// Applies a circular-window percentile filter of `radius` to the red, green
/// and blue of an image of `width` by `height` RGBA pixels, and keeps alpha.
///
/// Takes the image a strip of rows at a time and gives back the rows each
/// strip finishes. Each channel's pixels are replaced, on their own, with the value at
/// `percentile` of that channel's values in the circle around them that are
/// in the image: 0.0 for the smallest, 0.5 for the median and 1.0 for the
/// largest.
///
/// `read(y, rows, view)` copies the image's `rows` rows from row `y` into
/// `view`, a view of the module's memory, which can be posted to another
/// thread, and returns a promise that resolves once it has. `write(y, rows,
/// array)` takes the filtered rows from row `y` on, in a `Uint8Array` of
/// their own, in order.
///
/// # Errors
///
/// Throws if `radius` is above the largest the filter supports, if
/// `percentile` is outside `0.0..=1.0` or NaN, or if `read` or `write` does.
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
    let filter = filter(radius, percentile)?;
    filter_strips(
        &filter,
        (width, height),
        |y, rows, strip| {
            let view = memory_view(strip);
            Ok(Some(
                read.call3(&JsValue::UNDEFINED, &y.into(), &rows.into(), &view)?
                    .unchecked_into(),
            ))
        },
        |y, rows, run| {
            let array = js_sys::Uint8Array::from(run);
            write.call3(&JsValue::UNDEFINED, &y.into(), &rows.into(), &array)?;
            Ok(())
        },
    )
    .await
}

/// Filters `canvas` in place, as `percentileFilterStrips` does an image.
///
/// Reads a strip of rows at a time with `getImageData`, and writes the rows
/// each finishes with `putImageData`, so the whole image is never in an
/// `ImageData`.
///
/// # Errors
///
/// Throws as `percentileFilterStrips` does, and if `canvas` has no 2D
/// context.
#[wasm_bindgen(js_name = percentileFilterCanvas)]
#[expect(clippy::future_not_send, reason = "JavaScript runs it on its thread")]
pub async fn percentile_filter_canvas(
    canvas: OffscreenCanvas,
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
            Ok(None)
        },
        |y, rows, run| put_rows(&context, width, y, rows, run),
    )
    .await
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

/// Filters `frame`, a `VideoFrame` such as `ImageDecoder` decodes, as
/// `percentileFilterStrips` does an image, and returns a new `ImageBitmap`.
///
/// Converts a strip of rows at a time to RGBA with `copyTo`, straight into
/// the module's memory, and puts the rows each strip finishes into a canvas
/// with `putImageData`, so the whole image is never in RGBA but in the
/// canvas. Decode `frame` with `premultiplyAlpha: 'none'`.
///
/// # Errors
///
/// Throws as `percentileFilterStrips` does, and if `copyTo` does.
#[wasm_bindgen(js_name = percentileFilterFrame)]
#[expect(clippy::future_not_send, reason = "JavaScript runs it on its thread")]
pub async fn percentile_filter_frame(
    frame: JsValue,
    radius: u32,
    percentile: f32,
) -> Result<ImageBitmap, JsValue> {
    let get = |object: &JsValue, key: &str| js_sys::Reflect::get(object, &key.into());
    let int = |object: &JsValue, key: &str| -> Result<u32, JsValue> {
        #[expect(clippy::cast_possible_truncation, reason = "a size or position")]
        #[expect(clippy::cast_sign_loss, reason = "a size or position")]
        Ok(get(object, key)?.as_f64().unwrap_or_default() as u32)
    };
    let filter = filter(radius, percentile)?;
    let visible = get(&frame, "visibleRect")?;
    let (x, top) = (int(&visible, "x")?, int(&visible, "y")?);
    let (width, height) = (int(&visible, "width")?, int(&visible, "height")?);
    let copy_to: js_sys::Function = get(&frame, "copyTo")?.unchecked_into();
    let canvas = OffscreenCanvas::new(width, height)?;
    let context: OffscreenCanvasRenderingContext2d = canvas
        .get_context("2d")?
        .ok_or_else(|| JsError::new("could not make a 2D canvas"))?
        .unchecked_into();
    // A layout of rows of the image's width, without padding.
    let plane = js_sys::Object::new();
    js_sys::Reflect::set(&plane, &"offset".into(), &0.into())?;
    js_sys::Reflect::set(&plane, &"stride".into(), &(width * 4).into())?;
    let layout = js_sys::Array::of1(&plane);
    filter_strips(
        &filter,
        (width, height),
        |y, rows, strip| {
            let rect = js_sys::Object::new();
            for (key, value) in [("x", x), ("y", top + y), ("width", width), ("height", rows)] {
                js_sys::Reflect::set(&rect, &key.into(), &value.into())?;
            }
            let options = js_sys::Object::new();
            js_sys::Reflect::set(&options, &"rect".into(), &rect)?;
            js_sys::Reflect::set(&options, &"layout".into(), &layout)?;
            js_sys::Reflect::set(&options, &"format".into(), &"RGBA".into())?;
            let view = memory_view(strip);
            Ok(Some(
                copy_to.call2(&frame, &view, &options)?.unchecked_into(),
            ))
        },
        |y, rows, run| put_rows(&context, width, y, rows, run),
    )
    .await?;
    canvas.transfer_to_image_bitmap()
}

/// A size or position as WebGL takes it.
fn gl_int(value: u32) -> i32 {
    i32::try_from(value).expect("within WebGL's limits")
}

/// A WebGL 2 context that draws in hardware, made once and kept to filter
/// bitmaps through.
#[wasm_bindgen]
pub struct WebGl {
    canvas: OffscreenCanvas,
    gl: Gl,
}

#[wasm_bindgen]
impl WebGl {
    /// Makes a context, or returns `undefined` if WebGL 2 is unavailable or
    /// draws in software, which is slower than a canvas.
    ///
    /// # Errors
    ///
    /// Throws if the canvas does.
    pub fn create() -> Result<Option<Self>, JsValue> {
        let canvas = OffscreenCanvas::new(1, 1)?;
        let options = js_sys::Object::new();
        for (option, value) in [
            // As blitting into a multisampled framebuffer can't flip the image.
            ("antialias", false),
            // As the filter's output isn't premultiplied.
            ("premultipliedAlpha", false),
            // Refuses software rendering, where the browser knows of it.
            ("failIfMajorPerformanceCaveat", true),
        ] {
            js_sys::Reflect::set(&options, &option.into(), &value.into())?;
        }
        let Some(gl) = canvas.get_context_with_context_options("webgl2", &options)? else {
            return Ok(None);
        };
        let gl: Gl = gl.unchecked_into();
        Ok((!is_software(&gl)).then_some(Self { canvas, gl }))
    }

    /// Filters `bitmap` as `percentileFilterStrips` does an image, and
    /// returns a new `ImageBitmap`, or `undefined` if the context has been
    /// lost, for the caller to filter `bitmap` some other way, and stop using
    /// it.
    ///
    /// Uploads `bitmap` to a texture, reads a strip of rows at a time from it
    /// with `readPixels` straight into the module's memory, and writes the
    /// rows each strip finishes with `texSubImage2D` straight from it into
    /// another texture, which it draws into the canvas at the end.
    ///
    /// `bitmap`'s colours must not be premultiplied by alpha, as WebGL
    /// uploads an `ImageBitmap` as it is: make it with
    /// `premultiplyAlpha: 'none'`. Calls mustn't overlap, as they share the
    /// context's state: wait for each to settle before the next.
    ///
    /// # Errors
    ///
    /// Throws as `percentileFilterStrips` does.
    #[expect(clippy::future_not_send, reason = "JavaScript runs it on its thread")]
    pub async fn filter(
        &self,
        bitmap: ImageBitmap,
        radius: u32,
        percentile: f32,
    ) -> Result<Option<ImageBitmap>, JsValue> {
        if self.gl.is_context_lost() {
            return Ok(None);
        }
        let filter = filter(radius, percentile)?;
        let (width, height) = (bitmap.width(), bitmap.height());
        self.canvas.set_width(width);
        self.canvas.set_height(height);
        let mut made = Made {
            gl: &self.gl,
            textures: Vec::new(),
            framebuffers: Vec::new(),
        };
        // Unwind-safe, as `filter_strips` is: a panic drops `made`.
        AssertUnwindSafe(filter_webgl(&filter, &mut made, &bitmap, (width, height))).await?;
        self.canvas.transfer_to_image_bitmap().map(Some)
    }
}

/// The textures and framebuffers one filtering makes, deleted when it ends.
struct Made<'a> {
    gl: &'a Gl,
    textures: Vec<web_sys::WebGlTexture>,
    framebuffers: Vec<web_sys::WebGlFramebuffer>,
}

impl Made<'_> {
    /// A framebuffer of a new texture of `w` by `h`, bound to `target`, with
    /// the texture bound to `TEXTURE_2D`.
    fn framebuffer(
        &mut self,
        target: u32,
        (w, h): (i32, i32),
    ) -> Result<web_sys::WebGlFramebuffer, JsValue> {
        let gl = self.gl;
        let texture = gl
            .create_texture()
            .ok_or_else(|| JsError::new("WebGL could not make a texture"))?;
        self.textures.push(texture.clone());
        gl.bind_texture(Gl::TEXTURE_2D, Some(&texture));
        gl.tex_storage_2d(Gl::TEXTURE_2D, 1, Gl::RGBA8, w, h);
        let framebuffer = gl
            .create_framebuffer()
            .ok_or_else(|| JsError::new("WebGL could not make a framebuffer"))?;
        self.framebuffers.push(framebuffer.clone());
        gl.bind_framebuffer(target, Some(&framebuffer));
        gl.framebuffer_texture_2d(
            target,
            Gl::COLOR_ATTACHMENT0,
            Gl::TEXTURE_2D,
            Some(&texture),
            0,
        );
        Ok(framebuffer)
    }
}

impl Drop for Made<'_> {
    fn drop(&mut self) {
        for framebuffer in &self.framebuffers {
            self.gl.delete_framebuffer(Some(framebuffer));
        }
        for texture in &self.textures {
            self.gl.delete_texture(Some(texture));
        }
    }
}

/// Filters `bitmap` of `width` by `height` through `made`'s context, into
/// its canvas.
#[expect(clippy::future_not_send, reason = "JavaScript runs it on its thread")]
async fn filter_webgl(
    filter: &MedianFilter,
    made: &mut Made<'_>,
    bitmap: &ImageBitmap,
    (width, height): (u32, u32),
) -> Result<(), JsValue> {
    let gl = made.gl;
    let (w, h) = (gl_int(width), gl_int(height));
    // The input, read from, and the output, the texture bound last, written
    // to. Row `y` of either is the image's row `y`, from the top.
    made.framebuffer(Gl::READ_FRAMEBUFFER, (w, h))?;
    gl.tex_sub_image_2d_with_u32_and_u32_and_image_bitmap(
        Gl::TEXTURE_2D,
        0,
        0,
        0,
        Gl::RGBA,
        Gl::UNSIGNED_BYTE,
        bitmap,
    )?;
    let output = made.framebuffer(Gl::DRAW_FRAMEBUFFER, (w, h))?;
    filter_strips(
        filter,
        (width, height),
        |y, rows, strip| {
            gl.read_pixels_with_opt_u8_array(
                0,
                gl_int(y),
                w,
                gl_int(rows),
                Gl::RGBA,
                Gl::UNSIGNED_BYTE,
                Some(strip),
            )?;
            Ok(None)
        },
        |y, rows, run| {
            gl.tex_sub_image_2d_with_i32_and_i32_and_u32_and_type_and_opt_u8_array(
                Gl::TEXTURE_2D,
                0,
                0,
                gl_int(y),
                w,
                gl_int(rows),
                Gl::RGBA,
                Gl::UNSIGNED_BYTE,
                Some(run),
            )
        },
    )
    .await?;
    // The output into the canvas, flipped: its first row is at the bottom.
    gl.bind_framebuffer(Gl::READ_FRAMEBUFFER, Some(&output));
    gl.bind_framebuffer(Gl::DRAW_FRAMEBUFFER, None);
    gl.blit_framebuffer(0, 0, w, h, 0, h, w, 0, Gl::COLOR_BUFFER_BIT, Gl::NEAREST);
    Ok(())
}

/// Whether `gl` draws with a software rasterizer that the browser doesn't
/// flag as a performance caveat, such as Chrome's `SwiftShader`.
fn is_software(gl: &Gl) -> bool {
    /// `WEBGL_debug_renderer_info`'s `UNMASKED_RENDERER_WEBGL`.
    const UNMASKED_RENDERER: u32 = 0x9246;
    // Firefox names the renderer in `RENDERER`, and deprecates the extension.
    let parameter = match gl.get_extension("WEBGL_debug_renderer_info") {
        Ok(Some(_)) => UNMASKED_RENDERER,
        _ => Gl::RENDERER,
    };
    let renderer = gl
        .get_parameter(parameter)
        .ok()
        .and_then(|renderer| renderer.as_string())
        .unwrap_or_default();
    [
        "SwiftShader",
        "llvmpipe",
        "softpipe",
        "Microsoft Basic Render Driver",
    ]
    .iter()
    .any(|name| renderer.contains(name))
}
