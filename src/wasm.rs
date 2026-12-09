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
use std::future::{Future, poll_fn};
use std::panic::AssertUnwindSafe;
use std::pin::pin;
use std::ptr;
use std::task::Poll;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;
use web_sys::AbortSignal;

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

/// An `AbortSignal` to stop at, if any.
struct Abort(Option<Listened>);

/// A signal, and a promise that its `abort` event rejects.
struct Listened {
    signal: AbortSignal,
    /// Its `reject` listens for `abort`, and its `resolve` is called once
    /// the signal no longer matters, so that `aborted` frees its callbacks.
    settle: js_sys::PromiseWithResolvers,
    aborted: JsFuture,
}

impl Abort {
    fn new(signal: Option<AbortSignal>) -> Result<Self, JsValue> {
        let Some(signal) = signal else {
            return Ok(Self(None));
        };
        if signal.aborted() {
            return Err(signal.reason());
        }
        let settle = js_sys::Promise::with_resolvers();
        signal.add_event_listener_with_callback("abort", settle.reject().unchecked_ref())?;
        Ok(Self(Some(Listened {
            aborted: settle.promise().into(),
            signal,
            settle,
        })))
    }

    /// Fails with the signal's reason once it has aborted.
    fn check(&self) -> Result<(), JsValue> {
        match &self.0 {
            Some(Listened { signal, .. }) if signal.aborted() => Err(signal.reason()),
            _ => Ok(()),
        }
    }

    /// Awaits `step`, but fails as soon as the signal aborts, and drops it.
    #[expect(clippy::future_not_send, reason = "JavaScript runs it on its thread")]
    async fn or_abort<T>(&mut self, step: impl Future<Output = T>) -> Result<T, JsValue> {
        let mut step = pin!(step);
        poll_fn(|cx| {
            self.check()?;
            if let Poll::Ready(value) = step.as_mut().poll(cx) {
                return Poll::Ready(Ok(value));
            }
            // Only to be woken on `abort`: `check` reads the reason.
            if let Some(Listened { aborted, .. }) = &mut self.0 {
                _ = pin!(aborted).poll(cx);
            }
            Poll::Pending
        })
        .await
    }
}

impl Drop for Abort {
    fn drop(&mut self) {
        if let Some(Listened { signal, settle, .. }) = &self.0 {
            _ = signal
                .remove_event_listener_with_callback("abort", settle.reject().unchecked_ref());
            _ = settle.resolve().call0(&JsValue::UNDEFINED);
        }
    }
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
/// - `output(maxRows)` is called once, before `read`, with the most rows a
///   run of finished rows can have, and must return `write(view)`, which
///   must copy a run of finished rows out of `view`.
///
/// Each `view` is of the module's memory, and is only valid until the call
/// returns or its promise settles. If `read` or `write` throws, or the
/// promise rejects, the filter stops and rejects with that error.
///
/// If `signal` aborts, the filter stops and rejects with its reason: at
/// once while it filters, or once `read`'s promise settles, as that still
/// writes into the module's memory.
///
/// # Errors
///
/// Throws if `radius` is above the largest the filter supports, if
/// `percentile` is outside `0.0..=1.0` or NaN, as `read` or `write` does,
/// or with `signal`'s reason.
#[wasm_bindgen(js_name = percentileFilterStrips)]
#[expect(clippy::future_not_send, reason = "JavaScript runs it on its thread")]
pub async fn percentile_filter_strips(
    width: u32,
    height: u32,
    radius: u32,
    percentile: f32,
    read: js_sys::Function,
    output: js_sys::Function,
    signal: Option<AbortSignal>,
) -> Result<(), JsValue> {
    let filter = MedianFilter::new(radius)
        .and_then(|filter| filter.percentile(percentile))
        .map_err(JsError::from)?
        .edges(Edges::Clip);
    let mut abort = Abort::new(signal)?;
    // Emscripten's exports unwind a panic into a rejected promise, and need
    // their futures to be unwind-safe: this one is, as the panic drops it,
    // and with it the filter, which nothing then sees.
    AssertUnwindSafe(async move {
        // Nothing to read or write, and `ImageData` can't be empty.
        if width == 0 || height == 0 {
            return Ok(());
        }
        let mut strips = filter.strips::<Rgba<u8>>(width, height);
        let write: js_sys::Function = output
            .call1(&JsValue::UNDEFINED, &strips.max_rows().into())?
            .dyn_into()?;
        // The next row to read.
        let mut given = 0;
        loop {
            abort.check()?;
            let strip = strips.next_strip();
            let rows = strip.height();
            if rows == 0 {
                break;
            }
            let reading = read.call3(
                &JsValue::UNDEFINED,
                &given.into(),
                &rows.into(),
                &view(ptr::from_mut(strip.into_raw())),
            )?;
            if let Some(reading) = reading.dyn_ref::<js_sys::Promise>() {
                JsFuture::from(reading.clone()).await?;
            }
            given += rows;
            for rows in abort.or_abort(strips.commit()).await? {
                write.call1(&JsValue::UNDEFINED, &view(rows.into_raw()))?;
            }
        }
        Ok(())
    })
    .await
}

#[cfg(all(feature = "webgpu", target_os = "unknown"))]
thread_local! {
    /// The GPU filter, which `webGpuDevice` makes, on the page's thread,
    /// which a browser's WebGPU objects stay on.
    static GPU: std::cell::OnceCell<&'static crate::webgpu::GpuFilter> =
        const { std::cell::OnceCell::new() };
}

/// Requests a GPU device for `percentileFilterWebGpu`, the first time, and
/// resolves to its `GPUDevice`, which JavaScript configures canvases and
/// makes textures with.
///
/// # Errors
///
/// Rejects if there's no WebGPU adapter or device.
///
/// # Panics
///
/// If wgpu gave the page a device of a backend other than WebGPU, which it
/// has no other of.
#[cfg(all(feature = "webgpu", target_os = "unknown"))]
#[wasm_bindgen(js_name = webGpuDevice)]
#[expect(clippy::future_not_send, reason = "JavaScript runs it on its thread")]
pub async fn web_gpu_device() -> Result<JsValue, JsValue> {
    let gpu = if let Some(gpu) = GPU.with(|gpu| gpu.get().copied()) {
        gpu
    } else {
        let gpu = crate::webgpu::GpuFilter::new()
            .await
            .map_err(JsError::from)?;
        // A call made meanwhile may have set one already.
        GPU.with(|cell| *cell.get_or_init(|| Box::leak(Box::new(gpu))))
    };
    Ok(gpu
        .device()
        .as_webgpu()
        .expect("a browser's device is WebGPU's")
        .clone()
        .into())
}

/// Applies the filter `percentileFilterStrips` applies, on the GPU, from one
/// texture into another, and submits the work: the image never leaves the
/// GPU.
///
/// `source` is a `GPUTexture` of 8-bit RGBA that the filter binds and copies
/// into, and `target` a canvas's current texture of the same size, of BGRA
/// if `bgra` and otherwise RGBA, configured with premultiplied alpha. Both
/// are of the device `webGpuDevice` resolved to.
///
/// # Errors
///
/// Throws if `webGpuDevice` hasn't resolved, as `percentileFilterStrips`
/// does for `radius` and `percentile`, and if the textures don't fit the
/// filter.
#[cfg(all(feature = "webgpu", target_os = "unknown"))]
#[wasm_bindgen(js_name = percentileFilterWebGpu)]
pub fn percentile_filter_webgpu(
    source: JsValue,
    target: JsValue,
    bgra: bool,
    radius: u32,
    percentile: f32,
) -> Result<(), JsValue> {
    use crate::webgpu::wgpu;

    let gpu = GPU
        .with(|gpu| gpu.get().copied())
        .ok_or_else(|| JsError::new("`webGpuDevice` hasn't resolved"))?;
    let filter = MedianFilter::new(radius)
        .and_then(|filter| filter.percentile(percentile))
        .map_err(JsError::from)?
        .edges(Edges::Clip);
    // Each texture as it is in JavaScript: wgpu takes the description on
    // trust.
    let wrap = |texture: JsValue, format, usage| {
        let texture: wgpu::webgpu::GpuTexture = texture.unchecked_into();
        let size = wgpu::Extent3d {
            width: texture.width(),
            height: texture.height(),
            depth_or_array_layers: 1,
        };
        gpu.device().create_texture_from_webgpu_handle(
            texture,
            &wgpu::TextureDescriptor {
                label: None,
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            },
            None,
        )
    };
    let source = wrap(
        source,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::RENDER_ATTACHMENT,
    );
    let target = wrap(
        target,
        if bgra {
            wgpu::TextureFormat::Bgra8Unorm
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        },
        wgpu::TextureUsages::RENDER_ATTACHMENT,
    );
    gpu.apply_texture(&filter, &source, &target, true)
        .map_err(JsError::from)?;
    Ok(())
}
