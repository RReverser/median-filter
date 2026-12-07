//! A prototype port of the paper's CUDA filter to WebGPU, through
//! [`wgpu`], on Vulkan, Metal, Direct3D 12 or a browser's WebGPU.
//!
//! It follows the reference's `fast_isotropic_median_filter_cuda.cu`, a
//! workgroup per output tile, with the changes WebGPU needs:
//!
//! - **No warp intrinsics.** The CUDA code has 32 threads scan the same
//!   omnigram block for 32 windows, two coordinates per thread, and
//!   transposes the resulting bits back with shuffles. WGSL's subgroups are
//!   optional and of no fixed size, so each window scans its blocks on its
//!   own thread.
//! - **A counting sort instead of CUB's segmented radix sort**, within the
//!   same workgroup: 8- or 16-bit values fit a table indexed by value.
//! - **Global memory instead of shared memory** for the ordinal image and the
//!   seed pixels' histograms. WebGPU only promises 16 KiB of workgroup
//!   memory, and an input tile's ordinal image takes up to 64 KiB.
//! - **256 threads per workgroup**, the most WebGPU promises, each taking
//!   several of the CUDA code's threads' windows in turn.
//! - **No 8- or 16-bit storage**, so values, coordinates, ordinals and
//!   results take a 32-bit word each, and the input is unpacked by shifts.
//!
//! As in the reference, the output tile is 32 or 64 pixels square and the
//! input tile, with the window's radius on each side, holds coordinates of
//! 8 bits, which limits the radius to [`GPU_MAX_RADIUS`]. Tiles are filtered
//! in batches whose scratch memory fits the device's limits.
//!
//! The image is padded with zeros to whole tiles, and with the radius on
//! each side, so the output matches [`crate::percentile_filter`]'s.

use std::collections::HashMap;
use std::error::Error;
use std::fmt;
use std::future::Future;
use std::ops::DerefMut;
use std::pin::Pin;
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll, Waker};

use image::{ImageBuffer, Pixel};
use wgpu::util::DeviceExt;

use crate::kernel::CircularKernel;
use crate::ordinal::OrdinalType;

/// Largest radius [`GpuFilter`] accepts: an input tile, 64 pixels of output
/// and the radius on each side, must fit 8-bit coordinates, as in the CUDA
/// code.
pub const GPU_MAX_RADIUS: u32 = 96;

/// The CUDA code pads each tile's omnigram to a multiple of this.
const OMNIGRAM_PAD: u32 = 128;

/// The most memory a scratch buffer is given, whatever the device allows.
const SCRATCH_BUDGET: u64 = 128 << 20;

const SHADER: &str = include_str!("webgpu.wgsl");

/// Why [`GpuFilter`] failed.
#[derive(Debug)]
pub enum GpuError {
    /// No adapter was found.
    Adapter(wgpu::RequestAdapterError),
    /// The adapter refused a device.
    Device(wgpu::RequestDeviceError),
    /// The radius is above [`GPU_MAX_RADIUS`].
    RadiusTooLarge,
    /// The percentile is outside `0.0..=1.0`, or NaN.
    InvalidPercentile,
    /// A plane of the image doesn't fit the device's largest storage buffer.
    ImageTooLarge,
    /// Mapping the result for reading failed.
    Readback(wgpu::BufferAsyncError),
    /// Reading the mapped result failed.
    MappedRange(wgpu::MapRangeError),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Adapter(e) => write!(f, "no GPU adapter: {e}"),
            Self::Device(e) => write!(f, "no GPU device: {e}"),
            Self::RadiusTooLarge => write!(f, "filter radius is above {GPU_MAX_RADIUS}"),
            Self::InvalidPercentile => write!(f, "filter percentile is outside 0 to 1"),
            Self::ImageTooLarge => write!(f, "image is too large for the GPU's buffers"),
            Self::Readback(e) => write!(f, "reading the result back failed: {e}"),
            Self::MappedRange(e) => write!(f, "reading the result back failed: {e}"),
        }
    }
}

impl Error for GpuError {}

/// What the shader is specialized for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Variant {
    bits: u32,
    out_tile: u32,
    shift: u32,
    seeds_y: u32,
}

impl Variant {
    /// The CUDA code's choices: `IdealOutputTileSize`, and the quantization
    /// and seed grid `FastIsotropicMedianFilter` picks.
    const fn new(bits: u32, radius: u32) -> Self {
        let out_tile = match (bits, radius) {
            (8, ..=20) | (16, ..=15) => 32,
            _ => 64,
        };
        let shift = if radius <= 48 { 6 } else { 7 };
        let seeds_y = if out_tile == 64 && shift == 7 { 8 } else { 4 };
        Self {
            bits,
            out_tile,
            shift,
            seeds_y,
        }
    }

    fn source(self) -> String {
        SHADER
            .replace("{{BITS}}", &self.bits.to_string())
            .replace("{{OUT_TILE}}", &self.out_tile.to_string())
            .replace("{{SHIFT}}", &self.shift.to_string())
            .replace("{{SEEDS_Y}}", &self.seeds_y.to_string())
    }
}

/// The shader's `Dims`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Dims {
    in_tile: u32,
    elements: u32,
    stride: u32,
    tiles_x: u32,
    tile_base: u32,
    in_width: u32,
    out_width: u32,
    threshold: i32,
    percentile: i32,
    num_offsets: u32,
    omnigram_offset: i32,
    num_buckets: u32,
    scratch_stride: u32,
    _pad: [u32; 3],
}

/// A percentile filter on a GPU device.
pub struct GpuFilter {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    pipelines: Mutex<HashMap<Variant, wgpu::ComputePipeline>>,
}

impl GpuFilter {
    /// Requests the default adapter, and a device with its largest buffers.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::Adapter`] or [`GpuError::Device`] if there's no
    /// suitable GPU.
    pub async fn new() -> Result<Self, GpuError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(GpuError::Adapter)?;
        let supported = adapter.limits();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("median-filter"),
                required_limits: wgpu::Limits {
                    max_storage_buffer_binding_size: supported.max_storage_buffer_binding_size,
                    max_buffer_size: supported.max_buffer_size,
                    ..wgpu::Limits::default()
                },
                ..Default::default()
            })
            .await
            .map_err(GpuError::Device)?;
        Ok(Self::from_device(device, queue))
    }

    /// Uses a device the caller already has, with at least WebGPU's default
    /// limits.
    #[must_use]
    pub fn from_device(device: wgpu::Device, queue: wgpu::Queue) -> Self {
        let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("median-filter"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage(1, true),
                storage(2, true),
                storage(3, false),
                storage(4, false),
                storage(5, false),
                storage(6, false),
                storage(7, false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("median-filter"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        Self {
            device,
            queue,
            layout,
            pipeline_layout,
            pipelines: Mutex::new(HashMap::new()),
        }
    }

    fn pipeline(&self, variant: Variant) -> wgpu::ComputePipeline {
        let mut pipelines = self
            .pipelines
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        pipelines
            .entry(variant)
            .or_insert_with(|| {
                let module = self
                    .device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("median-filter"),
                        source: wgpu::ShaderSource::Wgsl(variant.source().into()),
                    });
                self.device
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("median-filter"),
                        layout: Some(&self.pipeline_layout),
                        module: &module,
                        entry_point: Some("main"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        cache: None,
                    })
            })
            .clone()
    }

    /// The same as [`Self::percentile_filter`] at the 0.5 percentile.
    ///
    /// # Errors
    ///
    /// As [`Self::percentile_filter`].
    pub async fn median_filter<P, Container>(
        &self,
        img: &mut ImageBuffer<P, Container>,
        radius: u32,
    ) -> Result<(), GpuError>
    where
        P: Pixel<Subpixel: OrdinalType>,
        Container: DerefMut<Target = [P::Subpixel]>,
    {
        self.percentile_filter(img, radius, 0.5).await
    }

    /// Filters the image in place, as [`crate::percentile_filter`] does, on
    /// the GPU.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::RadiusTooLarge`] if `radius` is above
    /// [`GPU_MAX_RADIUS`], [`GpuError::InvalidPercentile`] if `percentile`
    /// is outside `0.0..=1.0` or NaN, [`GpuError::ImageTooLarge`] if a
    /// padded plane doesn't fit a storage buffer, and
    /// [`GpuError::Readback`] if the result can't be read.
    pub async fn percentile_filter<P, Container>(
        &self,
        img: &mut ImageBuffer<P, Container>,
        radius: u32,
        percentile: f32,
    ) -> Result<(), GpuError>
    where
        P: Pixel<Subpixel: OrdinalType>,
        Container: DerefMut<Target = [P::Subpixel]>,
    {
        if radius > GPU_MAX_RADIUS {
            return Err(GpuError::RadiusTooLarge);
        }
        if !(0.0..=1.0).contains(&percentile) {
            return Err(GpuError::InvalidPercentile);
        }
        let (width, height) = img.dimensions();
        if radius == 0 || width == 0 || height == 0 {
            return Ok(());
        }
        let bits = if size_of::<P::Subpixel>() == 1 { 8 } else { 16 };
        let plan = Plan::new(
            Variant::new(bits, radius),
            radius,
            percentile,
            width,
            height,
        );
        if plan.plane_bytes() > self.binding_limit() {
            return Err(GpuError::ImageTooLarge);
        }

        let channels = usize::from(P::CHANNEL_COUNT);
        let filtered = channels - usize::from(P::HAS_ALPHA);
        let samples = &mut **img;
        let samples = &mut samples[..width as usize * height as usize * channels];
        for channel in 0..filtered {
            let plane: Vec<u16> = samples
                .iter()
                .skip(channel)
                .step_by(channels)
                .map(|&v| v.into())
                .collect();
            let result = self.filter_plane(&plan, &plane).await?;
            for (sample, &value) in samples
                .iter_mut()
                .skip(channel)
                .step_by(channels)
                .zip(&result)
            {
                *sample = from_u32(value);
            }
        }
        Ok(())
    }

    fn binding_limit(&self) -> u64 {
        let limits = self.device.limits();
        limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size)
    }

    /// Filters one channel, `width × height` values, and returns the result.
    async fn filter_plane(&self, plan: &Plan, plane: &[u16]) -> Result<Vec<u32>, GpuError> {
        let device = &self.device;
        let storage = wgpu::BufferUsages::STORAGE;
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("median-filter params"),
            contents: bytemuck::cast_slice(&plan.params),
            usage: storage,
        });
        let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("median-filter input"),
            contents: bytemuck::cast_slice(&plan.pad(plane)),
            usage: storage,
        });
        let output_size = u64::from(plan.dims.out_width) * u64::from(plan.out_height) * 4;
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("median-filter output"),
            size: output_size,
            usage: storage | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        // Scratch for as many tiles at a time as fit.
        let per_tile = plan.scratch_words_per_tile().into_iter().max().unwrap_or(1) * 4;
        let budget = self.binding_limit().min(SCRATCH_BUDGET);
        let batch = u32::try_from(budget / per_tile)
            .unwrap_or(u32::MAX)
            .clamp(1, u32::from(u16::MAX))
            .min(plan.num_tiles);
        let scratch = plan.scratch_words_per_tile().map(|words| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("median-filter scratch"),
                size: words * 4 * u64::from(batch),
                usage: storage,
                mapped_at_creation: false,
            })
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("median-filter"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.pipeline(plan.variant));
            for tile_base in (0..plan.num_tiles).step_by(batch as usize) {
                let dims = Dims {
                    tile_base,
                    ..plan.dims
                };
                let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("median-filter dims"),
                    contents: bytemuck::bytes_of(&dims),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let [a, b, c, d] = &scratch;
                let group = self.bind_group(&[&uniform, &params, &input, &output, a, b, c, d]);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(batch.min(plan.num_tiles - tile_base), 1, 1);
            }
        }
        let words = self.read_back(encoder, &output, output_size).await?;
        let out_width = plan.dims.out_width as usize;
        let width = plan.width as usize;
        Ok(words
            .chunks_exact(out_width)
            .take(plan.height as usize)
            .flat_map(|row| &row[..width])
            .copied()
            .collect())
    }

    fn bind_group(&self, buffers: &[&wgpu::Buffer]) -> wgpu::BindGroup {
        let entries: Vec<_> = (0..)
            .zip(buffers)
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("median-filter"),
            layout: &self.layout,
            entries: &entries,
        })
    }

    /// Submits `encoder` with a copy of `buffer`'s first `size` bytes, and
    /// returns them once they're back.
    async fn read_back(
        &self,
        mut encoder: wgpu::CommandEncoder,
        buffer: &wgpu::Buffer,
        size: u64,
    ) -> Result<Vec<u32>, GpuError> {
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("median-filter readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(buffer, 0, &readback, 0, size);
        self.queue.submit([encoder.finish()]);

        let mapped = MapFuture::default();
        let state = mapped.0.clone();
        readback.map_async(wgpu::MapMode::Read, .., move |result| {
            let mut state = state.lock().unwrap_or_else(PoisonError::into_inner);
            state.0 = Some(result);
            if let Some(waker) = state.1.take() {
                waker.wake();
            }
        });
        // Native backends call back only when polled; on the web, this does
        // nothing and the browser calls back.
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        mapped.await.map_err(GpuError::Readback)?;

        let words = bytemuck::cast_slice(
            &readback
                .get_mapped_range(..)
                .map_err(GpuError::MappedRange)?,
        )
        .to_vec();
        readback.unmap();
        Ok(words)
    }
}

/// A plane's geometry and the shader's parameters for it.
struct Plan {
    variant: Variant,
    radius: u32,
    width: u32,
    height: u32,
    out_height: u32,
    in_height: u32,
    num_tiles: u32,
    dims: Dims,
    params: Vec<i32>,
}

impl Plan {
    /// `ComputeFastIsotropicMedianFilterParams`, for padded planes.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn new(variant: Variant, radius: u32, percentile: f32, width: u32, height: u32) -> Self {
        let kernel = CircularKernel::new(radius as usize);
        let r = radius as i32;
        let tile = variant.out_tile;
        let tiles_x = width.div_ceil(tile);
        let tiles_y = height.div_ceil(tile);
        let in_tile = tile + 2 * radius;
        let it = in_tile as i32;

        // Each window row's inset, top to bottom.
        let insets: Vec<i32> = kernel
            .row_spans()
            .map(|span| *span.extent.start() as i32)
            .collect();

        let mut params = vec![0i32; 1280];
        let mut elements = in_tile * in_tile;
        for row in 0..it {
            let inset = if row < r {
                insets[row as usize]
            } else if row > it - 1 - r {
                insets[(it - 1 - row) as usize]
            } else {
                0
            };
            params[row as usize] = inset;
            elements -= 2 * inset as u32;
        }
        for (i, &inset) in insets.iter().enumerate() {
            let along = i as i32 - r;
            params[256 + i] = (inset - r - 1) * it + along;
            params[512 + i] = (r - inset) * it + along;
            params[768 + i] = (inset - r - 1) + it * along;
            params[1024 + i] = (r - inset) + it * along;
        }

        let rank = percentile.mul_add((kernel.support - 1) as f32, 1.5) as u16;
        let rank = i32::from(rank);
        let block = 1 << variant.shift;
        let stride = elements.next_multiple_of(OMNIGRAM_PAD);
        let num_buckets = elements.div_ceil(block);
        let seeds = 8 * variant.seeds_y;
        let scratch_stride = (1u32 << variant.bits).max(seeds * num_buckets);
        let out_width = tiles_x * tile;
        let out_height = tiles_y * tile;
        Self {
            variant,
            radius,
            width,
            height,
            out_height,
            in_height: out_height + 2 * radius,
            num_tiles: tiles_x * tiles_y,
            dims: Dims {
                in_tile,
                elements,
                stride,
                tiles_x,
                tile_base: 0,
                in_width: out_width + 2 * radius,
                out_width,
                threshold: kernel.threshold as i32,
                percentile: rank,
                num_offsets: 2 * radius + 1,
                omnigram_offset: (rank >> variant.shift) - 1,
                num_buckets,
                scratch_stride,
                _pad: [0; 3],
            },
            params,
        }
    }

    /// The plane, with `radius` pixels of zeros around it and more on the
    /// right and bottom to whole tiles, packed into words.
    fn pad(&self, plane: &[u16]) -> Vec<u32> {
        let (width, radius) = (self.width as usize, self.radius as usize);
        let in_width = self.dims.in_width as usize;
        let bits = self.variant.bits as usize;
        let per_word = 32 / bits;
        let mut padded = vec![0; usize::try_from(self.input_words()).unwrap_or(usize::MAX)];
        for (y, row) in plane.chunks_exact(width).enumerate() {
            for (x, &value) in row.iter().enumerate() {
                let index = (y + radius) * in_width + x + radius;
                padded[index / per_word] |= u32::from(value) << (index % per_word * bits);
            }
        }
        padded
    }

    fn input_words(&self) -> u64 {
        let pixels = u64::from(self.dims.in_width) * u64::from(self.in_height);
        pixels.div_ceil(u64::from(32 / self.variant.bits))
    }

    /// The largest of the input and output planes, in bytes.
    fn plane_bytes(&self) -> u64 {
        let output = u64::from(self.dims.out_width) * u64::from(self.out_height);
        (self.input_words() * 4).max(output * 4)
    }

    /// Words per tile of `scratch`, `values`, `omnigram` and `ordinal`.
    fn scratch_words_per_tile(&self) -> [u64; 4] {
        let stride = u64::from(self.dims.stride);
        [
            u64::from(self.dims.scratch_stride),
            stride,
            stride,
            u64::from(self.dims.in_tile).pow(2),
        ]
    }
}

/// A sample from the shader's word, which holds one of `S`'s width.
#[expect(clippy::cast_possible_truncation)]
fn from_u32<S: OrdinalType>(value: u32) -> S {
    if size_of::<S>() == 1 {
        bytemuck::cast_slice::<u8, S>(&[value as u8])[0]
    } else {
        bytemuck::cast_slice::<u16, S>(&[value as u16])[0]
    }
}

/// Resolves when a buffer mapping's callback runs.
#[derive(Default)]
struct MapFuture(Arc<Mutex<MapState>>);

type MapState = (Option<Result<(), wgpu::BufferAsyncError>>, Option<Waker>);

impl Future for MapFuture {
    type Output = Result<(), wgpu::BufferAsyncError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        state.0.take().map_or_else(
            || {
                state.1 = Some(cx.waker().clone());
                Poll::Pending
            },
            Poll::Ready,
        )
    }
}
