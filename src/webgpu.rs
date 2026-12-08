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
//!   own thread. Where the device has them, only the sort's prefix sum
//!   uses them.
//! - **A counting sort instead of CUB's segmented radix sort**, within the
//!   same workgroup: 8- or 16-bit values fit a table indexed by value.
//! - **Global memory instead of shared memory** for the ordinal image and the
//!   seed pixels' histograms. WebGPU only promises 16 KiB of workgroup
//!   memory, and an input tile's ordinal image takes up to 64 KiB.
//! - **256 threads per workgroup**, the most WebGPU promises, each taking
//!   several of the CUDA code's threads' windows in turn.
//! - **No 8- or 16-bit storage**, so values, coordinates, ordinals and
//!   results take a 32-bit word each, and the input is unpacked in the
//!   shader.
//!
//! It also takes those of the crate's changes to the reference that GPUs
//! benefit from, as `DEVELOPMENT.md` lists them:
//!
//! - **Tile size from the crate's cost model**, rather than the CUDA code's
//!   32 or 64 pixels, with seed rows and omnigram blocks picked for the
//!   least work on a workgroup's busiest thread. Coordinates of 16 bits
//!   leave the input tile no 256-pixel limit, so the radius goes up to the
//!   crate's [`MAX_RADIUS`].
//! - **A 16-bit sort over the tile's value range** alone, not every value's
//!   entry in the table.
//! - **Unquantized ordinals**, where the CUDA code clamps them to bytes, so
//!   blocks needn't grow to keep a tile within 256 of them: a thread tests a
//!   block's pixels one by one, so they're as small as a word of the
//!   windows' bitmasks.
//! - **Seeds solved from their windows' pixels** in the ordinal image,
//!   rather than from every pixel of the tile.
//! - **Searches as the crate's**, in one direction per window.
//! - **No padded copy of the image**: it's read where it is, with zeros
//!   beyond its edges.
//! - **Channels a tile at a time**: one dispatch filters every channel but
//!   alpha.
//!
//! The crate's other changes serve a CPU that filters tiles in order, or a
//! CPU's vectors, and don't carry over: tiles forwarding their last row's
//! solutions to the next, the 8-bit sort's bands, and kernel rows transposed
//! to update counts in vectors.
//!
//! Tiles are filtered in batches whose scratch memory fits the device's
//! limits. The output matches [`crate::percentile_filter`]'s.
#![cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "a browser's WebGPU objects stay on the thread that made them"
    )
)]

use std::collections::HashMap;
use std::error::Error;
use std::fmt;
use std::ops::DerefMut;
use std::sync::{Mutex, PoisonError};

use futures_channel::oneshot;
use image::{ImageBuffer, Pixel};
use wgpu::util::DeviceExt;

/// The `wgpu` this module's API takes, for [`GpuFilter::from_device`].
pub use wgpu;

use crate::MAX_RADIUS;
use crate::filter::MedianFilter;
use crate::kernel::CircularKernel;
use crate::ordinal::OrdinalType;

/// The most memory a scratch buffer is given, whatever the device allows.
const SCRATCH_BUDGET: u64 = 128 << 20;

const SHADER: &str = include_str!("webgpu.wgsl");
const SCAN: &str = include_str!("webgpu_scan.wgsl");
const SCAN_SUBGROUPS: &str = include_str!("webgpu_scan_subgroups.wgsl");

/// Why [`GpuFilter`] failed.
#[derive(Debug)]
pub enum GpuError {
    /// No adapter was found.
    Adapter(wgpu::RequestAdapterError),
    /// The adapter refused a device.
    Device(wgpu::RequestDeviceError),
    /// The radius is above [`MAX_RADIUS`].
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
            Self::RadiusTooLarge => write!(f, "filter radius is above {MAX_RADIUS}"),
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
    sample_bits: u32,
    out_tile: u32,
    shift: u32,
    seed_rows: u32,
}

impl Variant {
    /// Seeds across a tile's side, the shader's `SEEDS.x`: tiles are
    /// multiples of the crate's tile alignment, so that many divide them.
    #[expect(clippy::cast_possible_truncation, reason = "it's 8")]
    const SEED_COLUMNS: u32 = MedianFilter::TILE_SIDE_ALIGNMENT as u32;

    /// Bytes of workgroup memory the shader's `seed_rows` take per column of
    /// a seed row, a `Pivot` of two words, and its other workgroup arrays
    /// take.
    const ROW_BYTES: u32 = 2 * 4;
    const FIXED_BYTES: u32 = Self::workgroup() * 4;

    /// The shader's `WORKGROUP`: the most threads WebGPU promises.
    const fn workgroup() -> u32 {
        wgpu::Limits::defaults().max_compute_invocations_per_workgroup
    }

    /// The crate's tile side for `C`, `MedianFilter::tile_side`, and the seed
    /// rows and block size `layout` picks for it.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn new<C: OrdinalType>(radius: u32) -> Self {
        let balanced = MedianFilter::TILE_SIDE_SCALE as f64 * f64::from(radius).powf(2.0 / 3.0);
        // As large as a seed row's pivots and counts leave room for in the
        // workgroup memory WebGPU promises.
        let largest = (wgpu::Limits::defaults().max_compute_workgroup_storage_size
            - Self::FIXED_BYTES)
            / Self::ROW_BYTES;
        let side = (balanced.round() as u32)
            .max(C::MIN_TILE_SIDE as u32)
            .min(largest);
        let out_tile = side - side % Self::SEED_COLUMNS;
        let (seed_rows, shift) = Self::layout(out_tile, radius);
        Self {
            sample_bits: 8 * size_of::<C>() as u32,
            out_tile,
            shift,
            seed_rows,
        }
    }

    /// The seed rows, and the log2 of the omnigram's block size, that leave a
    /// tile of side `out_tile` the least work on its busiest thread, in
    /// pixels read; the fewest rows and the smallest blocks on a tie.
    ///
    /// A GPU keeps every thread of a workgroup resident until the last one
    /// finishes, so that thread's work is the workgroup's cost, however many
    /// workgroups the GPU runs at once: with fewer tiles than it holds, it's
    /// the whole filter's time, and with more, each wave of tiles takes it.
    /// (A CPU's driver, such as lavapipe, runs a workgroup's subgroups one
    /// after another, so its idle threads cost nothing, and its times don't
    /// follow this.)
    ///
    /// The busiest thread:
    ///
    /// - sweeps its share of a seed row's gap between seeds, then of the
    ///   gaps between seed rows, one column at a time per round of the
    ///   workgroup, each step reading a pixel either side of each window row
    ///   and testing at least a block's pixels in the search;
    /// - counts its share of the seeds' window rows' pixels, a window row at
    ///   a time per round;
    /// - sums its part of a seed's histogram, shared among the workgroup's
    ///   threads, adds up the sums of the parts before it, and may search its
    ///   part again, a block at a time.
    ///
    /// More rows shorten the sweeps up and down, but add seeds, and can
    /// leave the last round mostly idle. Smaller blocks shorten each step's
    /// search, but lengthen the seeds'. Blocks are whole words of the
    /// windows' bitmasks, and rows powers of two, which divide every tile,
    /// that fit the workgroup memory left.
    fn layout(out_tile: u32, radius: u32) -> (u32, u32) {
        let kernel = CircularKernel::new(radius as usize);
        let window_rows = 2 * radius + 1;
        let support = u32::try_from(kernel.support).unwrap_or(u32::MAX);
        let in_tile = out_tile + 2 * radius;
        let elements = in_tile.pow(2) - (window_rows.pow(2) - support);
        let fits = (wgpu::Limits::defaults().max_compute_workgroup_storage_size
            - Self::FIXED_BYTES)
            / (Self::ROW_BYTES * out_tile);
        let rounds = |items: u32| items.div_ceil(Self::workgroup());
        let cost = |(rows, shift): (u32, u32)| {
            let step = 2 * window_rows + (1 << shift);
            let across = (out_tile / Self::SEED_COLUMNS).div_ceil(2);
            let down = rounds(2 * rows * out_tile) * (out_tile / rows).div_ceil(2);
            let seeds = rounds(Self::SEED_COLUMNS * rows * window_rows) * (support / window_rows);
            let seed_threads = Self::workgroup() / (Self::SEED_COLUMNS * rows);
            let search = 2 * (elements >> shift).div_ceil(seed_threads) + seed_threads;
            (across + down) * step + seeds + search
        };
        let rows = (0..=Self::SEED_COLUMNS.ilog2())
            .map(|power| 1 << power)
            .filter(|&rows| rows <= fits);
        let shifts = u32::BITS.ilog2()..=elements.ilog2();
        rows.flat_map(|rows| shifts.clone().map(move |shift| (rows, shift)))
            .min_by_key(|&layout| cost(layout))
            .unwrap_or((1, u32::BITS.ilog2()))
    }

    /// Seed pixels, the shader's `NUM_SEEDS`.
    const fn seeds(self) -> u32 {
        Self::SEED_COLUMNS * self.seed_rows
    }

    /// The shader, with the prefix sum for a device with or without
    /// subgroups.
    fn source(self, subgroups: bool) -> String {
        // A browser takes the WGSL as it is, and needs subgroups enabled in
        // it. wgpu's own compiler enables them with the device's feature,
        // and refuses the `enable` (https://github.com/gfx-rs/wgpu/issues/5555).
        let enable = if subgroups && cfg!(target_arch = "wasm32") {
            "enable subgroups;\n"
        } else {
            ""
        };
        let scan = if subgroups { SCAN_SUBGROUPS } else { SCAN };
        [enable, SHADER, scan]
            .concat()
            .replace("{{WORKGROUP}}", &Self::workgroup().to_string())
            .replace("{{SAMPLE_BITS}}", &self.sample_bits.to_string())
            .replace("{{OUT_TILE}}", &self.out_tile.to_string())
            .replace("{{SHIFT}}", &self.shift.to_string())
            .replace("{{SEED_COLUMNS}}", &Self::SEED_COLUMNS.to_string())
            .replace("{{SEED_ROWS}}", &self.seed_rows.to_string())
    }
}

/// The shader's `Dims`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Dims {
    image_size: [u32; 2],
    channels: u32,
    in_tile: u32,
    elements: u32,
    num_blocks: u32,
    tile_columns: u32,
    tile_base: u32,
    threshold: i32,
    rank: u32,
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
    /// Requests the default adapter, and a device with its largest buffers
    /// and, where it has them, subgroups.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::Adapter`] or [`GpuError::Device`] if there's no
    /// suitable GPU.
    pub async fn new() -> Result<Self, GpuError> {
        // With wgpu's environment variables, such as `WGPU_BACKEND`, to pick a backend.
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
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
                required_features: adapter.features() & wgpu::Features::SUBGROUP,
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
    /// limits. The shader's prefix sum uses subgroups if the device has
    /// [`wgpu::Features::SUBGROUP`].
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
                storage(8, false),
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

    /// The device the filter runs on.
    #[must_use]
    pub const fn device(&self) -> &wgpu::Device {
        &self.device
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
                        source: wgpu::ShaderSource::Wgsl(
                            variant
                                .source(self.device.features().contains(wgpu::Features::SUBGROUP))
                                .into(),
                        ),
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
    /// [`MAX_RADIUS`], [`GpuError::InvalidPercentile`] if `percentile`
    /// is outside `0.0..=1.0` or NaN, [`GpuError::ImageTooLarge`] if the
    /// image doesn't fit a storage buffer, and [`GpuError::Readback`] or
    /// [`GpuError::MappedRange`] if the result can't be read.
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
        if radius > MAX_RADIUS {
            return Err(GpuError::RadiusTooLarge);
        }
        if !(0.0..=1.0).contains(&percentile) {
            return Err(GpuError::InvalidPercentile);
        }
        let (width, height) = img.dimensions();
        if radius == 0 || width == 0 || height == 0 {
            return Ok(());
        }
        let channels = u32::from(P::CHANNEL_COUNT);
        let filtered = channels - u32::from(P::HAS_ALPHA);
        let plan = Plan::new(
            Variant::new::<P::Subpixel>(radius),
            radius,
            percentile,
            [width, height],
            channels,
        );
        let len = width as usize * height as usize * channels as usize;
        // The output takes a word per sample, the most of any buffer.
        if len as u64 * 4 > self.binding_limit() {
            return Err(GpuError::ImageTooLarge);
        }

        // The image is read where it is, as the crate does, without a padded
        // copy, and all its channels in one dispatch.
        let samples = &mut (**img)[..len];
        let result = self.filter_samples(&plan, &pack(samples), filtered).await?;
        let channels = channels as usize;
        let filtered = filtered as usize;
        for (i, (sample, &value)) in samples.iter_mut().zip(&result).enumerate() {
            if i % channels < filtered {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "the shader writes the image's own samples"
                )]
                let value = value as u16;
                *sample = P::Subpixel::from_pixel_value(value);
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

    /// Filters the first `filtered` channels of the image's packed samples,
    /// and returns a word per sample, with those channels' results.
    async fn filter_samples(
        &self,
        plan: &Plan,
        packed: &[u32],
        filtered: u32,
    ) -> Result<Vec<u32>, GpuError> {
        let device = &self.device;
        let storage = wgpu::BufferUsages::STORAGE;
        let insets = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("median-filter insets"),
            contents: bytemuck::cast_slice(&plan.insets),
            usage: storage,
        });
        let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("median-filter input"),
            contents: bytemuck::cast_slice(packed),
            usage: storage,
        });
        let [width, height] = plan.dims.image_size;
        let output_size = u64::from(width) * u64::from(height) * u64::from(plan.dims.channels) * 4;
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("median-filter output"),
            size: output_size,
            usage: storage | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        // Scratch for as many tiles at a time as fit, of each channel.
        let per_tile =
            plan.scratch_words_per_tile().into_iter().max().unwrap_or(1) * 4 * u64::from(filtered);
        let budget = self.binding_limit().min(SCRATCH_BUDGET);
        let batch = u32::try_from(budget / per_tile)
            .unwrap_or(u32::MAX)
            .clamp(1, u32::from(u16::MAX))
            .min(plan.num_tiles);
        let scratch = plan.scratch_words_per_tile().map(|words| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("median-filter scratch"),
                size: words * 4 * u64::from(batch) * u64::from(filtered),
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
                let buffers: Vec<_> = [&uniform, &insets, &input, &output]
                    .into_iter()
                    .chain(&scratch)
                    .collect();
                let group = self.bind_group(&buffers);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(batch.min(plan.num_tiles - tile_base), filtered, 1);
            }
        }
        self.read_back(encoder, &output, output_size).await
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

        let (sender, mapped) = oneshot::channel();
        readback.map_async(wgpu::MapMode::Read, .., move |result| {
            // Nothing's left to tell if the receiver's gone.
            let _ = sender.send(result);
        });
        // Native backends call back only when polled; on the web, this does
        // nothing and the browser calls back.
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        // A callback dropped uncalled, as when the device is lost, fails the
        // mapping too.
        mapped
            .await
            .unwrap_or(Err(wgpu::BufferAsyncError))
            .map_err(GpuError::Readback)?;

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

/// An image's geometry and the shader's parameters for it.
struct Plan {
    variant: Variant,
    num_tiles: u32,
    dims: Dims,
    /// The kernel's insets, a word each for the shader.
    insets: Vec<u32>,
}

impl Plan {
    /// `ComputeFastIsotropicMedianFilterParams`.
    #[expect(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    fn new(
        variant: Variant,
        radius: u32,
        percentile: f32,
        image_size: [u32; 2],
        channels: u32,
    ) -> Self {
        let kernel = CircularKernel::new(radius as usize);
        let tile = variant.out_tile;
        let [tile_columns, tile_rows] = image_size.map(|side| side.div_ceil(tile));
        let in_tile = tile + 2 * radius;

        // The input tile's rows nearer its edges than the radius are inset as
        // the window's are, so it loses what the window's bounding square
        // does around the window.
        let window = (kernel.diameter() + 1).pow(2);
        let elements = in_tile * in_tile - (window - kernel.support) as u32;
        let block = 1 << variant.shift;
        let num_blocks = elements.div_ceil(block);
        Self {
            variant,
            num_tiles: tile_columns * tile_rows,
            dims: Dims {
                image_size,
                channels,
                in_tile,
                elements,
                num_blocks,
                tile_columns,
                tile_base: 0,
                threshold: kernel.threshold as i32,
                rank: u32::from(kernel.rank(percentile)),
            },
            insets: kernel.insets().iter().copied().map(u32::from).collect(),
        }
    }

    /// Words per tile of `table`, `histograms`, `values`, `omnigram` and
    /// `ordinal`.
    fn scratch_words_per_tile(&self) -> [u64; 5] {
        let blocks = u64::from(self.dims.num_blocks);
        let block = 1 << self.variant.shift;
        [
            1 << self.variant.sample_bits,
            blocks * u64::from(self.variant.seeds()),
            blocks * block,
            blocks * block,
            u64::from(self.dims.in_tile).pow(2),
        ]
    }
}

/// Samples, packed into words.
fn pack<S: OrdinalType>(samples: &[S]) -> Vec<u32> {
    let per_word = 4 / size_of::<S>();
    let bits = 8 * size_of::<S>();
    samples
        .chunks(per_word)
        .map(|chunk| {
            chunk.iter().enumerate().fold(0, |word, (i, &sample)| {
                word | u32::from(sample.into()) << (i * bits)
            })
        })
        .collect()
}
