//! A prototype port of the paper's CUDA filter to WebGPU, through
//! [`wgpu`], on Vulkan, Metal, Direct3D 12 or a browser's WebGPU.
//!
//! It follows the reference's `fast_isotropic_median_filter_cuda.cu`, a
//! workgroup per output tile, with the changes WebGPU needs:
//!
//! - **Subgroups where the device has them, of a block's size.** The CUDA
//!   code has 32 threads scan the same omnigram block for 32 windows, two
//!   coordinates per thread, and transposes the resulting bits back with
//!   shuffles. WGSL's subgroups are optional and of no fixed size, so a
//!   subgroup of exactly a block's 32 threads scans each of its windows'
//!   blocks together, a coordinate per thread, and a ballot gives the
//!   window its block's bits; any other searches each window on its own
//!   thread. The sort's prefix sum uses subgroups too.
//! - **A counting sort instead of CUB's segmented radix sort**, within the
//!   same workgroup: 8- or 16-bit values fit a table indexed by value. A
//!   16-bit tile of fewer pixels than half the table's entries is sorted a
//!   byte at a time instead, in two stable passes whose table of a byte's
//!   values stays in workgroup memory, with subgroups ranking each round's
//!   pixels where the device has them: two more passes over the pixels cost
//!   less there than a walk over every 16-bit value.
//! - **Global memory instead of shared memory** for the ordinal image and
//!   the 16-bit sort's table. WebGPU only promises 16 KiB of workgroup
//!   memory, and an input tile's ordinal image takes more at most radii.
//!   The 8-bit table, of 1 KiB, stays in workgroup memory.
//! - **Seeds' histograms in two small passes**, so that they stay in
//!   workgroup memory: the CUDA code's histogram of every block of the tile
//!   per seed takes more than it has, and one in global memory spends most
//!   of its time on the atomics. Each seed counts its window's pixels by
//!   superblock, a run of blocks, then counts again only those in the
//!   superblock with its result, by block.
//! - **256 threads per workgroup**, the most WebGPU promises, each taking
//!   several of the CUDA code's threads' windows in turn.
//! - **No 8- or 16-bit storage**, so the shader packs 16-bit fields into
//!   words itself: two pixels' ordinals, and two seeds' counts in the seeds'
//!   histograms. That halves their memory, and so the reads from the GPU's
//!   memory that bound the filter at large radii. The sorted
//!   pixels keep only their coordinates, and a result's value is read back
//!   from the image. The image's samples stay packed into words as its bytes
//!   are, both ways, so the shader unpacks them and ORs its results in.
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
//! - **Windows clipped to the image**, [`crate::Edges::Clip`], as the crate
//!   clips them: a window across an edge still holds the zeros beyond it,
//!   and selects the rank among its pixels in the image above them.
//! - **Channels a tile at a time**: one dispatch filters every channel but
//!   alpha.
//!
//! The crate's other changes serve a CPU that filters tiles in order, or a
//! CPU's vectors, and don't carry over: tiles forwarding their last row's
//! solutions to the next, with the narrower tiles and the tiles taken off a
//! column that keep threads busy despite it, the 8-bit sort's bands, and
//! kernel rows transposed to update counts in vectors.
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
use std::collections::hash_map::Entry;
use std::error::Error;
use std::fmt;
use std::iter::zip;
use std::ops::DerefMut;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use futures_channel::oneshot;
use image::{ImageBuffer, Pixel};
use wgpu::util::DeviceExt;

/// The `wgpu` this module's API takes, for [`GpuFilter::from_device`].
pub use wgpu;

use crate::filter::MedianFilter;
use crate::kernel::{CircularKernel, percentile_rank};
use crate::ordinal::OrdinalType;
use crate::{Edges, MAX_RADIUS};
/// The most memory a scratch buffer is given, whatever the device allows.
const SCRATCH_BUDGET: u64 = 128 << 20;

const SHADER: &str = include_str!("webgpu.wgsl");
const SCAN: &str = include_str!("webgpu_scan.wgsl");
const SCAN_SUBGROUPS: &str = include_str!("webgpu_scan_subgroups.wgsl");
const TEXTURE: &str = include_str!("webgpu_texture.wgsl");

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
    /// The source texture isn't of 8-bit RGBA or BGRA, or the target isn't
    /// of its size.
    Texture,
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
            Self::Texture => write!(
                f,
                "source texture isn't 8-bit RGBA or BGRA, or target isn't of its size"
            ),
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
    /// Whether tiles are sorted a byte at a time, in two passes, as
    /// `Variant::radix` picks.
    radix: bool,
    out_tile: u32,
    shift: u32,
    seed_rows: u32,
    /// log2 of the blocks in a superblock of the seeds' histograms, and the
    /// tile's superblocks, as `Variant::supers` picks them.
    super_shift: u32,
    supers: u32,
    /// The input tile's side where its ordinal image goes in workgroup
    /// memory, a byte a pixel, as `Variant::ordinal_on_chip` picks; 0 where
    /// it stays in a buffer.
    on_chip_in_tile: u32,
    /// Whether the image is a texture's, of 8-bit RGBA, rather than samples
    /// packed into a buffer.
    texture: bool,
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
    /// `partial_sums`, a word per thread, and the words of `highest`,
    /// `lowest_below_top` and the subgroup scan's `subgroups_seen`,
    /// `full_subgroups` and `all_full`.
    const FIXED_BYTES: u32 = Self::workgroup() * 4 + 5 * 4;

    /// Whether a tile of `elements` sorted pixels of `sample_bits` is sorted a
    /// byte at a time, in two stable passes, rather than by one pass over a
    /// table of every value. Both sorts count and place the tile's pixels,
    /// a round of the workgroup per `WORKGROUP` of them; the byte at a time
    /// takes two such passes more, and the table a walk over all its entries
    /// to sum, fill and clear them, a round per `WORKGROUP` of them. With a
    /// round costing either sort about the same, a memory access per thread,
    /// the passes cost less while `2 * elements` is below the table's
    /// entries, whatever the workgroup's size. A table of a byte's values is
    /// no larger than the workgroup, so 8-bit samples take the one pass.
    const fn radix(sample_bits: u32, elements: u32) -> bool {
        sample_bits > 8 && 2 * elements < 1 << sample_bits
    }

    /// Whether the counting sort's table, a word per value, goes in workgroup
    /// memory: where it fits what WebGPU promises beside the other workgroup
    /// arrays, as the 8-bit one's 1 KiB and the two-pass sort's byte's table
    /// do. Its atomics then stay on chip, and so does each workgroup, which a
    /// larger array would keep fewer of resident.
    const fn table_on_chip(sample_bits: u32, radix: bool) -> bool {
        Self::table_bytes(sample_bits, radix) + Self::FIXED_BYTES
            <= wgpu::Limits::defaults().max_compute_workgroup_storage_size
    }

    /// Bytes of an on-chip ordinal image of an input tile of side `in_tile`:
    /// a byte a pixel, in rows padded to whole words.
    const fn ordinal_bytes(in_tile: u32) -> u32 {
        in_tile.next_multiple_of(4) * in_tile
    }

    /// Most blocks between the lowest and the highest that can hold a
    /// window's result, so that a byte numbers them, with one value for the
    /// blocks below and one for those above.
    const BYTE_BLOCKS: u32 = 254;

    /// The least block size, as a log2, that keeps the blocks that can hold
    /// a window's result within `BYTE_BLOCKS`, where results lie at most
    /// `span` positions past the tile's `rank`th value: the blocks from the
    /// one at position `rank - 1` to the one `span` past it number at most
    /// `span >> shift` plus one.
    ///
    /// A window's `support` pixels all lie in the tile, so its result is at
    /// least the tile's `rank`th value and at most the one
    /// `elements - support` past it. A window clipped to the image takes a
    /// rank of its own, at least the whole window's, so its result can be as
    /// high as the tile's last value, `elements - rank` past.
    fn least_byte_shift(span: u32) -> u32 {
        (u32::BITS.ilog2()..u32::BITS)
            .find(|&shift| (span >> shift) < Self::BYTE_BLOCKS)
            .expect("a block of the whole tile holds every result")
    }

    const fn table_bytes(sample_bits: u32, radix: bool) -> u32 {
        if radix { 4 << 8 } else { 4 << sample_bits }
    }

    /// Bytes of the two-pass sort's `round_digits`, a word per thread, and
    /// `round_counts`, two words per digit value: a word each without it.
    const fn radix_bytes(radix: bool) -> u32 {
        if radix {
            Self::workgroup() * 4 + (4 << 8) * 2
        } else {
            2 * 4
        }
    }

    /// Bytes of the shader's `occupied`, a bit per group of the table: groups
    /// of 32 entries where the sort tracks its range, as the 16-bit one, with
    /// more entries than threads, does, and of one entry otherwise.
    const fn occupied_bytes(sample_bits: u32) -> u32 {
        let bins = 1 << sample_bits;
        let group_bins = if bins > Self::workgroup() { 32 } else { 1 };
        (bins / group_bins).div_ceil(32) * 4
    }

    /// Bytes of workgroup memory besides the seed rows, with the table where
    /// it's on chip.
    const fn fixed_bytes(sample_bits: u32, radix: bool) -> u32 {
        let fixed =
            Self::FIXED_BYTES + Self::occupied_bytes(sample_bits) + Self::radix_bytes(radix);
        if Self::table_on_chip(sample_bits, radix) {
            fixed + Self::table_bytes(sample_bits, radix)
        } else {
            fixed
        }
    }

    /// Pixels of an input tile of side `in_tile` that some window of `kernel`
    /// covers: the omnigram's length. The rows nearer its edges than the
    /// radius are inset as the window's are, so it loses what the window's
    /// bounding square does around the window.
    fn elements(in_tile: u32, kernel: &CircularKernel) -> u32 {
        let window = (kernel.diameter() + 1).pow(2);
        in_tile * in_tile
            - u32::try_from(window - kernel.support)
                .expect("a window's corners are fewer than an input tile's pixels")
    }

    /// The shader's `WORKGROUP`: the most threads WebGPU promises.
    const fn workgroup() -> u32 {
        wgpu::Limits::defaults().max_compute_invocations_per_workgroup
    }

    /// The tile sides for `C` that `GpuFilter` tries at `radius`, the first
    /// of them the crate's, `MedianFilter::tile_side`, then three quarters of
    /// the one before each time, down to the least the crate allows for `C`,
    /// all as large as a seed row's pivots and counts leave room for in the
    /// device's `storage` bytes of workgroup memory, with the sort that takes
    /// the most. A tile's windows cover more of a smaller tile's sorted
    /// pixels, so that each step's search tests fewer of them, but a smaller
    /// tile sorts and seeds more per output pixel: which side costs the least
    /// depends on the image and the GPU, and is timed.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn sides<C: OrdinalType>(radius: u32, storage: u32) -> Vec<u32> {
        let balanced = MedianFilter::TILE_SIDE_SCALE as f64 * f64::from(radius).powf(2.0 / 3.0);
        let sample_bits = 8 * size_of::<C>() as u32;
        let most_fixed =
            Self::fixed_bytes(sample_bits, false).max(Self::fixed_bytes(sample_bits, true));
        let largest = (storage - most_fixed) / Self::ROW_BYTES;
        let least = C::MIN_TILE_SIDE as u32;
        let first = (balanced.round() as u32).max(least).min(largest);
        let mut sides = vec![first - first % Self::SEED_COLUMNS];
        loop {
            let next = (sides[sides.len() - 1] * 3 / 4).max(least);
            let next = next - next % Self::SEED_COLUMNS;
            if next < least || sides.contains(&next) {
                return sides;
            }
            sides.push(next);
        }
    }

    /// The variant for tiles of `side`, or the first of `Variant::sides`,
    /// and the seed rows and block size `layout` picks for it, for windows
    /// of `radius` whose result has rank `rank`, or ranks of their own from
    /// that up where `clip`.
    fn new<C: OrdinalType>(
        radius: u32,
        rank: u32,
        clip: bool,
        texture: bool,
        storage: u32,
        side: Option<u32>,
    ) -> Self {
        #[expect(clippy::cast_possible_truncation, reason = "a sample's bits")]
        let sample_bits = 8 * size_of::<C>() as u32;
        let side = side.unwrap_or_else(|| Self::sides::<C>(radius, storage)[0]);
        let out_tile = side - side % Self::SEED_COLUMNS;
        let kernel = CircularKernel::new(radius as usize);
        let in_tile = out_tile + 2 * radius;
        let elements = Self::elements(in_tile, &kernel);
        let radix = Self::radix(sample_bits, elements);
        let fixed = Self::fixed_bytes(sample_bits, radix);
        // The ordinal image goes in workgroup memory where it fits beside a
        // seed row and its histograms: the sweeps then read their ordinals on
        // chip, as the CUDA code's do from shared memory.
        let support = u32::try_from(kernel.support).expect("a window fits u32");
        let byte_shift = Self::least_byte_shift(elements - if clip { rank } else { support });
        let on_chip = fixed
            + Self::ordinal_bytes(in_tile)
            + Self::ROW_BYTES * out_tile
            + Self::seed_bytes(1, elements.div_ceil(1 << byte_shift))
            <= storage;
        let (seed_rows, shift) = if on_chip {
            Self::layout(
                out_tile,
                radius,
                storage - fixed - Self::ordinal_bytes(in_tile),
                byte_shift,
            )
        } else {
            Self::layout(out_tile, radius, storage - fixed, u32::BITS.ilog2())
        };
        let (super_shift, supers) = Self::supers(elements.div_ceil(1 << shift));
        Self {
            sample_bits,
            radix,
            out_tile,
            shift,
            seed_rows,
            super_shift,
            supers,
            on_chip_in_tile: if on_chip { in_tile } else { 0 },
            texture,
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
    ///   a time per round, twice: by superblock, then by block;
    /// - if it's a seed's, scans the seed's two histograms.
    ///
    /// More rows shorten the sweeps up and down, but add seeds, and can
    /// leave the last round mostly idle. Smaller blocks shorten each step's
    /// search, but lengthen the seeds' histograms. Blocks are whole words of
    /// the windows' bitmasks, and rows powers of two, which divide every
    /// tile, whose seed rows and histograms fit the `room` bytes of
    /// workgroup memory left. Blocks are of at least `1 << least_shift`
    /// pixels.
    fn layout(out_tile: u32, radius: u32, room: u32, least_shift: u32) -> (u32, u32) {
        let kernel = CircularKernel::new(radius as usize);
        let window_rows = 2 * radius + 1;
        let support = u32::try_from(kernel.support).expect("a window fits u32");
        let elements = Self::elements(out_tile + 2 * radius, &kernel);
        let rounds = |items: u32| u64::from(items.div_ceil(Self::workgroup()));
        let cost = |(rows, shift): (u32, u32)| {
            let step = u64::from(2 * window_rows) + (1 << shift);
            let across = u64::from((out_tile / Self::SEED_COLUMNS).div_ceil(2));
            let down = rounds(2 * rows * out_tile) * u64::from((out_tile / rows).div_ceil(2));
            let seeds =
                rounds(Self::SEED_COLUMNS * rows * window_rows) * u64::from(support / window_rows);
            let search = 2 * u64::from(Self::seed_bins(elements.div_ceil(1 << shift)));
            (across + down) * step + 2 * seeds + search
        };
        let rows = (0..=Self::SEED_COLUMNS.ilog2()).map(|power| 1 << power);
        let shifts = least_shift..=elements.ilog2().max(least_shift);
        rows.flat_map(|rows| shifts.clone().map(move |shift| (rows, shift)))
            .filter(|&(rows, shift)| {
                Self::ROW_BYTES * out_tile * rows
                    + Self::seed_bytes(rows, elements.div_ceil(1 << shift))
                    <= room
            })
            .min_by_key(|&layout| cost(layout))
            .unwrap_or((1, least_shift))
    }

    /// log2 of the blocks in each superblock of the seeds' histograms, and
    /// the superblocks, for a tile of `num_blocks` blocks: superblocks of
    /// about the square root of the blocks, so that both histograms, of the
    /// superblocks and of a superblock's blocks, are about as small.
    const fn supers(num_blocks: u32) -> (u32, u32) {
        let super_shift = num_blocks.next_power_of_two().ilog2().div_ceil(2);
        (super_shift, num_blocks.div_ceil(1 << super_shift))
    }

    /// The counts in each of a seed's histograms, the shader's `SEED_BINS`.
    const fn seed_bins(num_blocks: u32) -> u32 {
        let (super_shift, supers) = Self::supers(num_blocks);
        if supers > 1 << super_shift {
            supers
        } else {
            1 << super_shift
        }
    }

    /// Bytes of the shader's `seed_bins`, a 16-bit count per seed and bin,
    /// and `seed_supers`, a `Pivot` per seed, for `rows` seed rows of a tile
    /// of `num_blocks` blocks.
    const fn seed_bytes(rows: u32, num_blocks: u32) -> u32 {
        let seeds = Self::SEED_COLUMNS * rows;
        seeds / 2 * Self::seed_bins(num_blocks) * 4 + seeds * Self::ROW_BYTES
    }

    /// The shader, with the prefix sum for a device with or without
    /// subgroups.
    fn source(self, subgroups: bool) -> String {
        // A browser takes the WGSL as it is, and needs subgroups enabled in
        // it. wgpu's own compiler enables them with the device's feature,
        // and refuses the `enable` (https://github.com/gfx-rs/wgpu/issues/5555).
        // A browser's compiler also checks that subgroup operations are
        // reached by the whole subgroup, which it can't tell of `solve_any`'s
        // sweeps, whose subgroups all reach it together; wgpu's doesn't.
        let enable = if subgroups && cfg!(target_arch = "wasm32") {
            "enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n"
        } else {
            ""
        };
        let scan = if subgroups { SCAN_SUBGROUPS } else { SCAN };
        let on_chip = Self::table_on_chip(self.sample_bits, self.radix);
        let table = if self.radix {
            "var<workgroup> table: array<array<atomic<u32>, TABLE_BINS>, 1>;"
        } else if on_chip {
            "var<workgroup> table: array<array<atomic<u32>, NUM_BINS>, 1>;"
        } else {
            "@group(0) @binding(4) var<storage, read_write> table: array<array<atomic<u32>, NUM_BINS>>;"
        };
        // A unorm texel holds its byte over 255, exactly.
        let input = if self.texture {
            "@group(0) @binding(2) var input: texture_2d<f32>;
fn read_sample(at: vec2<u32>) -> u32 {
    return u32(round(textureLoad(input, at, 0)[tile.channel] * 255.0));
}"
        } else {
            "@group(0) @binding(2) var<storage, read> input: array<u32>;
fn read_sample(at: vec2<u32>) -> u32 {
    let index = (at.y * dims.image_size.x + at.x) * dims.channels + tile.channel;
    return extractBits(input[index / SAMPLES_PER_WORD], index % SAMPLES_PER_WORD * SAMPLE_BITS, SAMPLE_BITS);
}"
        };
        [enable, SHADER, scan]
            .concat()
            .replace("{{INPUT}}", input)
            .replace("{{TABLE}}", table)
            .replace("{{TABLE_ON_CHIP}}", &on_chip.to_string())
            .replace("{{RADIX}}", &self.radix.to_string())
            .replace("{{WORKGROUP}}", &Self::workgroup().to_string())
            .replace("{{SAMPLE_BITS}}", &self.sample_bits.to_string())
            .replace("{{OUT_TILE}}", &self.out_tile.to_string())
            .replace("{{SHIFT}}", &self.shift.to_string())
            .replace("{{SEED_COLUMNS}}", &Self::SEED_COLUMNS.to_string())
            .replace("{{SEED_ROWS}}", &self.seed_rows.to_string())
            .replace("{{SUPER_SHIFT}}", &self.super_shift.to_string())
            .replace("{{NUM_SUPERS}}", &self.supers.to_string())
            .replace("{{MAX_RADIUS}}", &MAX_RADIUS.to_string())
            .replace(
                "{{ORDINAL_ON_CHIP}}",
                &(self.on_chip_in_tile > 0).to_string(),
            )
            .replace(
                "{{ORDINAL_STRIDE}}",
                &self.on_chip_in_tile.next_multiple_of(4).max(4).to_string(),
            )
            .replace("{{ORDINAL_ROWS}}", &self.on_chip_in_tile.max(1).to_string())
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
    low_block: u32,
    /// Whether windows are clipped to the image, `Edges::Clip`.
    clip: u32,
}

/// A percentile filter on a GPU device.
pub struct GpuFilter {
    device: wgpu::Device,
    queue: wgpu::Queue,
    /// The bind group layouts, and pipeline layouts, of an image in a buffer
    /// and in a texture, by `Variant::texture`.
    layouts: [wgpu::BindGroupLayout; 2],
    pipeline_layouts: [wgpu::PipelineLayout; 2],
    pipelines: Mutex<HashMap<Variant, wgpu::ComputePipeline>>,
    /// `webgpu_texture.wgsl`'s pipelines, made by the first filter of a
    /// texture.
    texture_pipelines: OnceLock<TexturePipelines>,
    buffers: Mutex<Buffers>,
    /// The tile side timed fastest for samples of each size, in bytes, at
    /// each radius: `None` while the timing is on its way.
    tuned: Arc<Mutex<HashMap<TuneKey, Option<u32>>>>,
}

/// A sample's size, in bytes, and a radius.
type TuneKey = (usize, u32);

/// Timestamps of a filter in each of `sides`, before and after each, for
/// `GpuFilter::finish_tuning` to read from `readback`.
struct Tuning {
    key: TuneKey,
    sides: Vec<u32>,
    readback: wgpu::Buffer,
}

/// The pipelines that draw the filter's output into a target texture, one
/// per target format, premultiplication, and whether they draw the source
/// as it is instead.
struct TexturePipelines {
    module: wgpu::ShaderModule,
    draws: Mutex<HashMap<(wgpu::TextureFormat, bool, bool), wgpu::RenderPipeline>>,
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
        // With wgpu's environment variables, such as `WGPU_BACKEND`, to pick a
        // backend, and `WGPU_ADAPTER_NAME`, an adapter.
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = match wgpu::util::initialize_adapter_from_env(&instance, None).await {
            Ok(adapter) => adapter,
            Err(_) => instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    ..Default::default()
                })
                .await
                .map_err(GpuError::Adapter)?,
        };
        let supported = adapter.limits();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("median-filter"),
                // Timestamps, for the tile sizes' timing, where it has them.
                required_features: adapter.features()
                    & (wgpu::Features::SUBGROUP | wgpu::Features::TIMESTAMP_QUERY),
                required_limits: wgpu::Limits {
                    max_storage_buffer_binding_size: supported.max_storage_buffer_binding_size,
                    max_buffer_size: supported.max_buffer_size,
                    // For the tiles' ordinal images, on chip where they fit.
                    max_compute_workgroup_storage_size: supported
                        .max_compute_workgroup_storage_size,
                    // For textures of the largest images the buffers hold.
                    max_texture_dimension_2d: supported.max_texture_dimension_2d,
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
    /// [`wgpu::Features::SUBGROUP`], and the tiles' ordinal images go in
    /// workgroup memory where its `max_compute_workgroup_storage_size` fits
    /// them. With [`wgpu::Features::TIMESTAMP_QUERY`], the first filter at
    /// each radius times several tile sizes, and the filters after it take
    /// the fastest; without, they take the crate's.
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
        // The image, binding 2, from a buffer or a texture.
        let layouts = [
            storage(2, true),
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
        ]
        .map(|input| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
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
                    input,
                    storage(3, false),
                    storage(4, false),
                    storage(5, false),
                    storage(6, false),
                    storage(7, false),
                ],
            })
        });
        let pipeline_layouts = layouts.each_ref().map(|layout| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("median-filter"),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            })
        });
        Self {
            device,
            queue,
            layouts,
            pipeline_layouts,
            pipelines: Mutex::new(HashMap::new()),
            texture_pipelines: OnceLock::new(),
            buffers: Mutex::default(),
            tuned: Arc::default(),
        }
    }

    /// The device the filter runs on.
    #[must_use]
    pub const fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// The queue the filter submits its work to.
    #[must_use]
    pub const fn queue(&self) -> &wgpu::Queue {
        &self.queue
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
                        layout: Some(&self.pipeline_layouts[usize::from(variant.texture)]),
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
        let filter = MedianFilter::with_options(radius as usize, percentile, Edges::Zero);
        self.apply(&filter, img).await
    }

    /// Filters the image in place, as [`MedianFilter::apply`] does, on the
    /// GPU, with the filter's edges.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::ImageTooLarge`] if the image doesn't fit a storage
    /// buffer, and [`GpuError::Readback`] or [`GpuError::MappedRange`] if
    /// the result can't be read.
    pub async fn apply<P, Container>(
        &self,
        filter: &MedianFilter,
        img: &mut ImageBuffer<P, Container>,
    ) -> Result<(), GpuError>
    where
        P: Pixel<Subpixel: OrdinalType>,
        Container: DerefMut<Target = [P::Subpixel]>,
    {
        let (width, height) = img.dimensions();
        if filter.radius() == 0 || width == 0 || height == 0 {
            return Ok(());
        }
        let channels = u32::from(P::CHANNEL_COUNT);
        let filtered = channels - u32::from(P::HAS_ALPHA);
        let len = width as usize * height as usize * channels as usize;
        if (size_of_val(&(**img)[..len]) as u64).next_multiple_of(4) > self.binding_limit() {
            return Err(GpuError::ImageTooLarge);
        }

        // The image is read where it is, as the crate does, without a padded
        // copy, and all its channels in one dispatch.
        self.filter_samples(
            filter,
            [width, height],
            channels,
            &mut (**img)[..len],
            filtered,
        )
        .await
    }

    /// Filters the red, green and blue of `source`, as [`Self::apply`] does,
    /// and draws them into `target` with `source`'s alpha, without copying
    /// the image out of the GPU.
    ///
    /// `source` is a texture of 8-bit RGBA or BGRA, which the filter binds
    /// with [`wgpu::TextureUsages::TEXTURE_BINDING`]. `target`, of the same
    /// size, is drawn into with [`wgpu::TextureUsages::RENDER_ATTACHMENT`],
    /// such as a surface's texture: its colours are premultiplied by alpha if
    /// `premultiply`, as a surface composited as premultiplied needs. Submits
    /// the work, and returns without waiting for it.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::Texture`] if the textures aren't as above, and
    /// [`GpuError::ImageTooLarge`] if the image doesn't fit a storage buffer.
    pub fn apply_texture(
        &self,
        filter: &MedianFilter,
        source: &wgpu::Texture,
        target: &wgpu::Texture,
        premultiply: bool,
    ) -> Result<(), GpuError> {
        let size = source.size();
        if !matches!(
            source.format(),
            wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Bgra8Unorm
        ) || target.size() != size
        {
            return Err(GpuError::Texture);
        }
        let [width, height] = [size.width, size.height];
        if width == 0 || height == 0 {
            return Ok(());
        }
        // The output's red, green and blue, a byte each, packed into a word
        // per pixel as an RGBA image's bytes are.
        let bytes = u64::from(width) * u64::from(height) * 4;
        if bytes > self.binding_limit() {
            return Err(GpuError::ImageTooLarge);
        }
        let device = &self.device;
        let pipelines = self.texture_pipelines();
        let mut buffers =
            std::mem::take(&mut *self.buffers.lock().unwrap_or_else(PoisonError::into_inner));
        let output = reuse(
            device,
            &mut buffers.output,
            "median-filter output",
            bytes,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        );
        let source_view = source.create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("median-filter"),
        });
        // Radius 0 leaves the image as it is, which the shader doesn't take:
        // the source is drawn as it is instead.
        let copy = filter.radius() == 0;
        let tuning = if copy {
            None
        } else {
            self.encode_tuned::<u8>(
                &mut encoder,
                filter,
                [width, height],
                4,
                true,
                &wgpu::BindingResource::TextureView(&source_view),
                &output,
                3,
                &mut buffers.scratch,
            )
        };
        pipelines.encode_draw(
            device,
            &mut encoder,
            &source_view,
            &output,
            target,
            premultiply,
            copy,
        );
        self.queue.submit([encoder.finish()]);
        if let Some(tuning) = tuning {
            self.finish_tuning(tuning);
        }
        *self.buffers.lock().unwrap_or_else(PoisonError::into_inner) = buffers;
        Ok(())
    }

    fn texture_pipelines(&self) -> &TexturePipelines {
        self.texture_pipelines.get_or_init(|| {
            let module = self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("median-filter texture"),
                    source: wgpu::ShaderSource::Wgsl(TEXTURE.into()),
                });
            TexturePipelines {
                module,
                draws: Mutex::default(),
            }
        })
    }

    fn binding_limit(&self) -> u64 {
        let limits = self.device.limits();
        limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size)
    }

    /// Applies `filter` to the first `filtered` channels of `samples`, an
    /// image of `image_size` pixels of `channels` samples each, in place.
    async fn filter_samples<S: OrdinalType>(
        &self,
        filter: &MedianFilter,
        image_size: [u32; 2],
        channels: u32,
        samples: &mut [S],
        filtered: u32,
    ) -> Result<(), GpuError> {
        let device = &self.device;
        let storage = wgpu::BufferUsages::STORAGE;
        // Taken for this call, and put back once it succeeds. A call made
        // meanwhile makes buffers of its own.
        let mut buffers =
            std::mem::take(&mut *self.buffers.lock().unwrap_or_else(PoisonError::into_inner));

        // The shader reads the samples packed into words, in the order of
        // their bytes on a little-endian machine: the image's own bytes.
        let bytes: &[u8] = bytemuck::cast_slice(samples);
        let size = (bytes.len() as u64).next_multiple_of(4);
        let input = reuse(
            device,
            &mut buffers.input,
            "median-filter input",
            size,
            storage | wgpu::BufferUsages::COPY_DST,
        );
        let whole = bytes.len() / 4 * 4;
        self.queue.write_buffer(&input, 0, &bytes[..whole]);
        if whole < bytes.len() {
            let mut tail = [0; 4];
            tail[..bytes.len() - whole].copy_from_slice(&bytes[whole..]);
            self.queue.write_buffer(&input, whole as u64, &tail);
        }
        // The output is packed as the input, from zeros that the shader ORs
        // its samples into.
        let output = reuse(
            device,
            &mut buffers.output,
            "median-filter output",
            size,
            storage | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        );
        let readback = reuse(
            device,
            &mut buffers.readback,
            "median-filter readback",
            size,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("median-filter"),
        });
        let tuning = self.encode_tuned::<S>(
            &mut encoder,
            filter,
            image_size,
            channels,
            false,
            &input.as_entire_binding(),
            &output,
            filtered,
            &mut buffers.scratch,
        );
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, size);
        let submitted = || {
            if let Some(tuning) = tuning {
                self.finish_tuning(tuning);
            }
        };
        self.read_back(encoder, submitted, &readback, size, |bytes| {
            let out: &[S] = bytemuck::cast_slice(&bytes[..size_of_val(samples)]);
            let channels = channels as usize;
            let filtered = filtered as usize;
            if filtered == channels {
                samples.copy_from_slice(out);
            } else {
                for (pixel, filtered_pixel) in zip(
                    samples.chunks_exact_mut(channels),
                    out.chunks_exact(channels),
                ) {
                    pixel[..filtered].copy_from_slice(&filtered_pixel[..filtered]);
                }
            }
        })
        .await?;
        *self.buffers.lock().unwrap_or_else(PoisonError::into_inner) = buffers;
        Ok(())
    }

    /// Records `filter` of the first `filtered` channels of `input`, an image
    /// of `image_size` pixels of `C`, of `channels` samples each, from a
    /// texture's view if `texture`, into `output`, as `encode_filter` does,
    /// in the tiles timed fastest for `C` at the filter's radius.
    ///
    /// The first time, on a device with timestamp queries, it filters the
    /// image once in each of `Variant::sides`, the last into `output`, and
    /// returns the timing for `finish_tuning` to read once the work is
    /// submitted. Until that has, and on a device without timestamp queries,
    /// it filters in the first of them, the crate's.
    #[expect(clippy::too_many_arguments, reason = "what a filter takes")]
    fn encode_tuned<C: OrdinalType>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        filter: &MedianFilter,
        image_size: [u32; 2],
        channels: u32,
        texture: bool,
        input: &wgpu::BindingResource<'_>,
        output: &wgpu::Buffer,
        filtered: u32,
        scratch_slots: &mut Vec<Option<wgpu::Buffer>>,
    ) -> Option<Tuning> {
        let storage = self.device.limits().max_compute_workgroup_storage_size;
        #[expect(clippy::cast_possible_truncation, reason = "a radius")]
        let key = (size_of::<C>(), filter.radius() as u32);
        let timed = self
            .device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY);
        let sides = match self
            .tuned
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(key)
        {
            Entry::Occupied(side) => vec![*side.get()],
            Entry::Vacant(entry) if timed => {
                entry.insert(None);
                Variant::sides::<C>(key.1, storage)
                    .into_iter()
                    .map(Some)
                    .collect()
            }
            Entry::Vacant(_) => vec![None],
        };
        let tuning = sides.len() > 1;
        let queries = tuning.then(|| {
            self.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("median-filter tuning"),
                ty: wgpu::QueryType::Timestamp,
                count: u32::try_from(2 * sides.len()).expect("a few sides"),
            })
        });
        for (i, &side) in (0..).zip(&sides) {
            let plan = Plan::new::<C>(filter, storage, image_size, channels, texture, side);
            let timestamps = queries
                .as_ref()
                .map(|query_set| wgpu::ComputePassTimestampWrites {
                    query_set,
                    beginning_of_pass_write_index: Some(2 * i),
                    end_of_pass_write_index: Some(2 * i + 1),
                });
            self.encode_filter(
                encoder,
                &plan,
                input,
                output,
                filtered,
                scratch_slots,
                timestamps,
            );
        }
        let query_set = queries?;
        let bytes = u64::from(query_set.count()) * 8;
        let resolved = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("median-filter tuning"),
            size: bytes,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("median-filter tuning"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.resolve_query_set(&query_set, 0..query_set.count(), &resolved, 0);
        encoder.copy_buffer_to_buffer(&resolved, 0, &readback, 0, bytes);
        Some(Tuning {
            key,
            sides: sides.into_iter().flatten().collect(),
            readback,
        })
    }

    /// Reads the timing `encode_tuned` recorded, once the GPU has done the
    /// submitted work, and keeps the side that took the least time for the
    /// calls after. If the timing can't be read, the next call times again.
    fn finish_tuning(
        &self,
        Tuning {
            key,
            sides,
            readback,
        }: Tuning,
    ) {
        let tuned = Arc::clone(&self.tuned);
        let buffer = readback.clone();
        readback.map_async(wgpu::MapMode::Read, .., move |result| {
            let fastest = result.ok().and_then(|()| {
                let stamps = buffer.get_mapped_range(..).ok()?;
                let stamps: &[u64] = bytemuck::cast_slice(&stamps);
                zip(&sides, stamps.as_chunks::<2>().0)
                    .min_by_key(|(_, [start, end])| end.saturating_sub(*start))
                    .map(|(&side, _)| side)
            });
            buffer.unmap();
            let mut tuned = tuned.lock().unwrap_or_else(PoisonError::into_inner);
            match fastest {
                Some(side) => tuned.insert(key, Some(side)),
                None => tuned.remove(&key),
            };
        });
    }

    /// Records the filter of the first `filtered` channels of `input`, a
    /// buffer of samples packed into words or a texture's view, as the plan's
    /// variant takes it, into `output`, packed as a buffer's samples are,
    /// which it clears first, so that the shader ORs its samples into zeros.
    /// Its pass writes `timestamps`, if any.
    #[expect(clippy::too_many_arguments, reason = "what a filter takes")]
    fn encode_filter(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        plan: &Plan,
        input: &wgpu::BindingResource<'_>,
        output: &wgpu::Buffer,
        filtered: u32,
        scratch_slots: &mut Vec<Option<wgpu::Buffer>>,
        timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let device = &self.device;
        let insets = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("median-filter insets"),
            contents: bytemuck::cast_slice(&plan.insets),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let (batch, scratch) = self.scratch(plan, filtered, scratch_slots);
        encoder.clear_buffer(output, 0, None);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("median-filter"),
            timestamp_writes: timestamps,
        });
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
            let resources: Vec<_> = [
                uniform.as_entire_binding(),
                insets.as_entire_binding(),
                input.clone(),
                output.as_entire_binding(),
            ]
            .into_iter()
            .chain(scratch.iter().map(wgpu::Buffer::as_entire_binding))
            .collect();
            let group = self.bind_group(plan.variant.texture, resources);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(batch.min(plan.num_tiles - tile_base), filtered, 1);
        }
    }

    /// How many tiles a dispatch filters, as many of each channel as fit the
    /// scratch budget, and the scratch buffers for them, from `slots`.
    fn scratch(
        &self,
        plan: &Plan,
        filtered: u32,
        slots: &mut Vec<Option<wgpu::Buffer>>,
    ) -> (u32, Vec<wgpu::Buffer>) {
        let words = plan.scratch_words_per_tile();
        let per_tile = words.into_iter().max().unwrap_or(1) * 4 * u64::from(filtered);
        let budget = self.binding_limit().min(SCRATCH_BUDGET);
        let batch = u32::try_from(budget / per_tile)
            .unwrap_or(u32::MAX)
            .clamp(1, u32::from(u16::MAX))
            .min(plan.num_tiles);
        slots.resize_with(words.len(), || None);
        let scratch = zip(slots, words)
            .map(|(slot, words)| {
                // An element of `pairs`, two words, at least: the layout binds
                // every buffer, and a binding can't be smaller than one.
                reuse(
                    &self.device,
                    slot,
                    "median-filter scratch",
                    (words * 4 * u64::from(batch) * u64::from(filtered)).max(8),
                    wgpu::BufferUsages::STORAGE,
                )
            })
            .collect();
        (batch, scratch)
    }

    /// The bind group of `resources`, in order of their bindings, with the
    /// image in a texture if `texture`.
    fn bind_group(
        &self,
        texture: bool,
        resources: Vec<wgpu::BindingResource<'_>>,
    ) -> wgpu::BindGroup {
        let entries: Vec<_> = (0..)
            .zip(resources)
            .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
            .collect();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("median-filter"),
            layout: &self.layouts[usize::from(texture)],
            entries: &entries,
        })
    }

    /// Submits `encoder`, which fills `readback`, calls `submitted`, and
    /// passes `readback`'s first `size` bytes to `read` once they're back.
    async fn read_back(
        &self,
        encoder: wgpu::CommandEncoder,
        submitted: impl FnOnce(),
        readback: &wgpu::Buffer,
        size: u64,
        read: impl FnOnce(&[u8]),
    ) -> Result<(), GpuError> {
        self.queue.submit([encoder.finish()]);
        submitted();

        let (sender, mapped) = oneshot::channel();
        readback.map_async(wgpu::MapMode::Read, ..size, move |result| {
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

        read(
            &readback
                .get_mapped_range(..size)
                .map_err(GpuError::MappedRange)?,
        );
        readback.unmap();
        Ok(())
    }
}

impl TexturePipelines {
    /// Records the drawing of `output` into `target`, with `source`'s alpha,
    /// or of `source` as it is if `copy`.
    #[expect(clippy::too_many_arguments, reason = "what a draw takes")]
    fn encode_draw(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::TextureView,
        output: &wgpu::Buffer,
        target: &wgpu::Texture,
        premultiply: bool,
        copy: bool,
    ) {
        let draw = self.draw(device, target.format(), premultiply, copy);
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("median-filter draw"),
            layout: &draw.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(source),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("median-filter draw"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&draw);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }

    /// The pipeline that draws the output, or the source if `copy`, into a
    /// target of `format`.
    fn draw(
        &self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        premultiply: bool,
        copy: bool,
    ) -> wgpu::RenderPipeline {
        let mut draws = self.draws.lock().unwrap_or_else(PoisonError::into_inner);
        draws
            .entry((format, premultiply, copy))
            .or_insert_with(|| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("median-filter draw"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &self.module,
                        entry_point: Some("cover"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &self.module,
                        entry_point: Some("draw"),
                        compilation_options: wgpu::PipelineCompilationOptions {
                            constants: &[
                                ("PREMULTIPLY", f64::from(u8::from(premultiply))),
                                ("COPY", f64::from(u8::from(copy))),
                            ],
                            ..Default::default()
                        },
                        targets: &[Some(format.into())],
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                })
            })
            .clone()
    }
}

/// Buffers kept from one call to the next, so that neither wgpu nor the
/// device allocates and clears them for each. The shader leaves the scratch
/// buffers all zeros after each tile, as new ones start.
#[derive(Default)]
struct Buffers {
    input: Option<wgpu::Buffer>,
    output: Option<wgpu::Buffer>,
    readback: Option<wgpu::Buffer>,
    scratch: Vec<Option<wgpu::Buffer>>,
}

/// The buffer in `slot`, replaced first by a new one if it holds fewer than
/// `size` bytes.
fn reuse(
    device: &wgpu::Device,
    slot: &mut Option<wgpu::Buffer>,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    match slot {
        Some(buffer) if buffer.size() >= size => buffer.clone(),
        _ => slot
            .insert(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            }))
            .clone(),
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
    /// `ComputeFastIsotropicMedianFilterParams`, for `filter` of an image of
    /// `image_size` pixels of `C`, of `channels` samples each, in a texture if
    /// `texture`, in tiles of `side`, or the crate's.
    #[expect(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    fn new<C: OrdinalType>(
        filter: &MedianFilter,
        storage: u32,
        image_size: [u32; 2],
        channels: u32,
        texture: bool,
        side: Option<u32>,
    ) -> Self {
        let radius = filter.radius() as u32;
        let kernel = CircularKernel::new(radius as usize);
        let rank = kernel.rank(filter.percentile);
        let clip = filter.edges == Edges::Clip;
        let variant = Variant::new::<C>(radius, u32::from(rank), clip, texture, storage, side);
        let mut insets: Vec<u32> = kernel.insets().iter().copied().map(u32::from).collect();
        if clip {
            // The rank of a window clipped to `n` of its pixels, after the
            // insets, by the crate's own formula, so that the shader's ranks
            // are the CPU filter's. `n` of 0 is never read, as a window
            // centered in the image holds its center.
            insets.extend(
                (0..=kernel.support)
                    .map(|n| u32::from(percentile_rank(filter.percentile, n.max(1)))),
            );
        }
        let tile = variant.out_tile;
        let [tile_columns, tile_rows] = image_size.map(|side| side.div_ceil(tile));
        let in_tile = tile + 2 * radius;

        let elements = Variant::elements(in_tile, &kernel);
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
                rank: u32::from(rank),
                // The block of the tile's `rank`th value, the lowest that can
                // hold a window's result, as `Variant::least_byte_shift` says.
                low_block: (u32::from(rank) - 1) >> variant.shift,
                clip: u32::from(clip),
            },
            insets,
        }
    }

    /// Words per tile of `table`, `omnigram`, `ordinal` and `pairs`: none of
    /// `table` where it's in workgroup memory, two pixels' ordinals to a
    /// word, and `pairs` only for the two-pass sort, two words per sorted
    /// pixel and per input tile pixel.
    fn scratch_words_per_tile(&self) -> [u64; 4] {
        let blocks = u64::from(self.dims.num_blocks);
        let block = 1 << self.variant.shift;
        let sample_bits = self.variant.sample_bits;
        let pixels = u64::from(self.dims.in_tile).pow(2);
        [
            if Variant::table_on_chip(sample_bits, self.variant.radix) {
                0
            } else {
                1 << sample_bits
            },
            blocks * block,
            pixels / 2,
            if self.variant.radix {
                2 * (blocks * block + pixels)
            } else {
                0
            },
        ]
    }
}
