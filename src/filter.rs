use std::any::type_name;
use std::cmp::{max, min};
use std::iter::zip;
use std::ops::{Deref, Range};
use std::{array, mem};

use image::flat::FlatSamples;
use image::{ImageBuffer, Pixel};
use rayon::prelude::*;

use crate::MAX_RADIUS;
use crate::arch::{self, Arch, Native};
use crate::kernel::CircularKernel;
use crate::omnigram::Omnigram;
use crate::ordinal::OrdinalType;
use crate::ordinal_filter::OrdinalFilter;
use crate::pivot::COUNT_LANES;
use crate::tile::{BlockScratch, CHANNEL_GROUP, ChannelScratch, MAX_TILE_PIXELS, MAX_TILE_SIDE};
use crate::view::{PaddedView, View, ViewMut};

/// Applies the median filter using shared circular-kernel geometry.
pub struct MedianFilter {
    kernel: CircularKernel,
    /// Which of each window's values to select, from 0 for the smallest to 1
    /// for the largest.
    percentile: f32,
}

/// Output tile and block dimensions chosen for a kernel and ordinal type.
struct TileLayout {
    /// Width of one column of output tiles, and the number of output rows
    /// one tile solves, including the one it may forward to the next tile
    /// instead of writing.
    tile_side: usize,
    /// Number of output rows covered by one block of vertically adjacent tiles.
    block_rows: usize,
}

impl MedianFilter {
    /// Output tile sides are multiples of this.
    pub const TILE_SIDE_ALIGNMENT: usize = 8;

    /// Scale of the output tile side, which grows as this times the
    /// two-thirds power of the radius.
    ///
    /// Sorting an input tile costs per output pixel in proportion to its
    /// overlap with its neighbours, `(x + d)² / x²` for a square output tile
    /// of side `x` and a kernel of diameter `d`, which favours big tiles.
    /// Searching the tile's blocks of ordinals for each pixel's median costs
    /// in proportion to the tile's pixel count over the radius, `(x + d)² / r`,
    /// which favours small ones. The sum is smallest at
    /// `x³ = 2·a·r² / c`, where `a` and `c` are the costs per unit of the two
    /// terms. Fitting them to counts of the work gave `x ≈ 7.2·r^(2/3)` for
    /// byte pixels and `8.8·r^(2/3)` for 16-bit pixels, and the cost is flat
    /// around the minimum, so one value serves both: timed against 6, 7 and 9
    /// on both pixel types, 8 was as good as any. Weighting the work by the
    /// instructions or cycles each unit of it takes in the compiled loops
    /// instead put the optimum at 8 for AVX-512, but nearer 6 for AVX2,
    /// which timings refuted: those weights leave out that the sort's table
    /// increments wait on each other through memory.
    const TILE_SIDE_SCALE: usize = 8;

    /// Most columns an output tile can have: those a radius of one leaves.
    pub const MAX_OUTPUT_TILE_COLS: usize =
        (MAX_TILE_SIDE - 2) / Self::TILE_SIDE_ALIGNMENT * Self::TILE_SIDE_ALIGNMENT;

    /// Target number of output pixels processed in one Rayon block: as many
    /// as the largest input tile has pixels.
    const TARGET_OUTPUT_PIXELS_PER_BLOCK: usize = MAX_TILE_PIXELS;

    /// Creates a filter configured for `radius` and `percentile`.
    pub fn new(radius: usize, percentile: f32) -> Self {
        Self {
            kernel: CircularKernel::new(radius),
            percentile,
        }
    }

    /// Selects tile and block dimensions for ordinal type `O` and pixel type `C`.
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn tile_layout<O: OrdinalType, C: OrdinalType, A: Arch>(&self) -> TileLayout {
        debug_assert!(self.kernel.radius <= MAX_RADIUS as usize);

        // Output tiles are squares: everything that depends on their shape
        // is symmetric in rows and columns, bar the one row each leaves to
        // the next. Their side is as the balance of sorting and searching
        // sets it, but not below what a tile's fixed cost needs, nor above
        // what the input tile's ordinals and coordinates can number.
        let balanced = Self::TILE_SIDE_SCALE as f64 * (self.kernel.radius as f64).powf(2.0 / 3.0);
        // Count updates pad a tile's columns to whole vectors of counts, so
        // with 16-bit ordinals, whose updates are a large share of the work,
        // the side is the nearest whole number of them, which pads none.
        let side = if O::BYTES {
            balanced.round() as usize
        } else {
            (balanced / COUNT_LANES as f64).round() as usize * COUNT_LANES
        };
        let side = max(side, C::MIN_TILE_SIDE);
        let side = min(side, O::MAX_INPUT_SIDE - self.kernel.diameter());
        // Some window tests handle coordinate differences only up to
        // `Arch::MAX_COORD_DIFF`. Window centers lie a radius into the input
        // tile, so a difference is at most the side plus the radius, less one.
        let side = A::MAX_COORD_DIFF.map_or(side, |max_diff| {
            min(side, max_diff + 1 - self.kernel.radius)
        });
        let tile_side = side - side % Self::TILE_SIDE_ALIGNMENT;

        // Blocks are stacks of tiles rather than entire columns. (The finer
        // granularity helps load-balance the work across threads.)
        let tiles_per_block = max(1, Self::TARGET_OUTPUT_PIXELS_PER_BLOCK / tile_side.pow(2));
        // Each tile leaves its last row to the next, which starts from it.
        let block_rows = tiles_per_block * (tile_side - 1);

        TileLayout {
            tile_side,
            block_rows,
        }
    }

    /// Processes a block as a sequence of overlapping tiles.
    ///
    /// Writes into `output_rows`, the block's part of each output row. The
    /// shared edge row is forwarded between vertically adjacent tiles.
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
    fn process_block<O: OrdinalType, C: OrdinalType>(
        &self,
        arch: impl Arch,
        input_block: PaddedView<C>,
        tile_side: usize,
        output_rows: ViewMut<C>,
        scratch: &mut BlockScratch<O, C>,
    ) {
        let diameter = self.kernel.diameter();
        debug_assert_eq!(input_block.rows, output_rows.rows + diameter);

        // Steps down the column of tiles, processing them sequentially. A
        // tile also solves the first row of the tile below it, which starts
        // from those solutions instead of from scratch.
        let written_rows = tile_side - 1;
        let block_rows = output_rows.rows;
        for (top, output_tile) in zip((0..).step_by(written_rows), output_rows.bands(written_rows))
        {
            let has_next_tile = top + written_rows < block_rows;
            let solved_rows = output_tile.rows + usize::from(has_next_tile);

            let input_tile =
                input_block.sub(top..top + solved_rows + diameter, 0..input_block.cols);
            let tile = Omnigram::transform(input_tile, &mut scratch.tile, arch);

            OrdinalFilter::new(&self.kernel, self.percentile, &tile.omnigram, arch).apply::<O, C>(
                tile.image,
                top > 0,
                has_next_tile,
                output_tile,
                &mut scratch.filter,
            );
        }
    }

    /// Filters `image`, of pixels `P`, into `output`, interleaved alike,
    /// using ordinal type `O`: each channel on its own, but alpha, which it
    /// copies.
    ///
    /// Splits the output into bands of rows, and each band into blocks of
    /// tiles side by side. Both levels run in parallel, and every block
    /// writes straight into its part of the output. A grayscale image's
    /// tiles read it in place; the tiles of an image of several channels
    /// each copy one channel out into a buffer of their own, and their
    /// output back.
    #[tracing::instrument(level = "debug", skip_all, fields(P = type_name::<P>(), O = type_name::<O>()))]
    fn apply_impl<P: Pixel<Subpixel: OrdinalType>, O: OrdinalType, A: Arch>(
        &self,
        arch: A,
        image: &FlatSamples<&[P::Subpixel]>,
        output: &mut [P::Subpixel],
    ) {
        let radius = self.kernel.radius;
        let diameter = self.kernel.diameter();
        let channels = usize::from(P::CHANNEL_COUNT);
        let (_, width, height) = image.extents();
        // A grayscale image's samples are its rows, one after another.
        let gray = PaddedView::new(View::new(&image.samples[..width * height], width), radius);

        let TileLayout {
            tile_side,
            block_rows,
        } = self.tile_layout::<O, P::Subpixel, A>();

        ViewMut::new(output, width * channels)
            .par_bands(block_rows)
            .enumerate()
            .for_each(|(band, output_band)| {
                let top = band * block_rows;
                let rows = output_band.rows;
                output_band
                    .par_blocks(tile_side * channels)
                    .enumerate()
                    .for_each_init(
                        || {
                            (
                                bytemuck::zeroed_box::<BlockScratch<O, P::Subpixel>>(),
                                const { P::CHANNEL_COUNT > 1 }
                                    .then(bytemuck::zeroed_box::<ChannelScratch<P::Subpixel>>),
                            )
                        },
                        |(scratch, channel_scratch), (block, output_block)| {
                            let left = block * tile_side;
                            // A constant, so that rustc instantiates only the
                            // code for `P`'s number of channels.
                            if const { P::CHANNEL_COUNT == 1 } {
                                // Every output region reads the same region of
                                // the padded input, extended by the kernel
                                // diameter.
                                let input_block = gray.sub(
                                    top..top + rows + diameter,
                                    left..left + output_block.cols + diameter,
                                );
                                self.process_block::<O, _>(
                                    arch,
                                    input_block,
                                    tile_side,
                                    output_block,
                                    scratch,
                                );
                                return;
                            }
                            self.process_channels::<P, O>(
                                arch,
                                image,
                                (top, left),
                                tile_side,
                                output_block,
                                scratch,
                                channel_scratch.as_deref_mut().expect("several channels"),
                            );
                        },
                    );
            });
    }

    /// Processes a block of an image of several channels, as `process_block`
    /// does one of a single channel, `CHANNEL_GROUP` channels at a time, all
    /// of them in images' usual pixel types. Its first pixel is in row `top`
    /// and column `left` of the image.
    #[expect(clippy::too_many_arguments, reason = "a block's parts and scratch")]
    fn process_channels<P: Pixel<Subpixel: OrdinalType>, O: OrdinalType>(
        &self,
        arch: impl Arch,
        image: &FlatSamples<&[P::Subpixel]>,
        corner: (usize, usize),
        tile_side: usize,
        mut output_block: ViewMut<P::Subpixel>,
        scratch: &mut BlockScratch<O, P::Subpixel>,
        buffers: &mut ChannelScratch<P::Subpixel>,
    ) {
        let filtered = usize::from(P::CHANNEL_COUNT) - usize::from(P::HAS_ALPHA);
        for first in (0..filtered).step_by(CHANNEL_GROUP) {
            let block = (corner, output_block.by_ref());
            let buffers = (&mut *scratch, &mut *buffers);
            // The group's size as a constant, for the copies' loops.
            match min(filtered - first, CHANNEL_GROUP) {
                1 => self.process_group::<P, O, 1>(arch, image, first, tile_side, block, buffers),
                2 => self.process_group::<P, O, 2>(arch, image, first, tile_side, block, buffers),
                3 => self.process_group::<P, O, 3>(arch, image, first, tile_side, block, buffers),
                _ => self.process_group::<P, O, CHANNEL_GROUP>(
                    arch, image, first, tile_side, block, buffers,
                ),
            }
        }
    }

    /// Processes the `N` channels from `first` of a block, tile by tile: one
    /// pass over each input tile's pixels splits its channels into planes of
    /// their own in `buffers`, each plane is solved there, and one pass
    /// writes the solutions back into the tile's output pixels. The first
    /// group takes the block's other channels, alpha among them, from the
    /// input in the same pass.
    fn process_group<P: Pixel<Subpixel: OrdinalType>, O: OrdinalType, const N: usize>(
        &self,
        arch: impl Arch,
        image: &FlatSamples<&[P::Subpixel]>,
        first: usize,
        tile_side: usize,
        ((top, left), output_block): ((usize, usize), ViewMut<P::Subpixel>),
        (scratch, buffers): (
            &mut BlockScratch<O, P::Subpixel>,
            &mut ChannelScratch<P::Subpixel>,
        ),
    ) {
        let (radius, diameter) = (self.kernel.radius, self.kernel.diameter());
        let channels = usize::from(P::CHANNEL_COUNT);
        let (_, width, height) = image.extents();
        // An `ImageBuffer`'s pixels lie side by side, and its rows one after
        // another.
        let (_, _, height_stride) = image.strides_cwh();
        let row_pixels = |y: usize, cols: Range<usize>| {
            let start = y * height_stride + cols.start * channels;
            &image.samples[start..start + cols.len() * channels]
        };
        let (rows, cols) = (output_block.rows, output_block.cols / channels);
        // The part of a range of the image surrounded by `radius` zeros that
        // lies in the image, as the image's own positions. Every tile
        // overlaps the image, whose pixels it is the window of.
        let inside = |range: &Range<usize>, extent: usize| {
            max(range.start, radius) - radius..min(range.end, radius + extent) - radius
        };
        let tile_cols = left..left + cols + diameter;
        let image_cols = inside(&tile_cols, width);
        let written_rows = tile_side - 1;
        // The image's rows the planes hold, from their start.
        let mut copied = 0..0;
        for (tile_top, output_tile) in zip(
            (top..).step_by(written_rows),
            output_block.bands(written_rows),
        ) {
            let has_next_tile = tile_top + written_rows < top + rows;
            let solved_rows = output_tile.rows + usize::from(has_next_tile);
            let tile_rows = tile_top..tile_top + solved_rows + diameter;
            let image_rows = inside(&tile_rows, height);
            let plane_len = image_rows.len() * image_cols.len();
            // The rows the planes hold already, from the tile above, moved
            // to where this tile has them, and the rest split out.
            let kept = max(image_rows.start, copied.start)..min(image_rows.end, copied.end);
            let kept_end = if kept.is_empty() {
                image_rows.start
            } else {
                let start = (kept.start - copied.start) * image_cols.len();
                for plane in &mut buffers.input[..N] {
                    plane.copy_within(start..start + kept.len() * image_cols.len(), 0);
                }
                kept.end
            };
            {
                let start = (kept_end - image_rows.start) * image_cols.len();
                let mut planes = buffers.input.iter_mut();
                let mut planes: [_; N] = array::from_fn(|_| {
                    planes.next().expect("a plane per channel")[start..plane_len]
                        .chunks_exact_mut(image_cols.len())
                });
                for y in kept_end..image_rows.end {
                    let values = planes
                        .each_mut()
                        .map(|plane| plane.next().expect("a row per row"));
                    split_channels::<P, N>(row_pixels(y, image_cols.clone()), first, values);
                }
            }
            copied.clone_from(&image_rows);
            // Where the bordered image's rows and columns start in a plane.
            let above = image_rows.start + radius - tile_rows.start;
            let before = image_cols.start + radius - tile_cols.start;
            let solved_len = output_tile.rows * cols;
            for k in 0..N {
                let plane = &buffers.input[k][..plane_len];
                let input_tile = PaddedView::new(View::new(plane, image_cols.len()), radius).sub(
                    radius - above..radius - above + tile_rows.len(),
                    radius - before..radius - before + tile_cols.len(),
                );
                // Each channel forwards its own row from tile to tile.
                if N > 1 {
                    mem::swap(&mut scratch.filter.forwarded, &mut buffers.forwarded[k]);
                }
                let tile = Omnigram::transform(input_tile, &mut scratch.tile, arch);
                OrdinalFilter::new(&self.kernel, self.percentile, &tile.omnigram, arch)
                    .apply::<O, P::Subpixel>(
                        tile.image,
                        tile_top > top,
                        has_next_tile,
                        ViewMut::new(&mut buffers.output[k][..solved_len], cols),
                        &mut scratch.filter,
                    );
                if N > 1 {
                    mem::swap(&mut scratch.filter.forwarded, &mut buffers.forwarded[k]);
                }
            }
            let solved: [_; N] =
                array::from_fn(|k| buffers.output[k][..solved_len].chunks_exact(cols));
            let mut solved = solved;
            for (y, row) in zip(tile_top.., output_tile.into_rows()) {
                let values = solved
                    .each_mut()
                    .map(|plane| plane.next().expect("a row per row"));
                join_channels::<P, N>(row, row_pixels(y, left..left + cols), first, values);
            }
        }
    }

    /// Chooses the compact or exact ordinal representation for the image radius.
    #[tracing::instrument(level = "debug", skip_all, fields(P = type_name::<P>(), A = type_name::<A>()))]
    fn apply_with<P: Pixel<Subpixel: OrdinalType>, A: Arch>(
        &self,
        arch: A,
        image: &FlatSamples<&[P::Subpixel]>,
        output: &mut [P::Subpixel],
    ) {
        if P::Subpixel::MAXIMUM_QUANTIZED_RADIUS.is_some_and(|max| self.kernel.radius <= max) {
            self.apply_impl::<P, u8, _>(arch, image, output);
        } else {
            self.apply_impl::<P, u16, _>(arch, image, output);
        }
    }

    /// Applies the filter and returns an image of the original size.
    ///
    /// Treats the image as surrounded by zeros, without copying it into a
    /// padded one, and selects the value at the filter's percentile. Filters
    /// each channel on its own, but for alpha, which it keeps; see
    /// `crate::percentile_filter`.
    #[tracing::instrument(level = "debug", skip_all, fields(P = type_name::<P>()))]
    pub fn apply<P: Pixel<Subpixel: OrdinalType>, Container: Deref<Target = [P::Subpixel]>>(
        &self,
        img: &ImageBuffer<P, Container>,
    ) -> ImageBuffer<P, Vec<P::Subpixel>> {
        let (width, height) = img.dimensions();
        let mut out = ImageBuffer::new(width, height);
        if width == 0 || height == 0 {
            return out;
        }
        // Filters with the best implementation of `Arch` for this processor.
        let image = img.as_flat_samples();
        match arch::fast_pdep() {
            Some(arch) => self.apply_with::<P, _>(arch, &image, &mut out),
            None => self.apply_with::<P, _>(Native::default(), &image, &mut out),
        }
        out
    }
}

/// Calls `f` with `first`, as a constant if it is 0, as it is for all of
/// `image`'s pixel types, so that the loops in `f` over channels from
/// `first` compile to SIMD shuffles.
#[inline]
fn with_first(first: usize, f: impl FnOnce(usize)) {
    if first == 0 { f(0) } else { f(first) }
}

/// Splits `pixels`, of pixels `P`, into `planes`, one for each of the `N`
/// channels from `first`.
///
/// Not inlined, like `join_channels`: inlined into the tile loop, their
/// loops took a scalar path for many rows. Every slice is cut to the
/// row's length first, which leaves no index that could fail, so the
/// vectorized loops need no scalar one after them for that.
#[inline(never)]
fn split_channels<P: Pixel<Subpixel: OrdinalType>, const N: usize>(
    pixels: &[P::Subpixel],
    first: usize,
    planes: [&mut [P::Subpixel]; N],
) {
    let channels = usize::from(P::CHANNEL_COUNT);
    let len = pixels.len() / channels;
    let mut planes = planes.map(|plane| &mut plane[..len]);
    if const { P::CHANNEL_COUNT == 4 && size_of::<P::Subpixel>() == 1 } && first == 0 {
        // Each pixel as a word, read whole: a vectorized loop that skipped
        // alpha would leave its last pixels to a scalar one.
        let pixels = &bytemuck::cast_slice::<_, u32>(pixels)[..len];
        let mut planes = planes.map(bytemuck::cast_slice_mut::<_, u8>);
        for j in 0..len {
            let word = u32::from_le(pixels[j]);
            for (k, plane) in planes.iter_mut().enumerate() {
                #[expect(clippy::cast_possible_truncation, reason = "the channel's byte")]
                {
                    plane[j] = (word >> (8 * k)) as u8;
                }
            }
        }
        return;
    }
    let pixels = &pixels[..len * channels];
    with_first(first, |first| {
        for j in 0..len {
            for (k, plane) in planes.iter_mut().enumerate() {
                plane[j] = pixels[j * channels + first + k];
            }
        }
    });
}

/// Writes `planes`, of the `N` channels from `first`, into `pixels`, of
/// pixels `P`. The first group, from channel 0, takes the other channels
/// from `input`, the same pixels of the input image: those of later groups,
/// which overwrite them, and alpha, which stays. So it writes whole pixels
/// without reading them.
#[inline(never)]
fn join_channels<P: Pixel<Subpixel: OrdinalType>, const N: usize>(
    pixels: &mut [P::Subpixel],
    input: &[P::Subpixel],
    first: usize,
    planes: [&[P::Subpixel]; N],
) {
    let channels = usize::from(P::CHANNEL_COUNT);
    let len = pixels.len() / channels;
    let planes = planes.map(|plane| &plane[..len]);
    if const { P::CHANNEL_COUNT == 4 && size_of::<P::Subpixel>() == 1 } && first == 0 {
        // Each pixel as a word: the input's, with the planes' bytes in
        // place of the group's, which vectorizes without shuffles.
        let pixels = &mut bytemuck::cast_slice_mut::<_, u32>(pixels)[..len];
        let input = &bytemuck::cast_slice::<_, u32>(input)[..len];
        let planes = planes.map(bytemuck::cast_slice::<_, u8>);
        let kept = u32::MAX << (8 * N);
        for j in 0..len {
            let mut word = u32::from_le(input[j]) & kept;
            for (k, plane) in planes.iter().enumerate() {
                word |= u32::from(plane[j]) << (8 * k);
            }
            pixels[j] = word.to_le();
        }
        return;
    }
    let (pixels, input) = (&mut pixels[..len * channels], &input[..len * channels]);
    with_first(first, |first| {
        for j in 0..len {
            for c in 0..channels {
                let k = c.wrapping_sub(first);
                if k < N {
                    pixels[j * channels + c] = planes[k][j];
                } else if first == 0 {
                    pixels[j * channels + c] = input[j * channels + c];
                }
            }
        }
    });
}
