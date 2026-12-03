use std::any::type_name;
use std::cmp::{max, min};
use std::iter::zip;

use image::{GenericImageView, ImageBuffer, Luma};
use rayon::prelude::*;

use crate::MAX_RADIUS;
use crate::arch::{self, Arch, Native};
use crate::kernel::CircularKernel;
use crate::omnigram::Omnigram;
use crate::ordinal::OrdinalType;
use crate::ordinal_filter::OrdinalFilter;
use crate::tile::{BlockScratch, MAX_TILE_PIXELS, MAX_TILE_SIDE};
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
    /// on both pixel types, 8 was as good as any.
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
        let side = max(balanced.round() as usize, C::MIN_TILE_SIDE);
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

    /// Filters `input` into `output` using ordinal type `O`.
    ///
    /// Splits the output into bands of rows, and each band into blocks of
    /// tiles side by side. Both levels run in parallel, and every block
    /// writes straight into its part of the output.
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
    fn apply_array_impl<O: OrdinalType, C: OrdinalType, A: Arch>(
        &self,
        arch: A,
        input: PaddedView<C>,
        output: &mut [C],
    ) {
        let diameter = self.kernel.diameter();
        let cols = input.cols - diameter;
        debug_assert_eq!(output.len(), (input.rows - diameter) * cols);

        let TileLayout {
            tile_side,
            block_rows,
        } = self.tile_layout::<O, C, A>();

        ViewMut::new(output, cols)
            .par_bands(block_rows)
            .enumerate()
            .for_each(|(band, output_band)| {
                let top = band * block_rows;
                let rows = output_band.rows;
                output_band.par_blocks(tile_side).enumerate().for_each_init(
                    bytemuck::zeroed_box::<BlockScratch<O, C>>,
                    |scratch, (block, output_block)| {
                        let left = block * tile_side;
                        // Every output region reads the same region of the
                        // padded input, extended by the kernel diameter.
                        let input_block = input.sub(
                            top..top + rows + diameter,
                            left..left + output_block.cols + diameter,
                        );
                        self.process_block::<O, C>(
                            arch,
                            input_block,
                            tile_side,
                            output_block,
                            scratch,
                        );
                    },
                );
            });
    }

    /// Chooses the compact or exact ordinal representation for the image radius.
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), A = type_name::<A>()))]
    fn apply_with<C: OrdinalType, A: Arch>(&self, arch: A, input: PaddedView<C>, output: &mut [C]) {
        if C::MAXIMUM_QUANTIZED_RADIUS.is_some_and(|max| self.kernel.radius <= max) {
            self.apply_array_impl::<u8, _, _>(arch, input, output);
        } else {
            self.apply_array_impl::<u16, _, _>(arch, input, output);
        }
    }

    /// Filters with the best implementation of `Arch` for this processor.
    fn apply_array<C: OrdinalType>(&self, input: PaddedView<C>, output: &mut [C]) {
        match arch::fast_pdep() {
            Some(arch) => self.apply_with(arch, input, output),
            None => self.apply_with(Native::default(), input, output),
        }
    }

    /// Applies the filter and returns an image of the original size.
    ///
    /// Treats the image as surrounded by zeros, without copying it into a
    /// padded one, and selects the value at the filter's percentile.
    #[tracing::instrument(level = "debug", skip_all, fields(O = type_name::<O>()))]
    pub fn apply<O: OrdinalType>(
        &self,
        img: &ImageBuffer<Luma<O>, Vec<O>>,
    ) -> ImageBuffer<Luma<O>, Vec<O>> {
        let (w, h) = img.dimensions();
        let w = w as usize;
        let h = h as usize;
        let radius = self.kernel.radius;
        let mut out = img.buffer_like();

        if w == 0 || h == 0 {
            return out;
        }

        self.apply_array(PaddedView::new(View::new(img, w), radius), &mut out);

        out
    }
}
