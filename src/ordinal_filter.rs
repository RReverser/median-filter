use std::any::type_name;
use std::cmp::{max, min};
use std::iter::{once, zip};

use itertools::izip;

use crate::arch::Arch;
use crate::filter::MedianFilter;
use crate::geometry::{CircularRegion, PixelOffset, TileCoord, Vec2};
use crate::kernel::CircularKernel;
use crate::omnigram::{BlockAxis, Omnigram};
use crate::ordinal::{Ordinal, OrdinalType};
use crate::pivot::{
    FilterScratch, FirstRowScratch, MAX_TRANSPOSED_PIXELS, Pivots, SolvedColumn, SolvedPixel,
    TRANSPOSE_BLOCK, TRANSPOSED_ROW_ALIGNMENT,
};
use crate::tile::MAX_WIDE_TILE_SIDE;
use crate::view::{View, ViewMut};

/// Holds the kernel, rank, and inverse map used to scan an ordinal tile.
pub struct OrdinalFilter<'a, K: BlockAxis, A: Arch> {
    /// Circular geometry used to scan this tile.
    kernel: &'a CircularKernel,
    /// One-based position of the requested value within the window support.
    rank: u16,
    /// Which of each window's values to select, from 0 for the smallest to 1
    /// for the largest.
    percentile: f32,
    /// Where the tile lies in the image, if windows leave out the pixels
    /// beyond its edges.
    clip: Option<Clip<K>>,
    /// Sorted pixels and coordinates used to map ordinals back to source data.
    omnigram: &'a Omnigram<'a, K>,
    /// The processor's own ways of doing some steps.
    arch: A,
}

/// Which of a tile's input pixels are in an image whose windows hold only its
/// own pixels: those from `first` to `last` on both axes. The rest are the
/// tile's zero padding.
#[derive(Debug, Clone, Copy)]
pub struct Clip<K: BlockAxis> {
    /// The image's first pixel, or the tile's first where the image starts
    /// before the tile.
    pub first: TileCoord<K>,
    /// The image's last pixel, or the tile's last where the image ends after
    /// the tile.
    pub last: TileCoord<K>,
}

impl<'a, K: BlockAxis, A: Arch> OrdinalFilter<'a, K, A> {
    /// Prepares row buffers for the first horizontal window sweep.
    ///
    /// The first output row steps the circular kernel horizontally, adding
    /// pixels on the right and removing pixels on the left. Transposing these
    /// pixels makes them contiguous for SIMD processing:
    ///
    /// ```text
    ///           * * * * * A B C D E F G H                     A A A A A A A A
    ///       * * * * * * * * * A B C D E F G H                 B B B B B B B B
    ///     * * * * * * * * * * * A B C D E F G H               C C C C C C C C
    ///     * * * * * * * * * * * A B C D E F G H     ------>   D D D D D D D D
    ///   * * * * * * * * * * * * * A B C D E F G H   ------>   E E E E E E E E
    ///   * * * * * * * * * * * * * A B C D E F G H             F F F F F F F F
    ///   * * * * * * * * * * * * * A B C D E F G H             G G G G G G G G
    ///   * * * * * * * * * * * * * A B C D E F G H             H H H H H H H H
    /// ```
    #[tracing::instrument(level = "debug", skip_all, fields(O = type_name::<O>()))]
    fn transpose_first_rows<'s, O: Ordinal<Axis = K>>(
        &self,
        ordinal_input: View<O::Stored>,
        leaving: &'s mut [O::Stored; MAX_TRANSPOSED_PIXELS],
        entering: &'s mut [O::Stored; MAX_TRANSPOSED_PIXELS],
    ) -> impl Iterator<Item = (&'s [O::Stored], &'s [O::Stored])> {
        // Padded with zeros, which count equally on both sides, so that
        // sums over the transposed rows need no scalar remainder. The padding
        // only ever holds zeros: the scratch starts out zeroed, every block
        // of one filter lays the rows out alike, and the loop below writes
        // the kernel's rows, all of them at every step, and zeros past them.
        let kernel_width_ceil =
            (self.kernel.diameter() + 1).next_multiple_of(TRANSPOSED_ROW_ALIGNMENT);

        // One step per output column after the first.
        let steps = ordinal_input.cols - self.kernel.diameter() - 1;
        let leaving = &mut leaving[..steps * kernel_width_ceil];
        let entering = &mut entering[..steps * kernel_width_ceil];
        debug_assert!(
            zip(
                leaving.chunks_exact(kernel_width_ceil),
                entering.chunks_exact(kernel_width_ceil)
            )
            .flat_map(|(leaving, entering)| {
                let padding = self.kernel.diameter() + 1..;
                leaving[padding.clone()].iter().chain(&entering[padding])
            })
            .all(|&pixel| pixel == O::Stored::default())
        );

        // Shears/transposes the kernel's rows into the buffer, a block of
        // rows at a time. Rows past the kernel's transpose as zeros into the
        // padding, which the row alignment leaves room for.
        let zeros = [O::Stored::default(); MAX_WIDE_TILE_SIDE];
        let rows = self.kernel.diameter() + 1;
        for first_row in (0..rows).step_by(TRANSPOSE_BLOCK) {
            let mut sides = [(&zeros[..steps], &zeros[..steps]); TRANSPOSE_BLOCK];
            for (side, span) in zip(&mut sides, self.kernel.row_spans().skip(first_row)) {
                // The first window sits in the tile's corner, so the kernel's
                // rows and spans are the tile's.
                let row = ordinal_input.row(span.offset);
                let (left_start, right_start) = span.extent.into_inner();
                // Each step drops the previous window's left pixel in this
                // row and takes in its own right pixel.
                *side = (
                    &row[left_start..][..steps],
                    &row[right_start + 1..][..steps],
                );
            }

            let done = O::transpose_rows(
                self.arch,
                sides.map(|(left, _)| left),
                steps,
                leaving,
                kernel_width_ceil,
                first_row,
            );
            O::transpose_rows(
                self.arch,
                sides.map(|(_, right)| right),
                steps,
                entering,
                kernel_width_ceil,
                first_row,
            );
            for (offset, (left, right)) in sides.into_iter().enumerate() {
                for (pixels, dst) in [(left, &mut *leaving), (right, &mut *entering)] {
                    for (&pixel, dst) in zip(
                        &pixels[done..],
                        dst[done * kernel_width_ceil..].chunks_exact_mut(kernel_width_ceil),
                    ) {
                        dst[first_row + offset] = pixel;
                    }
                }
            }
        }

        zip(
            leaving.chunks_exact(kernel_width_ceil),
            entering.chunks_exact(kernel_width_ceil),
        )
    }

    /// Produces the first output row and initializes each column's pivot state.
    ///
    /// Later rows reuse those pivots as the circular window moves downward.
    //
    // Kept out of line for the searches' sake, as `write_row` is.
    #[inline(never)]
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
    fn solve_first_row<O: Ordinal<Axis = K>, C: OrdinalType>(
        &self,
        ordinal_input: View<O::Stored>,
        cardinal_output: &mut [C],
        pivots: &mut Pivots<'_, O>,
        scratch: &mut FirstRowScratch<O>,
    ) {
        let FirstRowScratch {
            leaving,
            entering,
            first_window,
            ..
        } = scratch;

        let (first_output, rest_output) = cardinal_output
            .split_first_mut()
            .expect("output tile is empty");

        let first_region = self.kernel.region_at_output(Vec2([0, 0]));
        let SolvedColumn {
            ordinal: ordinal_output,
            pivot: mut cur_pivot,
        } = O::solve_first_pixel(
            ordinal_input,
            self.rank_at(first_region),
            self.omnigram,
            first_region,
            first_window,
            self.arch,
        );

        *first_output = self.omnigram.pixel(ordinal_output);

        // Rearranges the pixels in the top 'kernel_width' rows.
        let transposed = self.transpose_first_rows::<O>(ordinal_input, leaving, entering);

        // Walks across the row, updating pivot and count for each output pixel:
        // each step drops the previous column's left pixels and adds its own
        // right pixels.
        let first_pivot = once(cur_pivot);
        let steps = izip!(1.., rest_output, transposed).map(
            |(col, cardinal_output, (leaving, entering))| {
                let count_diff =
                    O::count_change(self.arch, entering, leaving, cur_pivot.value.store());

                cur_pivot.count = cur_pivot.count.wrapping_add_signed(count_diff);

                let region = self.kernel.region_at_output(Vec2([col, 0]));
                let ordinal_output = cur_pivot.as_mut().search_up_down(
                    region.kernel,
                    region.center,
                    self.rank_at(region),
                    self.omnigram,
                    self.arch,
                );

                *cardinal_output = self.omnigram.pixel(ordinal_output);

                cur_pivot
            },
        );

        pivots.store(first_pivot.chain(steps));
    }

    /// Produces the first output row and each column's pivot state from the
    /// solutions the previous tile forwarded for its overlapping last row.
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
    fn resume_first_row<O: Ordinal<Axis = K>, C: OrdinalType>(
        &self,
        ordinal_input: View<O::Stored>,
        offsets: &[PixelOffset],
        cardinal_output: &mut [C],
        pivots: &mut Pivots<'_, O>,
    ) {
        let resumed =
            izip!(0.., cardinal_output, offsets).map(|(col, cardinal_output, &offset)| {
                let region = self.kernel.region_at_output(Vec2([col, 0]));
                let target = region.coord_at(offset);
                let Vec2([target_x, target_y]) = target.0.to_usize();

                let SolvedColumn {
                    ordinal: ordinal_output,
                    pivot,
                } = O::incorporate_forwarded_solution(
                    O::load(ordinal_input.row(target_y)[target_x]),
                    target,
                    self.rank_at(region),
                    self.omnigram,
                    region,
                    self.arch,
                );

                *cardinal_output = self.omnigram.pixel(ordinal_output);

                pivot
            });

        pivots.store(resumed);
    }

    /// Creates scan state for the requested percentile of the kernel support,
    /// for a tile that lies in the image as `clip` says if its windows leave
    /// out the pixels beyond the image's edges.
    ///
    /// Converts the percentile into a one-based rank within the circular window.
    pub fn new(
        kernel: &'a CircularKernel,
        percentile: f32,
        clip: Option<Clip<K>>,
        omnigram: &'a Omnigram<'a, K>,
        arch: A,
    ) -> Self {
        debug_assert!((0.0..=1.0).contains(&percentile));

        Self {
            kernel,
            rank: Self::percentile_rank(percentile, kernel.support),
            percentile,
            clip,
            omnigram,
            arch,
        }
    }

    /// The one-based rank of `percentile` among `count` values.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    const fn percentile_rank(percentile: f32, count: usize) -> u16 {
        percentile.mul_add((count - 1) as f32, 1.5) as u16
    }

    /// The one-based rank to select in `region`'s window.
    ///
    /// A window that reaches past the edges of an image clipped to its own
    /// pixels still holds the tile's zero padding there. Every padded zero
    /// sorts at or below every pixel of the image, so the value at the
    /// percentile of the `inside` pixels in the image is the item of rank
    /// `outside + percentile_rank(inside)` of the whole window. The rank is
    /// that of the whole support for a window inside the image.
    ///
    /// Inlined, with the windows across an edge left to
    /// [`Self::clipped_rank`], so that every other pixel pays only for the
    /// checks rather than for a call.
    #[expect(clippy::inline_always, reason = "called for every output pixel")]
    #[inline(always)]
    fn rank_at(&self, region: CircularRegion<'_, K>) -> u16 {
        let Some(clip) = self.clip else {
            return self.rank;
        };
        let corner = region.corner();
        if corner >= clip.first.0.to_usize()
            && corner + self.kernel.diameter() <= clip.last.0.to_usize()
        {
            return self.rank;
        }
        self.clipped_rank(corner, clip)
    }

    /// The rank to select in the window whose bounding square's top left
    /// corner is `corner`, which reaches past the image's edges, as
    /// [`Self::rank_at`] says.
    #[cold]
    #[inline(never)]
    fn clipped_rank(&self, Vec2([left, top]): Vec2<usize>, clip: Clip<K>) -> u16 {
        let (Vec2([first_x, first_y]), Vec2([last_x, last_y])) =
            (clip.first.0.to_usize(), clip.last.0.to_usize());
        let diameter = self.kernel.diameter();
        // On each axis, the pixels in the lines of the window before the
        // image's first and after its last. The window's pixel is in the
        // image, so these don't overlap.
        let cut = |start: usize, first: usize, last: usize| {
            self.kernel.edge_cut(first.saturating_sub(start))
                + self
                    .kernel
                    .edge_cut((start + diameter).saturating_sub(last))
        };
        let (cut_x, cut_y) = (cut(left, first_x, last_x), cut(top, first_y, last_y));
        // A window cut on one axis only, as along an edge, loses only those.
        // In a corner, the two cuts share pixels, so each row of the window
        // from its top, at the tile's row `top + offset`, and its span from
        // the window's left, at the tile's columns `left + start` to
        // `left + end`, adds the part of it in the image.
        let inside: usize = if cut_x == 0 || cut_y == 0 {
            self.kernel.support - cut_x - cut_y
        } else {
            self.kernel
                .row_spans()
                .filter(|span| (first_y..=last_y).contains(&(top + span.offset)))
                .map(|span| {
                    let (start, end) = span.extent.into_inner();
                    (min(left + end, last_x) + 1).saturating_sub(max(left + start, first_x))
                })
                .sum()
        };
        let outside = self.kernel.support - inside;
        u16::try_from(outside + usize::from(Self::percentile_rank(self.percentile, inside)))
            .expect("a rank within the window's support, which fits 16 bits")
    }

    /// Produces cardinal values for an ordinal tile and maintains its edge offsets.
    ///
    /// `cardinal_output` holds the output rows, each narrower than the input by
    /// the kernel diameter.
    ///
    /// With `has_previous_tile`, the first row starts from the solutions that
    /// tile left in `scratch`. With `has_next_tile`, the input extends one
    /// row further down, and that row's solutions are left there in turn
    /// instead of being written.
    #[tracing::instrument(level = "debug", skip_all, fields(C = type_name::<C>(), O = type_name::<O>()))]
    pub fn apply<O: Ordinal<Axis = K>, C: OrdinalType>(
        self,
        ordinal_input: View<O::Stored>,
        has_previous_tile: bool,
        has_next_tile: bool,
        cardinal_output: ViewMut<C>,
        scratch: &mut FilterScratch<O>,
    ) {
        let output_width = ordinal_input.cols - self.kernel.diameter();
        // Consistency checks.
        debug_assert_eq!(
            ordinal_input.rows,
            cardinal_output.rows + usize::from(has_next_tile) + self.kernel.diameter()
        );
        debug_assert!(output_width <= MedianFilter::MAX_OUTPUT_TILE_COLS);

        let mut output_rows = cardinal_output.into_rows();
        let first_output_row = output_rows.next().expect("output tile is empty");
        debug_assert_eq!(first_output_row.len(), output_width);

        // Pivots and Counts. The "pivot" for each output column is a brightness
        // threshold close to the previous scanline's output for that column, and
        // the "count" is the number of input pixels within that output pixel's ROI
        // that are strictly below the corresponding 'pivot' value. These arrays are
        // updated as the ROI's sweep from top to bottom of the tile.
        let mut pivot = Pivots::new(
            &mut scratch.pivot_values,
            &mut scratch.pivot_counts,
            output_width,
        );
        let offsets = &mut scratch.forwarded[..output_width];
        if has_previous_tile {
            self.resume_first_row(ordinal_input, offsets, first_output_row, &mut pivot);
        } else {
            let scratch = &mut scratch.first_row;
            self.solve_first_row(ordinal_input, first_output_row, &mut pivot, scratch);
        }

        // Every row after the first slides the windows down by one pixel, so
        // it reads the rows of the windows above it plus one more.
        let mut rows = zip(1.., ordinal_input.row_windows(self.kernel.diameter() + 2));

        {
            let _span = tracing::debug_span!("process_main_rows").entered();
            // Output rows first: once they run out, the next window is left
            // for the forwarded row below.
            for (cardinal_output, (row, ordinal_input)) in zip(output_rows, rows.by_ref()) {
                self.write_row(ordinal_input, row, &mut pivot, cardinal_output);
            }
        }

        // If this is not the last tile in the column, finds the offset of the
        // solution for each pixel of the row below, the next tile's first.
        if has_next_tile {
            let _span = tracing::debug_span!("process_last_row_offsets").entered();
            let (row, ordinal_input) = rows.next().expect("tile has no row to forward");
            self.forward_row(ordinal_input, row, &mut pivot, offsets);
        }
    }

    /// Solves output row `row` into `cardinal_output`, as `solve_row`.
    //
    // Kept out of line, where the searches have the registers to
    // themselves: inlined into `apply`, with everything else that it inlines,
    // LLVM can be left spilling a search's constants and reloading them for
    // every block.
    #[inline(never)]
    fn write_row<O: Ordinal<Axis = K>, C: OrdinalType>(
        &self,
        ordinal_input: View<O::Stored>,
        row: usize,
        pivot: &mut Pivots<'_, O>,
        cardinal_output: &mut [C],
    ) {
        let solutions = self.solve_row(ordinal_input, row, pivot);
        for (cardinal_output, solved) in zip(cardinal_output, solutions) {
            *cardinal_output = self.omnigram.pixel(solved.ordinal);
        }
    }

    /// Solves output row `row`, the next tile's first, into the offset of
    /// each column's solution within its window, for the next tile to
    /// start from.
    //
    // Kept out of line for the searches' sake, as `write_row` is.
    #[inline(never)]
    fn forward_row<O: Ordinal<Axis = K>>(
        &self,
        ordinal_input: View<O::Stored>,
        row: usize,
        pivot: &mut Pivots<'_, O>,
        offsets: &mut [PixelOffset],
    ) {
        let solutions = self.solve_row(ordinal_input, row, pivot);
        for (offset, SolvedPixel { region, ordinal }) in zip(offsets, solutions) {
            *offset = region.offset_of(self.omnigram.coord(ordinal));
        }
    }

    /// Advances pivot state and solves each column in output row `row`.
    ///
    /// Updates entering and leaving pixel counts up front, then lazily yields
    /// each column's window along with its ranked ordinal. `ordinal_input`
    /// starts at the top row of the previous output row's windows.
    fn solve_row<O: Ordinal<Axis = K>>(
        &self,
        ordinal_input: View<O::Stored>,
        row: usize,
        pivot: &mut Pivots<'_, O>,
    ) -> impl Iterator<Item = SolvedPixel<'a, K>> {
        pivot.update_counts(ordinal_input, self.kernel);

        zip(0.., pivot.iter_mut()).map(move |(col, pivot)| {
            let region = self.kernel.region_at_output(Vec2([col, row]));
            SolvedPixel {
                region,
                ordinal: pivot.search_up_down(
                    region.kernel,
                    region.center,
                    self.rank_at(region),
                    self.omnigram,
                    self.arch,
                ),
            }
        })
    }
}
