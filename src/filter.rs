use std::any::type_name;
use std::array;
use std::cmp::{max, min};
use std::fmt::{self, Debug};
use std::iter::zip;
use std::ops::{DerefMut, Range};
use std::ptr::NonNull;
use std::sync::Mutex;
use std::sync::atomic::{self, AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::task::{Poll, Waker};

use atomic_waker::AtomicWaker;
use image::{ImageBuffer, Pixel};

use crate::arch::{self, Arch, Native};
use crate::geometry::{PixelOffset, TileCoord, Vec2};
use crate::kernel::CircularKernel;
use crate::omnigram::{BlockAxis, Omnigram};
use crate::ordinal::{Blocks, Ordinal, OrdinalType};
use crate::ordinal_filter::{Clip, OrdinalFilter};
use crate::pivot::{COUNT_LANES, transposed_row_len};
use crate::tile::{BlockScratch, CHANNEL_GROUP, ChannelScratch, MAX_WIDE_TILE_SIDE, TileSize};
use crate::view::{PaddedView, Shared, View, ViewMut};
use crate::{Edges, MAX_RADIUS};

/// A circular-window percentile filter, the median by default, of whole
/// images or of images that arrive a strip of rows at a time.
///
/// [`MedianFilter::new`] takes the radius, [`MedianFilter::percentile`] and
/// [`MedianFilter::edges`] set the rest, and the same filter can then be
/// applied to any number of images.
#[derive(Clone)]
pub struct MedianFilter {
    kernel: CircularKernel,
    /// Which of each window's values to select, from 0 for the smallest to 1
    /// for the largest.
    pub(crate) percentile: f32,
    /// What the windows of pixels near the image's edges hold.
    pub(crate) edges: Edges,
}

impl Debug for MedianFilter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MedianFilter")
            .field("radius", &self.kernel.radius)
            .field("percentile", &self.percentile)
            .field("edges", &self.edges)
            .finish()
    }
}

impl MedianFilter {
    /// Output tile sides are multiples of this.
    pub(crate) const TILE_SIDE_ALIGNMENT: usize = 8;

    /// Scale of the output tile side, which grows as this times the
    /// two-thirds power of the radius.
    //
    // Sorting an input tile costs per output pixel in proportion to its
    // overlap with its neighbours, `(x + d)² / x²` for a square output tile
    // of side `x` and a kernel of diameter `d`, which favours big tiles.
    // Searching the tile's blocks of ordinals for each pixel's median costs
    // in proportion to the tile's pixel count over the radius, `(x + d)² / r`,
    // which favours small ones. The sum is smallest at
    // `x³ = 2·a·r² / c`, where `a` and `c` are the costs per unit of the two
    // terms. Fitting them to counts of the work gave `x ≈ 7.2·r^(2/3)` for
    // byte pixels and `8.8·r^(2/3)` for 16-bit pixels, and the cost is flat
    // around the minimum, so one value serves both: timed against 6, 7 and 9
    // on both pixel types, 8 was as good as any. Weighting the work by the
    // instructions or cycles each unit of it takes in the compiled loops
    // instead put the optimum at 8 for AVX-512, but nearer 6 for AVX2,
    // which timings refuted: those weights leave out that the sort's table
    // increments wait on each other through memory.
    const TILE_SIDE_SCALE: usize = 8;

    /// Most columns an output tile can have: those a radius of one leaves
    /// of the widest input tile.
    pub(crate) const MAX_OUTPUT_TILE_COLS: usize =
        (MAX_WIDE_TILE_SIDE - 2) / Self::TILE_SIDE_ALIGNMENT * Self::TILE_SIDE_ALIGNMENT;

    /// A filter of `radius`, `percentile` and `edges`, which the public
    /// constructor and setters check.
    pub(crate) fn with_options(radius: usize, percentile: f32, edges: Edges) -> Self {
        Self {
            kernel: CircularKernel::new(radius),
            percentile,
            edges,
        }
    }

    /// The radius of the filter's windows.
    pub(crate) const fn radius(&self) -> usize {
        self.kernel.radius
    }

    /// Which of `tile`'s input pixels are in the image, if the windows leave
    /// out the pixels beyond the image's edges and the tile's input reaches
    /// past them.
    fn clip<C, K: BlockAxis>(&self, tile: &Tile<'_, C>) -> Option<Clip<K>> {
        let (radius, width, height) = (self.kernel.radius, tile.layout.width, tile.layout.height);
        let (rows, cols) = (tile.rows(), tile.cols());
        // On an axis where the tile's output starts at the image's `start`,
        // and its input holds `outputs` windows, which count the row it
        // forwards to the next tile: the image's first and last pixel within
        // the input, whose pixel `p` is the image's `p + start - radius`, and
        // the input's last pixel.
        let axis = |start: usize, outputs: usize, size: usize| {
            let input_last = outputs + self.kernel.diameter() - 1;
            let first = radius.saturating_sub(start);
            let last = min(size - 1 + radius - start, input_last);
            (first, last, input_last)
        };
        let (first_x, last_x, input_last_x) = axis(cols.start, cols.len(), width);
        let (first_y, last_y, input_last_y) = axis(
            rows.start,
            rows.len() + usize::from(tile.has_next()),
            height,
        );
        let inside = Vec2([first_x, first_y]) == Vec2([0; 2])
            && Vec2([last_x, last_y]) == Vec2([input_last_x, input_last_y]);
        (self.edges == Edges::Clip && !inside).then(|| Clip {
            first: TileCoord(Vec2([first_x, first_y]).narrow()),
            last: TileCoord(Vec2([last_x, last_y]).narrow()),
        })
    }

    /// Selects the output tiles' side for ordinal type `O` and pixel type
    /// `C`, for an image `width` pixels wide filtered on `threads` threads.
    //
    // Only columns of tiles run in parallel: each tile in a column waits for
    // the one above, which forwards it a row, and a tile's channels share one
    // thread. With fewer columns than threads, narrower tiles can finish
    // sooner for all their extra work, so the side is the one of least work
    // per pixel over the columns that run at once. Where there are columns
    // enough, that's the balanced side.
    fn tile_side<O: Ordinal, C: OrdinalType, A: Arch>(
        &self,
        width: usize,
        threads: usize,
    ) -> usize {
        let balanced = self.balanced_side::<O, C, A>();
        if width.div_ceil(balanced.max(1)) >= threads {
            return balanced;
        }
        // Narrower sides to choose from instead: whole vectors of counts for
        // 16-bit ordinals, as for the balanced side.
        let step = if size_of::<O::Stored>() == 1 {
            Self::TILE_SIDE_ALIGNMENT
        } else {
            COUNT_LANES
        };
        let narrower = (C::MIN_TILE_SIDE.next_multiple_of(step)..balanced).step_by(step);
        let time = |side| self.modeled_time::<O>(side, width, threads);
        narrower.fold(
            balanced,
            |best, side| if time(side) < time(best) { side } else { best },
        )
    }

    /// The side that balances sorting and searching for ordinal type `O`
    /// and pixel type `C`, as `TILE_SIDE_SCALE` describes, within what the
    /// input tile's ordinals and coordinates can number.
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn balanced_side<O: Ordinal, C: OrdinalType, A: Arch>(&self) -> usize {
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
        let side = if size_of::<O::Stored>() == 1 {
            balanced.round() as usize
        } else {
            (balanced / COUNT_LANES as f64).round() as usize * COUNT_LANES
        };
        let side = max(side, C::MIN_TILE_SIDE);
        let side = min(side, O::MAX_INPUT_SIDE - self.kernel.diameter());
        // Some window tests of byte coordinates handle differences only up
        // to `Arch::MAX_COORD_DIFF`. Window centers lie a radius into the
        // input tile, so a difference is at most the side plus the radius,
        // less one.
        let max_diff = A::MAX_COORD_DIFF.filter(|_| size_of::<O::Axis>() == 1);
        let side = max_diff.map_or(side, |max_diff| {
            min(side, max_diff + 1 - self.kernel.radius)
        });
        side - side % Self::TILE_SIDE_ALIGNMENT
    }

    /// Whether tiles of pixels `C` on `A` take block ordinals and 16-bit
    /// coordinates, for an image `width` pixels wide on `threads` threads:
    /// whether that takes less time, as the tile side's model counts the
    /// work (see `TILE_SIDE_SCALE`).
    //
    // Byte coordinates limit an input tile to 256 pixels a side, so at large
    // radii they leave output tiles too small, sorting each input tile for
    // few output pixels. Wide tiles take whatever side the radius wants, but
    // their searches scan twice the bytes per block.
    fn wide_tiles<C: OrdinalType, A: Arch>(&self, width: usize, threads: usize) -> bool {
        let time =
            |side, time: fn(&Self, usize, usize, usize) -> f64| time(self, side, width, threads);
        time(
            self.tile_side::<Blocks, C, A>(width, threads),
            Self::modeled_time::<Blocks>,
        ) < time(
            self.tile_side::<u16, C, A>(width, threads),
            Self::modeled_time::<u16>,
        )
    }

    /// The time per output pixel of tiles of `O` and `side`, in the units of
    /// `modeled_work`, for an image `width` pixels wide on `threads`
    /// threads: their work over the columns of tiles that run at once.
    #[expect(clippy::cast_precision_loss, reason = "small integers")]
    fn modeled_time<O: Ordinal>(&self, side: usize, width: usize, threads: usize) -> f64 {
        let parallel = min(threads, width.div_ceil(side.max(1))).max(1);
        self.modeled_work::<O>(side) / parallel as f64
    }

    /// The work per output pixel of tiles of `O` and `side`, in the units of
    /// searching a block of byte coordinates: as `TILE_SIDE_SCALE` describes, the sort
    /// costs in proportion to `(x + d)² / x²`, and searches to
    /// `(x + d)² / r`, for an output tile of side `x` and a window of
    /// diameter `d`.
    #[expect(clippy::cast_precision_loss, reason = "small integers")]
    fn modeled_work<O: Ordinal>(&self, side: usize) -> f64 {
        let side = side as f64;
        let input = (side + self.kernel.diameter() as f64).powi(2);
        // The side `TILE_SIDE_SCALE·r^(2/3)` is where the sum is smallest,
        // `x³ = 2·(a/c)·r²`, for the sort's cost `a` per unit and the
        // searches' `c`, so `a/c` is half the scale's cube, as found with
        // 16-bit ordinals. The sort costs as the bytes it writes per pixel,
        // as searches cost as the bytes they scan: wide tiles' 32-bit
        // positions and 16-bit coordinates make 10, to 16-bit ordinals' 6.
        let sort = (Self::TILE_SIDE_SCALE.pow(3) / 2) as f64 * Self::sorted_bytes::<O>() as f64
            / Self::sorted_bytes::<u16>() as f64;
        // Searches scan the blocks' coordinates, so cost as their bytes do.
        let search = size_of::<O::Axis>() as f64;
        // An output tile of no pixels does infinite work per pixel.
        sort * input / side.powi(2) + search * input / self.kernel.radius.max(1) as f64
    }

    /// The bytes the sort writes for each pixel of tiles of `O`: its
    /// position in the table of counts, its ordinal and its two coordinates.
    const fn sorted_bytes<O: Ordinal>() -> usize {
        size_of::<O::Position>() + size_of::<O::Stored>() + 2 * size_of::<O::Axis>()
    }

    /// Filters `image`, `width` pixels `P` by `height`, in place, using
    /// ordinal type `O`: each channel on its own, but alpha, which it leaves
    /// alone.
    ///
    /// Tiles read the image's original pixels, so a tile's solutions wait in
    /// a ring of rows of tiles for each filtered channel until every tile
    /// that reads the pixels they replace has read them, and are then
    /// written back. Each column of tiles goes down the image a tile at a
    /// time, as the tile above it forwards it a row and its slot of the ring
    /// frees, and the columns run in parallel, as far ahead of each other as
    /// the ring lets them; see `InPlace`.
    ///
    /// A grayscale image's tiles read it in place; the tiles of an image of
    /// several channels each copy its channels out into planes of their own.
    #[tracing::instrument(level = "debug", skip_all, fields(P = type_name::<P>(), O = type_name::<O>()))]
    fn apply_impl<P: Pixel<Subpixel: OrdinalType>, O: Ordinal, A: Arch>(
        &self,
        arch: A,
        image: &mut [P::Subpixel],
        (width, height): (usize, usize),
    ) {
        let layout = self.layout::<P, O, A>(width, height);
        // Without scratch up front: callers may filter many small images at
        // once, each on few of the threads.
        let mut buffers = Buffers::<P, O>::new(&layout, &self.kernel, 0, 0);
        let (tiles_waiting, write_backs_waiting) = layout.counters(false);
        let states = layout.states();
        let state = InPlace::<P, O, A> {
            filter: self,
            arch,
            layout,
            image: Shared::new(image),
            ring: Shared::new(&mut buffers.image_and_ring),
            forwarded: Shared::new(&mut buffers.forwarded),
            pool: &buffers.pool,
            tiles_waiting: &tiles_waiting,
            write_backs_waiting: &write_backs_waiting,
            states: &states,
        };
        rayon::scope(|scope| {
            // The tiles that wait for nothing: those of the bands whose
            // slots of the ring are free from the start.
            for band in 0..min(layout.ring_bands(), layout.bands()) {
                for column in 0..layout.columns() {
                    state.ready(scope, band, column);
                }
            }
        });
    }

    /// How an image of `width` by `height` pixels `P` splits into tiles for
    /// ordinal type `O`, with all its rows in one buffer.
    fn layout<P: Pixel<Subpixel: OrdinalType>, O: Ordinal, A: Arch>(
        &self,
        width: usize,
        height: usize,
    ) -> Layout {
        Layout {
            width,
            height,
            channels: usize::from(P::CHANNEL_COUNT),
            filtered: usize::from(P::CHANNEL_COUNT) - usize::from(P::HAS_ALPHA),
            radius: self.kernel.radius,
            tile_side: self.tile_side::<O, P::Subpixel, A>(width, rayon::current_num_threads()),
            image_rows: height,
        }
    }

    /// Makes a `StripDriver` for an image of `width` by `height` pixels `P`,
    /// with a copy of this filter.
    pub(crate) fn strip_driver<P: Pixel<Subpixel: OrdinalType> + 'static>(
        &self,
        width: usize,
        height: usize,
    ) -> Box<dyn StripDriver<P::Subpixel>> {
        let filter = self.clone();
        match arch::fast_pdep() {
            Some(arch) => filter.strips_with::<P, _>(arch, width, height),
            None => filter.strips_with::<P, _>(Native::default(), width, height),
        }
    }

    fn strips_with<P: Pixel<Subpixel: OrdinalType> + 'static, A: Arch + 'static>(
        self,
        arch: A,
        width: usize,
        height: usize,
    ) -> Box<dyn StripDriver<P::Subpixel>> {
        if P::Subpixel::MAXIMUM_QUANTIZED_RADIUS.is_some_and(|max| self.kernel.radius <= max) {
            Box::new(Streaming::<P, u8, A>::new(self, arch, width, height))
        } else if !self.wide_tiles::<P::Subpixel, A>(width, rayon::current_num_threads()) {
            Box::new(Streaming::<P, u16, A>::new(self, arch, width, height))
        } else {
            Box::new(Streaming::<P, Blocks, A>::new(self, arch, width, height))
        }
    }

    /// Solves `tile` of `image`, of pixels `P`, into its planes of the ring.
    #[tracing::instrument(level = "debug", skip_all, fields(P = type_name::<P>(), O = type_name::<O>()))]
    fn process_tile<P: Pixel<Subpixel: OrdinalType>, O: Ordinal>(
        &self,
        arch: impl Arch,
        image: &Shared<P::Subpixel>,
        mut tile: Tile<P::Subpixel>,
        scratch: &mut WorkerScratch<O, P::Subpixel>,
    ) {
        // A constant, so that rustc instantiates only the code for `P`'s
        // number of channels.
        if const { P::CHANNEL_COUNT == 1 } {
            self.process_gray::<P, O>(arch, image, &mut tile, &mut scratch.block);
            return;
        }
        let (buffers, held) = scratch.planes.as_mut().expect("several channels");
        let filtered = tile.layout.filtered;
        for first in (0..filtered).step_by(CHANNEL_GROUP) {
            let size = (image, &mut tile, first);
            let buffers = (&mut scratch.block, &mut *buffers, &mut *held);
            // The group's size as a constant, for the copies' loops.
            match min(filtered - first, CHANNEL_GROUP) {
                1 => self.process_group::<P, O, 1>(arch, size, buffers),
                2 => self.process_group::<P, O, 2>(arch, size, buffers),
                3 => self.process_group::<P, O, 3>(arch, size, buffers),
                _ => self.process_group::<P, O, CHANNEL_GROUP>(arch, size, buffers),
            }
        }
    }

    /// Solves `tile` of `image`, a grayscale image, whose samples are its
    /// rows one after another, so the tile reads them where they are: those
    /// past the end of a buffer of fewer rows than the image follow it in
    /// copies of its first rows; see `Streaming`.
    fn process_gray<P: Pixel<Subpixel: OrdinalType>, O: Ordinal>(
        &self,
        arch: impl Arch,
        image: &Shared<P::Subpixel>,
        tile: &mut Tile<P::Subpixel>,
        scratch: &mut BlockScratch<O, P::Subpixel>,
    ) {
        let (radius, diameter) = (self.kernel.radius, self.kernel.diameter());
        let Layout {
            width,
            height,
            image_rows: buffer_rows,
            ..
        } = *tile.layout;
        let (rows, cols) = (tile.rows(), tile.cols());
        let tile_rows = rows.start..rows.end + usize::from(tile.has_next()) + diameter;
        // The tile's rows of the image, as the image's own positions.
        let image_rows =
            max(tile_rows.start, radius) - radius..min(tile_rows.end, radius + height) - radius;
        let start = image_rows.start % buffer_rows;
        // SAFETY: no write-back reaches these rows until this tile is done;
        // see `InPlace`.
        let rows = unsafe { image.get(start * width..(start + image_rows.len()) * width) };
        let above = image_rows.start + radius - tile_rows.start;
        let input_tile = PaddedView::new(View::new(rows, width), radius).sub(
            radius - above..radius - above + tile_rows.len(),
            cols.start..cols.end + diameter,
        );
        let has_next_tile = tile.has_next();
        let clip = self.clip(tile);
        let (output, from_above, to_below) = tile.channel(0);
        if let Some(from_above) = from_above {
            scratch.filter.forwarded = *from_above;
        }
        let split = scratch.split();
        let ordinal = Omnigram::transform(input_tile, split.tile, arch);
        OrdinalFilter::new(&self.kernel, self.percentile, clip, &ordinal.omnigram, arch)
            .apply::<O, P::Subpixel>(
                ordinal.image,
                from_above.is_some(),
                has_next_tile,
                output,
                split.first_row,
                split.filter,
            );
        if let Some(to_below) = to_below {
            *to_below = scratch.filter.forwarded;
        }
    }

    /// Solves the `N` channels from `first` of `tile`: one pass over the
    /// input tile's pixels copies them into planes of their own in
    /// `buffers`, but for the rows the planes `held` from the tile above in
    /// its column, and each plane is solved into its channel's plane of the
    /// ring.
    fn process_group<P: Pixel<Subpixel: OrdinalType>, O: Ordinal, const N: usize>(
        &self,
        arch: impl Arch,
        (image, tile, first): (&Shared<P::Subpixel>, &mut Tile<P::Subpixel>, usize),
        (scratch, buffers, held): GroupScratch<'_, O, P::Subpixel>,
    ) {
        let (radius, diameter) = (self.kernel.radius, self.kernel.diameter());
        let channels = usize::from(P::CHANNEL_COUNT);
        let Layout {
            width,
            height,
            image_rows: buffer_rows,
            ..
        } = *tile.layout;
        let row_len = width * channels;
        let (rows, cols) = (tile.rows(), tile.cols());
        // The part of a range of the image surrounded by `radius` zeros that
        // lies in the image, as the image's own positions. Every tile
        // overlaps the image, whose pixels it is the window of.
        let inside = |range: &Range<usize>, extent: usize| {
            max(range.start, radius) - radius..min(range.end, radius + extent) - radius
        };
        let tile_cols = cols.start..cols.end + diameter;
        let image_cols = inside(&tile_cols, width);
        let tile_rows = rows.start..rows.end + usize::from(tile.has_next()) + diameter;
        let image_rows = inside(&tile_rows, height);
        let plane_len = image_rows.len() * image_cols.len();
        // The rows the planes hold already, the original pixels of a tile
        // above, moved to where this tile has them, and the rest copied out.
        // Filtered a strip at a time, columns that read the same columns of
        // the image may leave planes of a tile below, which hold no prefix.
        let kept = if held.first == first
            && held.cols == image_cols
            && held.rows.start <= image_rows.start
        {
            max(image_rows.start, held.rows.start)..min(image_rows.end, held.rows.end)
        } else {
            0..0
        };
        let mut planes = buffers.planes::<N>();
        let kept_end = if kept.is_empty() {
            image_rows.start
        } else {
            let start = (kept.start - held.rows.start) * image_cols.len();
            for plane in &mut planes {
                plane.copy_within(start..start + kept.len() * image_cols.len(), 0);
            }
            kept.end
        };
        {
            let start = (kept_end - image_rows.start) * image_cols.len();
            let mut planes = planes
                .each_mut()
                .map(|plane| plane[start..plane_len].chunks_exact_mut(image_cols.len()));
            for y in kept_end..image_rows.end {
                let values = planes
                    .each_mut()
                    .map(|plane| plane.next().expect("a row per row"));
                let start = y % buffer_rows * row_len + image_cols.start * channels;
                // SAFETY: no write-back reaches these pixels until this tile
                // is done; see `InPlace`.
                let pixels = unsafe { image.get(start..start + image_cols.len() * channels) };
                split_channels::<P, N>(pixels, first, values);
            }
        }
        *held = Held {
            first,
            cols: image_cols.clone(),
            rows: image_rows.clone(),
        };
        // Where the bordered image's rows and columns start in a plane.
        let above = image_rows.start + radius - tile_rows.start;
        let before = image_cols.start + radius - tile_cols.start;
        for (k, plane) in zip(first.., &planes) {
            let plane = &plane[..plane_len];
            let input_tile = PaddedView::new(View::new(plane, image_cols.len()), radius).sub(
                radius - above..radius - above + tile_rows.len(),
                radius - before..radius - before + tile_cols.len(),
            );
            let has_next_tile = tile.has_next();
            let clip = self.clip(tile);
            // Each channel forwards its own row from tile to tile.
            let (output, from_above, to_below) = tile.channel(k);
            if let Some(from_above) = from_above {
                scratch.filter.forwarded = *from_above;
            }
            let split = scratch.split();
            let ordinal = Omnigram::transform(input_tile, split.tile, arch);
            OrdinalFilter::new(&self.kernel, self.percentile, clip, &ordinal.omnigram, arch)
                .apply::<O, P::Subpixel>(
                ordinal.image,
                from_above.is_some(),
                has_next_tile,
                output,
                split.first_row,
                split.filter,
            );
            if let Some(to_below) = to_below {
                *to_below = scratch.filter.forwarded;
            }
        }
    }

    /// Chooses the compact or exact ordinal representation for the image radius.
    #[tracing::instrument(level = "debug", skip_all, fields(P = type_name::<P>(), A = type_name::<A>()))]
    fn apply_with<P: Pixel<Subpixel: OrdinalType>, A: Arch>(
        &self,
        arch: A,
        image: &mut [P::Subpixel],
        size: (usize, usize),
    ) {
        if P::Subpixel::MAXIMUM_QUANTIZED_RADIUS.is_some_and(|max| self.kernel.radius <= max) {
            self.apply_impl::<P, u8, _>(arch, image, size);
        } else if !self.wide_tiles::<P::Subpixel, A>(size.0, rayon::current_num_threads()) {
            self.apply_impl::<P, u16, _>(arch, image, size);
        } else {
            self.apply_impl::<P, Blocks, _>(arch, image, size);
        }
    }

    /// Applies the filter to `img` in place, without copying it into a padded
    /// image; see `MedianFilter::apply`.
    #[tracing::instrument(level = "debug", skip_all, fields(P = type_name::<P>()))]
    pub(crate) fn apply_image<
        P: Pixel<Subpixel: OrdinalType>,
        Container: DerefMut<Target = [P::Subpixel]>,
    >(
        &self,
        img: &mut ImageBuffer<P, Container>,
    ) {
        let (width, height) = img.dimensions();
        let (width, height) = (width as usize, height as usize);
        if self.radius() == 0 || width == 0 || height == 0 {
            return;
        }
        let image = &mut (**img)[..width * height * usize::from(P::CHANNEL_COUNT)];
        // Filters with the best implementation of `Arch` for this processor.
        match arch::fast_pdep() {
            Some(arch) => self.apply_with::<P, _>(arch, image, (width, height)),
            None => self.apply_with::<P, _>(Native::default(), image, (width, height)),
        }
    }
}

/// A worker's buffers: those every tile needs, for an image of several
/// channels, the planes it copies a tile's channels into, with the part of
/// the image they hold.
struct WorkerScratch<O: Ordinal, C: OrdinalType> {
    block: BlockScratch<O, C>,
    planes: Option<(ChannelScratch<C>, Held)>,
}

impl<O: Ordinal, C: OrdinalType> WorkerScratch<O, C> {
    /// Buffers for the tiles that `layout` splits an image of pixels `P`
    /// into, for windows of `kernel`.
    fn new<P: Pixel<Subpixel = C>>(layout: &Layout, kernel: &CircularKernel) -> Self {
        let size = layout.tile_size(kernel);
        Self {
            block: BlockScratch::new(size),
            planes: const { P::CHANNEL_COUNT > 1 }.then(|| {
                let channels = min(layout.filtered, CHANNEL_GROUP);
                (ChannelScratch::new(size, channels), Held::default())
            }),
        }
    }
}

/// A worker's scratch, borrowed to solve one group of channels.
type GroupScratch<'a, O, C> = (
    &'a mut BlockScratch<O, C>,
    &'a mut ChannelScratch<C>,
    &'a mut Held,
);

/// The part of the image a worker's planes hold: the group of channels from
/// `first`, in the image's `cols` columns and `rows` rows.
#[derive(Default)]
struct Held {
    first: usize,
    cols: Range<usize>,
    rows: Range<usize>,
}

/// How an image splits into rows ("bands") and columns of tiles, and the
/// ring its tiles solve into; see `InPlace`.
#[derive(Clone, Copy)]
struct Layout {
    width: usize,
    height: usize,
    channels: usize,
    /// Channels filtered: all but alpha.
    filtered: usize,
    radius: usize,
    tile_side: usize,
    /// Rows of the image its buffer holds: row `y` is its row
    /// `y % image_rows`, so that a buffer of fewer rows than the image can
    /// hold the part of it being filtered.
    image_rows: usize,
}

impl Layout {
    /// Output rows of a band, but for the image's last: each tile leaves its
    /// last row to the next, which starts from it.
    const fn band_height(&self) -> usize {
        self.tile_side - 1
    }

    /// Rows and columns of tiles.
    const fn bands(&self) -> usize {
        self.height.div_ceil(self.band_height())
    }

    const fn columns(&self) -> usize {
        self.width.div_ceil(self.tile_side)
    }

    /// The most that a tile holds for windows of `kernel`. Its output, with
    /// the row it forwards to the next, is at most `tile_side` rows and
    /// columns, and its input reaches a radius past that on every side.
    fn tile_size(&self, kernel: &CircularKernel) -> TileSize {
        let (rows, cols) = (
            min(self.tile_side, self.height),
            min(self.tile_side, self.width),
        );
        let diameter = kernel.diameter();
        TileSize {
            pixels: (rows + diameter) * (cols + diameter),
            // One padded row per output column after the first.
            transposed: (cols - 1) * transposed_row_len(diameter),
            window: kernel.support,
        }
    }

    /// How many columns of tiles to either side, and rows of tiles below,
    /// read a tile's output pixels.
    const fn reach(&self) -> usize {
        self.radius.div_ceil(self.tile_side)
    }

    const fn below(&self) -> usize {
        self.radius.div_ceil(self.band_height())
    }

    /// How many rows of tiles above read a tile's output pixels: a tile
    /// reads a radius below the row it forwards, its last but one.
    const fn above(&self) -> usize {
        (self.radius + 1).div_ceil(self.band_height())
    }

    /// The bands of tiles that read `band`'s output pixels.
    fn readers(&self, band: usize) -> Range<usize> {
        band.saturating_sub(self.above())..min(band + self.below() + 1, self.bands())
    }

    /// The bands whose output pixels `band`'s tiles read.
    fn read_by(&self, band: usize) -> Range<usize> {
        band.saturating_sub(self.below())..min(band + self.above() + 1, self.bands())
    }

    /// The columns of tiles that read `column`'s output pixels, and whose
    /// output pixels its tiles read.
    fn near(&self, column: usize) -> Range<usize> {
        column.saturating_sub(self.reach())..min(column + self.reach() + 1, self.columns())
    }

    /// Each tile's state, as `InPlace::states` describes.
    fn states(&self) -> Vec<AtomicU8> {
        (0..self.bands() * self.columns())
            .map(|_| AtomicU8::new(0))
            .collect()
    }

    /// The forwarded rows a tile of `band` and `column` starts from, one
    /// per filtered channel: one slot per band of the ring, so that a tile
    /// that starts while the one above runs writes no slot that one does.
    const fn forwarded_slot(&self, band: usize, column: usize) -> Range<usize> {
        let first = (band % self.ring_bands() * self.columns() + column) * self.filtered;
        first..first + self.filtered
    }

    /// Rows of tiles the ring holds. A tile's slot of the ring frees once
    /// the tiles below have read the pixels its solutions replace, so the
    /// ring has room for that many rows of tiles and one more, and another
    /// so that a column needn't wait for its neighbours at every tile.
    const fn ring_bands(&self) -> usize {
        self.below() + 2
    }

    /// Rows of the image the ring holds.
    const fn ring_rows(&self) -> usize {
        self.ring_bands() * self.band_height()
    }

    /// A band's output rows of the image.
    fn band_rows(&self, band: usize) -> Range<usize> {
        let top = band * self.band_height();
        top..min(top + self.band_height(), self.height)
    }

    /// A column's output columns of the image.
    fn column_cols(&self, column: usize) -> Range<usize> {
        let left = column * self.tile_side;
        left..min(left + self.tile_side, self.width)
    }

    /// The ring row of a band's first output row.
    const fn ring_top(&self, band: usize) -> usize {
        band % self.ring_bands() * self.band_height()
    }

    /// How many of the image's rows a band's tiles read: those of their
    /// windows, which reach a radius below the row each forwards to the next,
    /// and one more, which a tile of several channels copies too.
    fn rows_read(&self, band: usize) -> usize {
        let rows = self.band_rows(band);
        let solved = rows.len() + usize::from(band + 1 < self.bands());
        min(rows.start + solved + self.radius + 1, self.height)
    }

    /// The counts of what each tile and write-back waits for (see
    /// `InPlace`), with each tile also waiting for its rows of the image to
    /// arrive if `input`.
    fn counters(&self, input: bool) -> (Vec<AtomicUsize>, Vec<AtomicUsize>) {
        let (columns, ring_bands) = (self.columns(), self.ring_bands());
        let counters = |count: &dyn Fn(usize, usize) -> usize| {
            (0..self.bands() * columns)
                .map(|i| AtomicUsize::new(count(i / columns, i % columns)))
                .collect::<Vec<_>>()
        };
        (
            counters(&|band, _| usize::from(band >= ring_bands) + usize::from(input)),
            counters(&|band, column| self.readers(band).len() * self.near(column).len()),
        )
    }
}

/// The buffers an in-place filter of an image of pixels `P` with ordinal
/// type `O` needs besides the image: its ring, forwarded rows and workers'
/// scratch.
struct Buffers<P: Pixel<Subpixel: OrdinalType>, O: Ordinal> {
    /// The rows a `Streaming` filter holds of its image, if it is one, and
    /// then the ring. In one allocation, since allocators such as mimalloc
    /// give a large one its own size but take a page of several megabytes
    /// for each smaller size.
    image_and_ring: Vec<P::Subpixel>,
    forwarded: Vec<[PixelOffset; MedianFilter::MAX_OUTPUT_TILE_COLS]>,
    /// The scratch no worker is using. A worker that finds none allocates
    /// its own.
    pool: Mutex<Vec<WorkerScratch<O, P::Subpixel>>>,
}

impl<P: Pixel<Subpixel: OrdinalType>, O: Ordinal> Buffers<P, O> {
    /// The buffers for windows of `kernel`, with room for `image_len`
    /// subpixels of the image and the scratch of `workers` workers.
    fn new(layout: &Layout, kernel: &CircularKernel, image_len: usize, workers: usize) -> Self {
        let ring_len = layout.filtered * layout.ring_rows() * layout.width;
        Self {
            image_and_ring: bytemuck::zeroed_vec(image_len + ring_len),
            forwarded: bytemuck::zeroed_vec(
                layout.ring_bands() * layout.columns() * layout.filtered,
            ),
            pool: Mutex::new(
                (0..workers)
                    .map(|_| WorkerScratch::new::<P>(layout, kernel))
                    .collect(),
            ),
        }
    }
}

/// Where the tasks of an `InPlace` filter run: in a `rayon::Scope` that
/// waits for them all, or for an image filtered a strip at a time, on
/// Rayon's pool, each counted in `Detached`.
trait Spawn<'s>: Sync {
    fn spawn(&self, task: impl FnOnce(&Self) + Send + 's);
    /// Marks a column of `band` written back.
    fn written(&self, _band: usize) {}
    /// Whether the filter was dropped, so that its tasks should stop.
    fn cancelled(&self) -> bool {
        false
    }
}

impl<'s> Spawn<'s> for rayon::Scope<'s> {
    fn spawn(&self, task: impl FnOnce(&Self) + Send + 's) {
        Self::spawn(self, task);
    }
}

/// What a `Streaming` filter shares with its tasks. Its tasks run on
/// Rayon's pool, detached, and the last of them to finish frees the
/// filter's memory.
struct Detached {
    /// How many columns of each band are still to be written back. The
    /// task that writes back a band's last column wakes `waker`.
    unwritten: Vec<AtomicUsize>,
    waker: AtomicWaker,
    /// How many tasks are running, plus one until the filter is dropped.
    users: AtomicUsize,
    /// Set when the filter is dropped.
    cancelled: AtomicBool,
    /// Frees the filter's memory, this included.
    free: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

impl Detached {
    /// Called when a task finishes, or the filter is dropped. The last call
    /// frees the memory.
    fn release(&self) {
        if self.users.fetch_sub(1, Ordering::Release) == 1 {
            // Sees every other user's writes before freeing.
            atomic::fence(Ordering::Acquire);
            let free = self.free.lock().expect("no worker panicked").take();
            free.expect("freed once")();
        }
    }
}

impl Spawn<'static> for &'static Detached {
    fn spawn(&self, task: impl FnOnce(&Self) + Send + 'static) {
        let detached = *self;
        // Can't free the memory meanwhile: the caller is a user too.
        detached.users.fetch_add(1, Ordering::Relaxed);
        rayon::spawn(move || {
            task(&detached);
            detached.release();
        });
    }

    fn written(&self, band: usize) {
        if self.unwritten[band].fetch_sub(1, Ordering::AcqRel) == 1 {
            self.waker.wake();
        }
    }

    fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }
}

/// Spins until `poll` returns a value, running the pool's tasks meanwhile if
/// called on a thread of it, which may be its only one, and isn't to block.
pub fn spin_until<T>(mut poll: impl FnMut() -> Option<T>) -> T {
    loop {
        if let Some(value) = poll() {
            return value;
        }
        if rayon::yield_now() != Some(rayon::Yield::Executed) {
            std::thread::yield_now();
        }
    }
}

/// The state of an in-place filter of an image of pixels `P` with ordinal
/// type `O`, shared by the tasks that solve its tiles and write them back.
///
/// The image is split into rows ("bands") and columns of tiles. Tile
/// `(band, column)` reads the image's original pixels within a radius of
/// its output and solves into slot `band % ring_bands` of its column of the
/// ring; the write-back of `(band, column)` then copies that slot over the
/// tile's output pixels. So:
///
/// - A tile waits for the write-back of the tile `ring_bands` above it,
///   which frees its slot: `tiles_waiting` counts that. Filtered a strip at
///   a time, it also waits for its rows of the image to arrive. Then it is
///   ready.
/// - A write-back waits for every tile that reads the pixels it replaces:
///   those from `above` rows of tiles up to `below` rows down, in the
///   columns within `reach`, which `write_backs_waiting` counts.
///
/// A tile starts from the row of solutions the tile above forwards it, if
/// that one is done, and otherwise solves its first row itself, which costs
/// a few percent more. A thread goes down its column, each tile starting
/// from the last, while the next is ready, and offers each next tile to the
/// pool as it starts the one above: a thread with nothing else to do takes
/// it, and goes down the column from there. So columns split only where
/// threads would otherwise wait, and slow or busy ones take less of the
/// work. Whichever task takes a count to zero starts the work that waited
/// on it: a ready tile, if the one above has started, as a task of its own,
/// and a write-back, a short copy, right away. The tasks reach the image,
/// ring and forwarded rows through `Shared`, each only the parts these
/// waits give it alone.
struct InPlace<'a, P: Pixel<Subpixel: OrdinalType>, O: Ordinal, A: Arch> {
    filter: &'a MedianFilter,
    arch: A,
    layout: Layout,
    /// The image's rows, as `Layout::image_rows` places them.
    image: Shared<'a, P::Subpixel>,
    /// Each filtered channel's plane of `ring_rows` rows of the image's
    /// width, one after another.
    ring: Shared<'a, P::Subpixel>,
    /// The rows forwarded from tile to tile, for each filtered channel, in
    /// the slots `Layout::forwarded_slot` places them.
    forwarded: Shared<'a, [PixelOffset; MedianFilter::MAX_OUTPUT_TILE_COLS]>,
    pool: &'a Mutex<Vec<WorkerScratch<O, P::Subpixel>>>,
    tiles_waiting: &'a [AtomicUsize],
    write_backs_waiting: &'a [AtomicUsize],
    /// Each tile's state: `READY`, `CLAIMED` and `SOLVED` bits.
    states: &'a [AtomicU8],
}

impl<P: Pixel<Subpixel: OrdinalType>, O: Ordinal, A: Arch> InPlace<'_, P, O, A> {
    /// A tile waits for nothing more.
    const READY: u8 = 1;
    /// A task has taken the tile to solve.
    const CLAIMED: u8 = 2;
    /// The tile is solved, and has forwarded its last row.
    const SOLVED: u8 = 4;

    /// Whether a count of waits reaches zero with this one's end.
    fn done(count: &AtomicUsize) -> bool {
        count.fetch_sub(1, Ordering::AcqRel) == 1
    }

    /// The counts of `counters`, one per tile, of each column of `band`.
    fn band<'c>(&self, counters: &'c [AtomicUsize], band: usize) -> &'c [AtomicUsize] {
        let columns = self.layout.columns();
        &counters[band * columns..][..columns]
    }

    const fn state(&self, band: usize, column: usize) -> &AtomicU8 {
        &self.states[band * self.layout.columns() + column]
    }

    /// Whether the tile has `flag`. Sequentially consistent, with
    /// `set`, so that of a tile that starts and the tile below becoming
    /// ready, at least one sees the other.
    fn has(&self, band: usize, column: usize, flag: u8) -> bool {
        self.state(band, column).load(Ordering::SeqCst) & flag != 0
    }

    /// Gives the tile `flag`, and returns whether it had it already.
    fn set(&self, band: usize, column: usize, flag: u8) -> bool {
        self.state(band, column).fetch_or(flag, Ordering::SeqCst) & flag != 0
    }

    /// Takes a worker's buffers from the pool: those that hold the rows of
    /// `column`'s tile above, if any, so that its next tile keeps them.
    fn scratch(&self, column: usize) -> WorkerScratch<O, P::Subpixel> {
        let left = self
            .layout
            .column_cols(column)
            .start
            .saturating_sub(self.filter.kernel.radius);
        let mut pool = self.pool.lock().expect("no worker panicked");
        let held = pool.iter().position(|scratch| {
            scratch
                .planes
                .as_ref()
                .is_some_and(|(_, held)| held.cols.start == left && !held.rows.is_empty())
        });
        match held {
            Some(i) => pool.swap_remove(i),
            None => pool
                .pop()
                .unwrap_or_else(|| WorkerScratch::new::<P>(&self.layout, &self.filter.kernel)),
        }
    }

    /// Marks a tile ready, as its last wait ends, and starts it if the tile
    /// above is done, or offers it if that one has started, which otherwise
    /// offers it as it starts.
    fn ready<'s, S: Spawn<'s>>(&'s self, spawner: &S, band: usize, column: usize) {
        self.set(band, column, Self::READY);
        if band == 0 || self.has(band - 1, column, Self::SOLVED) {
            spawner.spawn(move |spawner| self.solve(spawner, band, column));
        } else if self.has(band - 1, column, Self::CLAIMED) {
            spawner.spawn(move |spawner| self.offered(spawner, band, column));
        }
    }

    /// Takes a tile offered while the tile above runs, once its thread has
    /// nothing else to do: it runs the pool's other tasks first, and leaves
    /// the tile to the column's thread if the tile above is done meanwhile.
    /// Taken while the tile above runs, a tile solves its first row itself,
    /// which only pays where its thread would otherwise wait.
    fn offered<'s, S: Spawn<'s>>(&'s self, spawner: &S, band: usize, column: usize) {
        loop {
            if self.has(band, column, Self::CLAIMED) {
                return;
            }
            if self.has(band - 1, column, Self::SOLVED)
                || rayon::yield_now() != Some(rayon::Yield::Executed)
            {
                break;
            }
        }
        self.solve(spawner, band, column);
    }

    /// Solves a column's tiles from `band` down, unless another task took
    /// it first, as long as each next one is ready, with the same buffers,
    /// and starts what waited for them.
    fn solve<'s, S: Spawn<'s>>(&'s self, spawner: &S, mut band: usize, column: usize) {
        if self.set(band, column, Self::CLAIMED) {
            return;
        }
        let layout = &self.layout;
        let mut scratch = self.scratch(column);
        // A dropped filter's tasks stop after their current tile.
        while !spawner.cancelled() {
            // Offers the next tile to threads with nothing else to do.
            let next = band + 1;
            if next < layout.bands()
                && self.has(next, column, Self::READY)
                && !self.has(next, column, Self::CLAIMED)
            {
                spawner.spawn(move |spawner| self.offered(spawner, next, column));
            }
            let from_above = band > 0 && self.has(band - 1, column, Self::SOLVED);
            let tile = Tile {
                layout,
                band,
                column,
                ring: &self.ring,
                // SAFETY: the tile above, which wrote this slot, is done,
                // and only this tile reads it until the tile `ring_bands`
                // below writes it, which waits for this one.
                from_above: from_above
                    .then(|| unsafe { self.forwarded.get(layout.forwarded_slot(band, column)) }),
                // SAFETY: only this tile writes this slot, until the tile
                // `ring_bands` below, which waits for this one.
                to_below: (next < layout.bands()).then(|| unsafe {
                    self.forwarded.get_mut(layout.forwarded_slot(next, column))
                }),
            };
            self.filter
                .process_tile::<P, O>(self.arch, &self.image, tile, &mut scratch);
            self.set(band, column, Self::SOLVED);

            // The write-backs that waited for this tile.
            for up in layout.read_by(band) {
                let columns = layout.near(column);
                let counts = &self.band(self.write_backs_waiting, up)[columns.clone()];
                for (left, count) in zip(columns, counts) {
                    if Self::done(count) {
                        // A copy, too short to be worth a task of its own.
                        self.write_back(spawner, up, left);
                    }
                }
            }
            if next < layout.bands()
                && self.has(next, column, Self::READY)
                && !self.set(next, column, Self::CLAIMED)
            {
                band = next;
            } else {
                break;
            }
        }
        self.pool.lock().expect("no worker panicked").push(scratch);
    }

    /// Writes a tile's solutions back over its output pixels, and starts
    /// the tile that waited for its slot of the ring.
    fn write_back<'s, S: Spawn<'s>>(&'s self, spawner: &S, band: usize, column: usize) {
        if spawner.cancelled() {
            return;
        }
        let layout = &self.layout;
        let channels = layout.channels;
        let cols = layout.column_cols(column);
        for (y, ring_row) in zip(layout.band_rows(band), layout.ring_top(band)..) {
            let start = (y % layout.image_rows * layout.width + cols.start) * channels;
            // SAFETY: every tile that reads these pixels is done, and no
            // other write-back reaches them.
            let pixels = unsafe { self.image.get_mut(start..start + cols.len() * channels) };
            let plane = |k: usize| {
                let start = (k * layout.ring_rows() + ring_row) * layout.width + cols.start;
                // SAFETY: the tile that solved this slot is done, and the
                // next to use it waits for this write-back.
                unsafe { self.ring.get(start..start + cols.len()) }
            };
            write_back::<P>(pixels, plane);
        }
        spawner.written(band);
        let next = band + layout.ring_bands();
        if next < layout.bands() && Self::done(&self.band(self.tiles_waiting, next)[column]) {
            self.ready(spawner, next, column);
        }
    }
}

/// Filters an image that arrives a strip of rows at a time. It filters in
/// place, in a ring buffer of rows that it lends out for each strip: the
/// image's row `y` is the buffer's row `y % buffer_rows()`.
pub trait StripDriver<C>: Send {
    /// Rows of the image, and subpixels of each.
    fn height(&self) -> usize;
    fn width(&self) -> usize;
    /// Rows of the image that have arrived.
    fn arrived(&self) -> usize;
    /// Rows of the image the buffer holds.
    fn buffer_rows(&self) -> usize;
    /// The most rows of the image a strip should have.
    fn strip_rows(&self) -> usize;
    /// `count` final rows of the image from `first`, which no task reaches,
    /// before the buffer's end.
    fn rows(&self, first: usize, count: usize) -> &[C];
    /// `count` rows of the image from `first`, for them to arrive in: rows
    /// of the buffer the filter no longer needs, before its end.
    fn rows_mut(&mut self, first: usize, count: usize) -> &mut [C];
    /// Starts filtering what it can once `rows` more rows of the image are
    /// in the buffer.
    fn arrive(&mut self, rows: usize);
    /// How many rows from the top of the image are final, once at least
    /// `finished` are, or all of them once all have arrived; until then,
    /// wakes `waker` when that may have changed.
    fn poll_final(&mut self, finished: usize, waker: &Waker) -> Poll<usize>;
}

/// The buffers and counts a `Streaming` filter's tasks share, which outlive
/// them all.
struct Owned<P: Pixel<Subpixel: OrdinalType>, O: Ordinal> {
    filter: MedianFilter,
    buffers: Buffers<P, O>,
    tiles_waiting: Vec<AtomicUsize>,
    write_backs_waiting: Vec<AtomicUsize>,
    states: Vec<AtomicU8>,
    detached: Detached,
}

/// Filters an image of pixels `P`, with ordinal type `O`, that arrives a
/// strip at a time. It runs an `InPlace` filter of a ring buffer of rows on
/// Rayon's pool while more rows arrive; its tiles also wait for their rows
/// to arrive.
struct Streaming<P: Pixel<Subpixel: OrdinalType> + 'static, O: Ordinal, A: Arch + 'static> {
    /// The tasks' state, which borrows the `Owned` buffers. Both are freed
    /// by `Detached::release`.
    state: &'static InPlace<'static, P, O, A>,
    detached: &'static Detached,
    /// Rows of the image that have arrived.
    arrived: usize,
    /// How many of the buffer's first rows it repeats after its end, so
    /// that the rows a grayscale tile reads, which it takes as one slice,
    /// never wrap around; see `MedianFilter::process_gray`.
    mirrored: usize,
    /// The first band whose rows haven't all arrived.
    next_band: usize,
    /// Bands written back, all of them final.
    finished_bands: usize,
}

/// A `Streaming` filter's memory: its `Owned` buffers, and the tasks'
/// state, which borrows them.
struct Leaked<P: Pixel<Subpixel: OrdinalType>, O: Ordinal, A: Arch> {
    owned: NonNull<Owned<P, O>>,
    state: NonNull<InPlace<'static, P, O, A>>,
}

// SAFETY: the thread that frees it is the only one left that uses it.
unsafe impl<P: Pixel<Subpixel: OrdinalType>, O: Ordinal, A: Arch> Send for Leaked<P, O, A> {}

impl<P: Pixel<Subpixel: OrdinalType>, O: Ordinal, A: Arch> Leaked<P, O, A> {
    /// # Safety
    ///
    /// Nothing may use the memory anymore.
    unsafe fn free(self) {
        // SAFETY: both are leaked boxes, and nothing uses them, as the
        // caller guarantees. The state borrows the buffers, so it goes first.
        unsafe {
            drop(Box::from_raw(self.state.as_ptr()));
            drop(Box::from_raw(self.owned.as_ptr()));
        }
    }
}

impl<P: Pixel<Subpixel: OrdinalType> + 'static, O: Ordinal, A: Arch + 'static> Streaming<P, O, A> {
    /// Bands of rows the buffer holds beyond those the filter needs, for it
    /// to go on filtering while the next strip arrives.
    const AHEAD_BANDS: usize = 1;

    fn new(filter: MedianFilter, arch: A, width: usize, height: usize) -> Self {
        let mut layout = filter.layout::<P, O, A>(width, height);
        // The rows a band's tiles read, from the first band not yet written
        // back, which waits for the tiles `below` bands down, and a strip,
        // of at most a band, which arrives before the bands it completes are
        // filtered, and those to filter ahead.
        let rows =
            (layout.below() + 3 + Self::AHEAD_BANDS) * layout.band_height() + layout.radius + 1;
        layout.image_rows = min(rows, height);
        let (tiles_waiting, write_backs_waiting) = layout.counters(true);
        let mirrored = if P::CHANNEL_COUNT == 1 && layout.image_rows < height {
            layout.tile_side + 2 * layout.radius + 1
        } else {
            0
        };
        // The scratch of every thread that can solve tiles, allocated here
        // rather than by each: allocators such as mimalloc serve blocks of a
        // few hundred kilobytes from pages of several megabytes that belong
        // to one thread, so every thread would take a page for one scratch.
        let workers = min(
            rayon::current_num_threads(),
            layout.bands() * layout.columns(),
        );
        let image_len = (layout.image_rows + mirrored) * width * layout.channels;
        let buffers = Buffers::new(&layout, &filter.kernel, image_len, workers);
        let owned = Box::into_raw(Box::new(Owned::<P, O> {
            filter,
            buffers,
            tiles_waiting,
            write_backs_waiting,
            states: layout.states(),
            detached: Detached {
                unwritten: (0..layout.bands())
                    .map(|_| AtomicUsize::new(layout.columns()))
                    .collect(),
                waker: AtomicWaker::new(),
                // The filter itself.
                users: AtomicUsize::new(1),
                cancelled: AtomicBool::new(false),
                free: Mutex::new(None),
            },
        }));
        // SAFETY: just leaked, and freed only by `Leaked::free`.
        let Owned {
            filter,
            buffers:
                Buffers {
                    image_and_ring,
                    forwarded,
                    pool,
                },
            tiles_waiting,
            write_backs_waiting,
            states,
            detached,
        } = unsafe { &mut *owned };
        let (image, ring) = image_and_ring.split_at_mut(image_len);
        let state = Box::into_raw(Box::new(InPlace {
            filter,
            arch,
            layout,
            image: Shared::new(image),
            ring: Shared::new(ring),
            forwarded: Shared::new(forwarded),
            pool,
            tiles_waiting,
            write_backs_waiting,
            states,
        }));
        let leaked = Leaked {
            owned: NonNull::new(owned).expect("a box"),
            state: NonNull::new(state).expect("a box"),
        };
        // SAFETY: `Detached::release` calls it once nothing uses the memory.
        *detached.free.get_mut().expect("not shared yet") =
            Some(Box::new(move || unsafe { leaked.free() }));
        Self {
            // SAFETY: just leaked, and freed only once nothing uses it.
            state: unsafe { &*state },
            detached,
            arrived: 0,
            mirrored,
            next_band: 0,
            finished_bands: 0,
        }
    }

    /// Subpixels in a row of the image.
    const fn row_len(&self) -> usize {
        self.state.layout.width * self.state.layout.channels
    }
}

impl<P: Pixel<Subpixel: OrdinalType> + 'static, O: Ordinal, A: Arch + 'static> Drop
    for Streaming<P, O, A>
{
    fn drop(&mut self) {
        // Running tasks stop after their current tile, and the last of them
        // frees the filter's memory.
        self.detached.cancelled.store(true, Ordering::Relaxed);
        self.detached.release();
    }
}

impl<P: Pixel<Subpixel: OrdinalType> + 'static, O: Ordinal, A: Arch + 'static>
    StripDriver<P::Subpixel> for Streaming<P, O, A>
{
    fn height(&self) -> usize {
        self.state.layout.height
    }

    fn width(&self) -> usize {
        self.state.layout.width
    }

    fn arrived(&self) -> usize {
        self.arrived
    }

    fn buffer_rows(&self) -> usize {
        self.state.layout.image_rows
    }

    fn strip_rows(&self) -> usize {
        self.state.layout.band_height()
    }

    fn rows(&self, first: usize, count: usize) -> &[P::Subpixel] {
        if count == 0 {
            return &[];
        }
        let first = first % self.buffer_rows();
        let row_len = self.row_len();
        // SAFETY: final rows, which no task reaches, as the caller
        // guarantees.
        unsafe {
            self.state
                .image
                .get(first * row_len..(first + count) * row_len)
        }
    }

    fn rows_mut(&mut self, first: usize, count: usize) -> &mut [P::Subpixel] {
        let first = first % self.buffer_rows();
        let row_len = self.row_len();
        // SAFETY: rows the filter no longer needs, which no task reaches.
        unsafe {
            self.state
                .image
                .get_mut(first * row_len..(first + count) * row_len)
        }
    }

    fn arrive(&mut self, rows: usize) {
        let (state, detached) = (self.state, self.detached);
        let layout = state.layout;
        let row_len = self.row_len();
        // Rows that arrived in the buffer's first rows, repeated after its end.
        for y in self.arrived..self.arrived + rows {
            let slot = y % layout.image_rows;
            if slot < self.mirrored {
                let mirror = layout.image_rows + slot;
                // SAFETY: no tile reads the row until its band starts below,
                // nor its mirror, which held a final row.
                unsafe {
                    state
                        .image
                        .get_mut(mirror * row_len..(mirror + 1) * row_len)
                        .copy_from_slice(state.image.get(slot * row_len..(slot + 1) * row_len));
                }
            }
        }
        self.arrived += rows;
        // The tiles of the bands whose rows have all arrived stop waiting
        // for them, and those with nothing else to wait for start.
        while self.next_band < layout.bands() && layout.rows_read(self.next_band) <= self.arrived {
            for (column, count) in zip(0.., state.band(state.tiles_waiting, self.next_band)) {
                if InPlace::<P, O, A>::done(count) {
                    state.ready(&detached, self.next_band, column);
                }
            }
            self.next_band += 1;
        }
    }

    fn poll_final(&mut self, finished: usize, waker: &Waker) -> Poll<usize> {
        let (layout, detached) = (self.state.layout, self.detached);
        let finished = if self.arrived == layout.height {
            layout.height
        } else {
            finished
        };
        // Registered first, so that a band written back from now on wakes it.
        detached.waker.register(waker);
        // A band is final once all its columns are written back.
        self.finished_bands += detached.unwritten[self.finished_bands..]
            .iter()
            .take_while(|unwritten| unwritten.load(Ordering::Acquire) == 0)
            .count();
        // Bands of an image without columns have nothing to write back, but
        // their rows aren't final before they arrive either.
        let final_rows = min(self.finished_bands * layout.band_height(), self.arrived);
        if final_rows >= finished {
            Poll::Ready(final_rows)
        } else {
            Poll::Pending
        }
    }
}

/// A tile to solve, and where its solutions go.
struct Tile<'a, C> {
    layout: &'a Layout,
    /// Its row and column of tiles.
    band: usize,
    column: usize,
    /// Each filtered channel's plane of the ring's rows, one after another.
    ring: &'a Shared<'a, C>,
    /// Each filtered channel's row forwarded from the tile above, if it
    /// starts from those, and to the tile below, if any.
    from_above: Option<&'a [[PixelOffset; MedianFilter::MAX_OUTPUT_TILE_COLS]]>,
    to_below: Option<&'a mut [[PixelOffset; MedianFilter::MAX_OUTPUT_TILE_COLS]]>,
}

impl<C> Tile<'_, C> {
    /// Output rows of the image it writes, before the one it forwards to
    /// the next tile, and output columns.
    fn rows(&self) -> Range<usize> {
        self.layout.band_rows(self.band)
    }

    fn cols(&self) -> Range<usize> {
        self.layout.column_cols(self.column)
    }

    /// Whether a tile below starts from its last row.
    const fn has_next(&self) -> bool {
        self.band + 1 < self.layout.bands()
    }

    /// The tile's output rows of filtered channel `k` in the ring, and the
    /// channel's rows forwarded from above and to below.
    fn channel(
        &mut self,
        k: usize,
    ) -> (
        ViewMut<'_, C>,
        Option<&[PixelOffset; MedianFilter::MAX_OUTPUT_TILE_COLS]>,
        Option<&mut [PixelOffset; MedianFilter::MAX_OUTPUT_TILE_COLS]>,
    ) {
        let layout = self.layout;
        let (rows, cols) = (self.rows(), self.cols());
        let ring_row = k * layout.ring_rows() + layout.ring_top(self.band);
        let first = ring_row * layout.width + cols.start;
        // SAFETY: only this tile reaches its slot of the ring until it is
        // written back; see `InPlace`.
        let output = unsafe {
            self.ring
                .view_mut(first, layout.width, rows.len(), cols.len())
        };
        (
            output,
            self.from_above.map(|rows| &rows[k]),
            self.to_below.as_deref_mut().map(|rows| &mut rows[k]),
        )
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
//
// Not inlined, like `join_channels`: inlined into the tile loop, their
// loops took a scalar path for many rows. Every slice is cut to the
// row's length first, which leaves no index that could fail, so the
// vectorized loops need no scalar one after them for that.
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
        let mut planes = planes.map(bytemuck::cast_slice_mut::<_, u8>);
        for (j, &word) in bytemuck::cast_slice::<_, u32>(pixels).iter().enumerate() {
            let word = u32::from_le(word);
            for (k, plane) in planes.iter_mut().enumerate() {
                #[expect(clippy::cast_possible_truncation, reason = "the channel's byte")]
                {
                    plane[j] = (word >> (8 * k)) as u8;
                }
            }
        }
        return;
    }
    with_first(first, |first| {
        for (j, pixel) in pixels.chunks_exact(channels).enumerate() {
            for (plane, &value) in zip(&mut planes, &pixel[first..][..N]) {
                plane[j] = value;
            }
        }
    });
}

/// Writes a row of the ring back into `pixels`, a row of pixels `P`, from
/// `plane(k)`, the row of filtered channel `k`'s plane.
#[inline(never)]
fn write_back<'a, P: Pixel<Subpixel: OrdinalType>>(
    pixels: &mut [P::Subpixel],
    plane: impl Fn(usize) -> &'a [P::Subpixel],
) {
    if const { P::CHANNEL_COUNT == 1 } {
        pixels.copy_from_slice(plane(0));
        return;
    }
    let filtered = usize::from(P::CHANNEL_COUNT) - usize::from(P::HAS_ALPHA);
    for first in (0..filtered).step_by(CHANNEL_GROUP) {
        let planes = |k| plane(first + k);
        match min(filtered - first, CHANNEL_GROUP) {
            1 => join_channels::<P, 1>(pixels, first, array::from_fn(planes)),
            2 => join_channels::<P, 2>(pixels, first, array::from_fn(planes)),
            3 => join_channels::<P, 3>(pixels, first, array::from_fn(planes)),
            _ => join_channels::<P, CHANNEL_GROUP>(pixels, first, array::from_fn(planes)),
        }
    }
}

/// Writes `planes`, of the `N` channels from `first`, into `pixels`, of
/// pixels `P`, and leaves their other channels as they are.
#[inline]
fn join_channels<P: Pixel<Subpixel: OrdinalType>, const N: usize>(
    pixels: &mut [P::Subpixel],
    first: usize,
    planes: [&[P::Subpixel]; N],
) {
    let channels = usize::from(P::CHANNEL_COUNT);
    let len = pixels.len() / channels;
    let planes = planes.map(|plane| &plane[..len]);
    if const { P::CHANNEL_COUNT == 4 && size_of::<P::Subpixel>() == 1 } && first == 0 {
        // Each pixel as a word, with the planes' bytes in place of the
        // group's, which vectorizes without shuffles.
        let planes = planes.map(bytemuck::cast_slice::<_, u8>);
        let kept = u32::MAX << (8 * N);
        for (j, pixel) in bytemuck::cast_slice_mut::<_, u32>(pixels)
            .iter_mut()
            .enumerate()
        {
            let mut word = u32::from_le(*pixel) & kept;
            for (k, plane) in planes.iter().enumerate() {
                word |= u32::from(plane[j]) << (8 * k);
            }
            *pixel = word.to_le();
        }
        return;
    }
    with_first(first, |first| {
        for (j, pixel) in pixels.chunks_exact_mut(channels).enumerate() {
            for (value, plane) in zip(&mut pixel[first..][..N], &planes) {
                *value = plane[j];
            }
        }
    });
}
