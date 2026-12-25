// Copyright 2025-2026 Ingvar Stepanyan
// Copyright 2025 Google LLC
//
// Ported to Rust from Google's C++ implementation and modified by
// Ingvar Stepanyan.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! A fast median filter with a circular window, for 8- and 16-bit images. It's
//! written in Rust, uses SIMD on x86-64, AArch64 and WebAssembly, and runs on
//! all cores, in the browser too.
//!
//! A median filter replaces each pixel with the median of the pixels around it.
//! That smooths an image but keeps edges sharp, removes specks of noise, and
//! doesn't care about monotonic changes like gamma. Most fast median filters use
//! a square window, which leaves streaky, cross-hatched artifacts. A circular
//! window doesn't, but it used to be much slower.
//!
//! The difference between the two types of filters can be seen in the paper example:
//!
//! ![image](https://github.com/user-attachments/assets/0d76d602-c9a0-4e59-ac6f-5a7a925f6f72)
//!
//! This crate implements Ben Weiss's
//! [Fast Isotropic Median Filtering](https://doi.org/10.1145/3721238.3730763)
//! (SIGGRAPH 2025), which makes circular windows fast at any radius and bit
//! depth. Its output matches the paper's
//! [C++ implementation](https://github.com/google/fast-isotropic-median-filter)
//! pixel for pixel, and it's faster.
//!
//! Many thanks to Ben Weiss, the paper's author, for helping me out and
//! answering my questions about the paper and implementation details.
//!
//! # Usage
//!
//! ```no_run
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use median_filter::median_filter;
//!
//! let mut image = image::open("photo.png")?.to_rgb8(); // or `to_luma16`, ...
//! median_filter(&mut image, 25)?;
//! image.save("filtered.png")?;
//! # Ok(())
//! # }
//! ```
//!
//! [`median_filter`] works on any [`image::ImageBuffer`] with 8- or 16-bit
//! channels, such as [`Luma<u8>`](image::Luma) or [`Rgba<u16>`](image::Rgba),
//! with a radius of up to [`MAX_RADIUS`].
//!
//! It overwrites the image, but every window still sees the original pixels, so
//! clone the image first if you need it. Each channel is filtered separately,
//! alpha is left alone, and pixels beyond the edges count as zero. It runs on
//! Rayon's thread pool.
//!
//! [`MedianFilter`] does the rest. It can pick another percentile of each
//! window instead of the median, from 0.0 for the smallest to 1.0 for the
//! largest, and with [`Edges::Clip`], each window holds only the image's own
//! pixels instead of zeros beyond its edges:
//!
//! ```no_run
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use median_filter::{Edges, MedianFilter};
//!
//! let mut image = image::open("photo.png")?.to_rgb8();
//! let filter = MedianFilter::new(25)?.percentile(0.25)?.edges(Edges::Clip);
//! filter.apply(&mut image);
//! # Ok(())
//! # }
//! ```
//!
//! [`MedianFilter::strips`] filters an image that arrives a strip of rows at a
//! time, such as from a decoder, and hands back each row once it's final, so
//! the whole image is never in memory: it holds about twice the radius and a
//! few strips of rows. Each strip to fill, and each run of finished rows, is an
//! [`ImageBuffer`] over the filter's own memory, so a decoder can write
//! straight into it. It gives the same pixels as [`MedianFilter::apply`],
//! about as fast.
//!
//! SIMD code is chosen at compile time, so build with `-C target-cpu=native` or
//! another target CPU to use its instructions. The only check at run time is for
//! processors with slow `pdep`.

#![warn(
    trivial_casts,
    trivial_numeric_casts,
    clippy::pedantic,
    clippy::nursery,
    unused_qualifications
)]

use image::{ImageBuffer, Pixel};
use std::cmp::min;
use std::error::Error;
use std::fmt::{self, Debug};
use std::mem;
use std::ops::{Deref, DerefMut};
use std::pin::Pin;
use std::task::{Context, Poll, Waker, ready};

pub use filter::MedianFilter;
use ordinal::OrdinalType;
use tile::MAX_WIDE_TILE_SIDE;

mod arch;
mod bits;
mod filter;
mod geometry;
mod kernel;
mod omnigram;
mod ordinal;
mod ordinal_filter;
mod pivot;
mod sort;
mod tile;
mod view;

/// Largest radius [`median_filter`] and [`MedianFilter`] accept.
//
// A wide input tile must still fit, beside the window's diameter, the
// narrowest output tile, and windows this large always use wide tiles. The
// window tests also clamp each coordinate difference to `i8::MAX`, which
// keeps the result only while a clamped difference lands outside every
// window: the squared-distance threshold, `(r + 0.5)²` rounded down, must
// stay below `i8::MAX²`, which holds up to `r = i8::MAX - 1`. The clamp is
// also what the byte coordinates' test needs for its squares: `pmaddubsw`,
// and relaxed SIMD's dot product of signed by 7-bit bytes, take differences
// up to 127, and two squares of those add up within 15 bits.
//
// Wide tiles alone would allow radii up to 252. Going past 126 would
// take, for wide tiles only, as narrow ones leave no output tile from 125:
//
// - A window test that clamps differences to `u8::MAX` and adds squares
//   saturating, compared unsigned, which holds up to radius 254.
// - `PixelOffset`s of 16 bits, as offsets within a window reach its
//   diameter.
// - Larger tiles, or large radii are slow again: 512 pixels a side leave
//   output tiles narrower than the cost model wants from radius 150 or so,
//   and only 8 pixels a side at 252, as byte coordinates left 124. Tiles of
//   1024 pixels a side would take four times the scratch memory per worker,
//   where 512 already took Chrome's renderer from 294 to 420 MiB on four
//   threads.
#[expect(clippy::cast_possible_truncation)]
pub const MAX_RADIUS: u32 = {
    let tiles = (MAX_WIDE_TILE_SIDE - MedianFilter::TILE_SIDE_ALIGNMENT) as u32 / 2;
    let window_test = i8::MAX as u32 - 1;
    if tiles < window_test {
        tiles
    } else {
        window_test
    }
};

/// Why a filter's arguments were rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterError {
    /// The radius is above [`MAX_RADIUS`].
    RadiusTooLarge,
    /// The percentile is outside `0.0..=1.0`, or NaN.
    InvalidPercentile,
}

impl fmt::Display for FilterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RadiusTooLarge => write!(f, "filter radius is above {MAX_RADIUS}"),
            Self::InvalidPercentile => write!(f, "filter percentile is outside 0 to 1"),
        }
    }
}

impl Error for FilterError {}

/// What the windows of pixels near an image's edges hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Edges {
    /// Pixels beyond the edges count as zero, so a window that reaches past
    /// them selects from its pixels in the image and those zeros.
    #[default]
    Zero,
    /// A window holds only its pixels in the image, and the percentile is
    /// taken of those, fewer near the edges.
    Clip,
}

/// Applies a circular-window median filter of `radius` to `img`, in place,
/// with zero padding at its edges.
///
/// The same as [`MedianFilter::new`] with `radius`, applied to `img`; see
/// [`MedianFilter::apply`].
///
/// # Errors
///
/// Returns [`FilterError::RadiusTooLarge`] if `radius` is above
/// [`MAX_RADIUS`].
pub fn median_filter<P, Container>(
    img: &mut ImageBuffer<P, Container>,
    radius: u32,
) -> Result<(), FilterError>
where
    P: Pixel<Subpixel: OrdinalType>,
    Container: DerefMut<Target = [P::Subpixel]>,
{
    MedianFilter::new(radius)?.apply(img);
    Ok(())
}

/// Replaces each pixel of `img`, in place, with the value at `percentile` in
/// the circle of `radius` around it, with zero padding at its edges.
///
/// The same as [`MedianFilter::new`] with `radius` and
/// [`MedianFilter::percentile`] with `percentile`, applied to `img`; see
/// [`MedianFilter::apply`].
///
/// # Errors
///
/// Returns [`FilterError::RadiusTooLarge`] if `radius` is above
/// [`MAX_RADIUS`], and [`FilterError::InvalidPercentile`] if `percentile` is
/// outside `0.0..=1.0` or NaN.
pub fn percentile_filter<P, Container>(
    img: &mut ImageBuffer<P, Container>,
    radius: u32,
    percentile: f32,
) -> Result<(), FilterError>
where
    P: Pixel<Subpixel: OrdinalType>,
    Container: DerefMut<Target = [P::Subpixel]>,
{
    MedianFilter::new(radius)?
        .percentile(percentile)?
        .apply(img);
    Ok(())
}

impl MedianFilter {
    /// A filter of `radius` that selects each window's median, with zero
    /// padding at the image's edges; [`Self::percentile`] and
    /// [`Self::edges`] change those. A `radius` of zero leaves images
    /// unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::RadiusTooLarge`] if `radius` is above
    /// [`MAX_RADIUS`].
    pub fn new(radius: u32) -> Result<Self, FilterError> {
        if radius > MAX_RADIUS {
            return Err(FilterError::RadiusTooLarge);
        }
        Ok(Self::with_options(radius as usize, 0.5, Edges::Zero))
    }

    /// Selects the value at `percentile` of each window instead of the
    /// median: 0.0 for the smallest, 0.5 for the median and 1.0 for the
    /// largest.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::InvalidPercentile`] if `percentile` is outside
    /// `0.0..=1.0` or NaN.
    pub fn percentile(mut self, percentile: f32) -> Result<Self, FilterError> {
        if !(0.0..=1.0).contains(&percentile) {
            return Err(FilterError::InvalidPercentile);
        }
        self.percentile = percentile;
        Ok(self)
    }

    /// Makes the windows of pixels near the image's edges hold what `edges`
    /// says.
    #[must_use]
    pub const fn edges(mut self, edges: Edges) -> Self {
        self.edges = edges;
        self
    }

    /// Replaces each pixel of `img`, in place, with the value the filter
    /// selects in the circle around it.
    ///
    /// Takes pixels of any number of 8- or 16-bit channels, and filters each
    /// channel on its own, but for alpha: a pixel type with
    /// [`HAS_ALPHA`](Pixel::HAS_ALPHA), whose alpha is its last channel, as in
    /// [`image`]'s own, keeps it unchanged.
    ///
    /// Filters the image as it was: each pixel's window holds the original
    /// pixels, never filtered ones. Clone the image first to keep it.
    pub fn apply<P, Container>(&self, img: &mut ImageBuffer<P, Container>)
    where
        P: Pixel<Subpixel: OrdinalType>,
        Container: DerefMut<Target = [P::Subpixel]>,
    {
        self.apply_image(img);
    }

    /// Filters an image of `width` by `height` pixels that arrives a strip of
    /// rows at a time, such as from a decoder. The output is the same as
    /// [`Self::apply`]'s; see [`StripFilter`].
    #[must_use]
    pub fn strips<P: Pixel<Subpixel: OrdinalType> + 'static>(
        &self,
        width: u32,
        height: u32,
    ) -> StripFilter<P> {
        StripFilter {
            driver: self.strip_driver::<P>(width as usize, height as usize),
            finished: 0,
            lent: 0,
        }
    }
}

/// Filters an image that arrives a strip of rows at a time. Made by
/// [`MedianFilter::strips`].
///
/// Use it to filter an image between a decoder and an encoder without
/// holding the whole image in memory. The filter keeps only the rows it
/// still needs: about twice the radius, plus a few strips. It decides how
/// many rows each strip has: usually one band of its work, and fewer where
/// its buffer wraps around or the image ends.
///
/// Strips, and the finished rows each commit returns, come as
/// [`ImageBuffer`]s of the image's width, over the filter's own buffer: their
/// height is how many rows they hold, and their subpixels are a slice through
/// [`Deref`]. They come top to bottom, each after the last, so a caller knows
/// where each goes by counting rows.
///
/// ```no_run
/// # use median_filter::MedianFilter;
/// # fn decode(_: &mut [u8]) {}
/// # fn encode(_: &[u8]) {}
/// let mut filter = MedianFilter::new(25)?.strips::<image::Rgb<u8>>(640, 480);
/// loop {
///     let mut strip = filter.next_strip();
///     if strip.height() == 0 {
///         break;
///     }
///     decode(&mut strip);
///     for rows in filter.commit().wait() {
///         encode(&rows);
///     }
/// }
/// # Ok::<_, median_filter::FilterError>(())
/// ```
pub struct StripFilter<P: Pixel> {
    driver: Box<dyn filter::StripDriver<P::Subpixel>>,
    /// Rows from the top of the image that are final and returned, or given
    /// up by a commit dropped before it completed.
    finished: usize,
    /// Rows `next_strip` lent out after those given, until they're
    /// committed.
    lent: usize,
}

impl<P: Pixel<Subpixel: OrdinalType> + 'static> StripFilter<P> {
    /// The next strip to fill with the image's rows: those after any it lent
    /// out already. Fill it, then [`commit`](Self::commit) it.
    ///
    /// Has no rows once every row has been given, or until the rows lent out
    /// are committed: the filter lends out at most one of its strips at a
    /// time, in two parts where its buffer wraps around.
    pub fn next_strip(&mut self) -> ImageBuffer<P, &mut [P::Subpixel]> {
        self.next_rows(u32::MAX)
    }

    /// The next strip, as [`Self::next_strip`], of at most `most` rows.
    ///
    /// For an image whose rows arrive a few at a time: committed as they
    /// arrive, they need no buffer to wait in for the rest of a strip, and
    /// each row of the output is final as early as it can be.
    pub fn next_rows(&mut self, most: u32) -> ImageBuffer<P, &mut [P::Subpixel]> {
        let width = self.width();
        let first = self.driver.arrived() + self.lent;
        let rows = min(self.strip_len(first), most as usize);
        if rows == 0 {
            return image(width, 0, &mut []);
        }
        // The rows the strip overwrites must be final first. They are once
        // the last commit has completed; if it was dropped before then, this
        // waits for them, spinning.
        let needed = self.overwritten(first + rows);
        if self.finished < needed {
            let cx = Context::from_waker(Waker::noop());
            filter::spin_until(|| {
                self.driver
                    .poll_final(needed, cx.waker())
                    .is_ready()
                    .then_some(())
            });
            self.finished = needed;
        }
        self.lent += rows;
        image(width, rows, self.driver.rows_mut(first, rows))
    }

    /// Hands the rows [`Self::next_strip`] lent out to the filter, which
    /// starts on whatever it can filter now. Returns a future of the rows
    /// this makes final, which may be none.
    #[must_use = "the rows it returns are overwritten by the next strip"]
    pub fn commit(&mut self) -> Commit<'_, P> {
        self.driver.arrive(mem::take(&mut self.lent));
        Commit { filter: Some(self) }
    }

    /// Rows of a strip from the image's row `y`, after those lent out: at
    /// most what the filter asks for in all, and none past the image's end
    /// or the buffer's.
    fn strip_len(&self, y: usize) -> usize {
        let (height, buffer_rows) = (self.driver.height(), self.driver.buffer_rows());
        if y == height {
            return 0;
        }
        let to_end = buffer_rows - y % buffer_rows;
        let left = self.driver.strip_rows() - self.lent;
        min(min(left, to_end), height - y)
    }
}

impl<P: Pixel> StripFilter<P> {
    /// The most rows a strip, or a run of finished rows, can have: as many as
    /// the filter's buffer holds, which every one of them lies within. Known
    /// before the first strip, to make room for them up front.
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "at most the image's height, a `u32`"
    )]
    pub fn max_rows(&self) -> u32 {
        self.driver.buffer_rows() as u32
    }

    /// Rows from the top of the image that rows of the image up to `end`
    /// overwrite in the buffer.
    fn overwritten(&self, end: usize) -> usize {
        end.saturating_sub(self.driver.buffer_rows())
    }

    fn width(&self) -> u32 {
        u32::try_from(self.driver.width()).expect("made from a `u32`")
    }
}

/// An image of `width` by `rows` pixels `P` over `subpixels`, which hold
/// exactly that many.
fn image<P: Pixel, C: Deref<Target = [P::Subpixel]>>(
    width: u32,
    rows: usize,
    subpixels: C,
) -> ImageBuffer<P, C> {
    let rows = u32::try_from(rows).expect("rows of a `u32` height");
    ImageBuffer::from_raw(width, rows, subpixels).expect("whole rows")
}

/// A future of the rows a [`StripFilter::commit`] makes final.
///
/// Await it, or block on it with [`Commit::wait`]. Dropping it gives up
/// those rows.
pub struct Commit<'a, P: Pixel> {
    /// The filter, until the future completes.
    filter: Option<&'a mut StripFilter<P>>,
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
impl<'a, P: Pixel> Commit<'a, P> {
    /// Blocks until the rows are final, and returns them.
    ///
    /// Not available in the browser, whose main thread can't block: await
    /// the future there instead.
    #[must_use = "the rows it returns are overwritten by the next strip"]
    pub fn wait(mut self) -> Finished<'a, P> {
        // On a thread of the Rayon pool the filter runs on, blocking could
        // deadlock if the pool has no other thread, so it spins, running the
        // filter's tasks itself meanwhile.
        if rayon::current_thread_index().is_some() {
            let mut cx = Context::from_waker(Waker::noop());
            return filter::spin_until(|| match Pin::new(&mut self).poll(&mut cx) {
                Poll::Ready(finished) => Some(finished),
                Poll::Pending => None,
            });
        }
        pollster::block_on(self)
    }
}

impl<'a, P: Pixel> Future for Commit<'a, P> {
    type Output = Finished<'a, P>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = &mut *self;
        let filter = this.filter.as_mut().expect("polled once ready");
        // The rows the next strip overwrites, in both its parts, must be
        // final, and returned.
        let (given, height) = (filter.driver.arrived(), filter.driver.height());
        let needed = filter.overwritten(given + min(filter.driver.strip_rows(), height - given));
        let finished = ready!(filter.driver.poll_final(needed, cx.waker()));
        let filter = this.filter.take().expect("polled once ready");
        let first = mem::replace(&mut filter.finished, finished);
        let filter = &*filter;
        // Split where the rows wrap around the buffer's end.
        let rows = finished - first;
        let before_end = if rows == 0 {
            0
        } else {
            let buffer_rows = filter.driver.buffer_rows();
            min(rows, buffer_rows - first % buffer_rows)
        };
        let run = |first, rows| image(filter.width(), rows, filter.driver.rows(first, rows));
        Poll::Ready(Finished {
            runs: [
                run(first, before_end),
                run(first + before_end, rows - before_end),
            ],
        })
    }
}

/// The rows a [`StripFilter::commit`] made final, which its [`Commit`]
/// resolves to: iterate over it for them, top to bottom, in at most two
/// images, split where the filter's buffer wraps around.
pub struct Finished<'a, P: Pixel> {
    runs: [Rows<'a, P>; 2],
}

/// Rows of the filter's buffer, which [`Finished`] yields.
pub type Rows<'a, P> = ImageBuffer<P, &'a [<P as Pixel>::Subpixel]>;

impl<'a, P: Pixel> IntoIterator for Finished<'a, P> {
    type Item = Rows<'a, P>;
    type IntoIter =
        std::iter::Filter<std::array::IntoIter<Rows<'a, P>, 2>, fn(&Rows<'a, P>) -> bool>;

    fn into_iter(self) -> Self::IntoIter {
        self.runs.into_iter().filter(|rows| rows.height() > 0)
    }
}
