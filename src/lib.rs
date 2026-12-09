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
//! few strips of rows. It gives the same pixels as [`MedianFilter::apply`],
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

/// JavaScript bindings
#[cfg(target_arch = "wasm32")]
pub mod wasm;

use image::{ImageBuffer, Pixel};
use std::cmp::min;
use std::error::Error;
use std::fmt::{self, Debug};
use std::ops::{Deref, DerefMut, Range};
use std::pin::Pin;
use std::task::{Context, Poll, Waker, ready};

pub use filter::MedianFilter;
use ordinal::OrdinalType;
use tile::MAX_TILE_SIDE;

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
// An input tile must still fit, beside the window's diameter, the narrowest
// output tile, and windows this large always use 16-bit ordinals. The window
// test also clamps each coordinate difference to `i8::MAX`, which keeps the
// result only while a clamped difference lands outside every window: the
// squared-distance threshold, `(r + 0.5)²` rounded down, must stay below
// `i8::MAX²`, which holds up to `r = i8::MAX - 1`.
#[expect(clippy::cast_possible_truncation)]
pub const MAX_RADIUS: u32 = {
    let tiles = (MAX_TILE_SIDE - MedianFilter::TILE_SIDE_ALIGNMENT) as u32 / 2;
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
        let (width, height) = (width as usize, height as usize);
        let row_len = width * usize::from(P::CHANNEL_COUNT);
        let driver: Box<dyn filter::StripDriver<P::Subpixel>> =
            if self.radius() == 0 || width == 0 || height == 0 {
                Box::new(filter::Unfiltered::new(row_len, height))
            } else {
                self.strip_driver::<P>(width, height)
            };
        StripFilter {
            driver,
            height,
            given: 0,
            finished: 0,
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
/// ```no_run
/// # use median_filter::MedianFilter;
/// # fn decode(_: &mut [u8]) {}
/// # fn encode(_: &[u8]) {}
/// let mut filter = MedianFilter::new(25)?.strips::<image::Rgb<u8>>(640, 480);
/// while let Some(mut strip) = filter.next_strip() {
///     decode(&mut strip);
///     for row in strip.commit().wait().rows() {
///         encode(row);
///     }
/// }
/// # Ok::<_, median_filter::FilterError>(())
/// ```
pub struct StripFilter<P: Pixel> {
    driver: Box<dyn filter::StripDriver<P::Subpixel>>,
    height: usize,
    /// Rows of the image given so far, and rows returned as final so far.
    given: usize,
    finished: usize,
}

impl<P: Pixel<Subpixel: OrdinalType> + 'static> StripFilter<P> {
    /// The next strip to fill with the image's rows, or `None` once every
    /// row has been given. A strip holds whole rows of pixels; its length
    /// says how many.
    pub fn next_strip(&mut self) -> Option<StripMut<'_, P>> {
        let rows = self.strip_len(self.given);
        if rows == 0 {
            return None;
        }
        let capacity = self.driver.buffer_rows();
        debug_assert!(
            self.given + rows <= self.finished + capacity,
            "the strip fits beside rows the filter still needs"
        );
        Some(StripMut { filter: self, rows })
    }

    /// Rows of the strip from the image's row `y`: at most what the filter
    /// asks for, and none past the image's end or the buffer's.
    fn strip_len(&self, y: usize) -> usize {
        if y == self.height {
            return 0;
        }
        let to_end = self.driver.buffer_rows() - self.slot(y);
        min(min(self.driver.strip_rows(), to_end), self.height - y)
    }

    /// The buffer's row that holds the image's row `y`.
    fn slot(&self, y: usize) -> usize {
        y % self.driver.buffer_rows()
    }
}

/// A strip of the image's rows, returned by [`StripFilter::next_strip`].
///
/// It dereferences to the rows' subpixels: fill them, then
/// [`commit`](Self::commit) it.
pub struct StripMut<'a, P: Pixel> {
    filter: &'a mut StripFilter<P>,
    rows: usize,
}

impl<'a, P: Pixel<Subpixel: OrdinalType> + 'static> StripMut<'a, P> {
    /// Starts filtering what the rows given so far allow, and returns the
    /// rows of the image this makes final, which may be none, once they are.
    #[must_use = "the rows it returns are overwritten by the next strip"]
    pub fn commit(self) -> Commit<'a, P> {
        let filter = self.filter;
        filter.given += self.rows;
        filter.driver.arrive(self.rows);
        // The rows the next strip overwrites must be final, and returned.
        let next = filter.strip_len(filter.given);
        let needed = (filter.given + next).saturating_sub(filter.driver.buffer_rows());
        Commit {
            first: filter.finished,
            needed,
            filter: Some(filter),
        }
    }
}

/// The rows of the image a [`StripMut::commit`] makes final, once they are:
/// a future, which [`Commit::wait`] blocks on.
///
/// Dropped before it's ready, it waits for them, spinning.
pub struct Commit<'a, P: Pixel> {
    /// The filter, until it's ready.
    filter: Option<&'a mut StripFilter<P>>,
    first: usize,
    needed: usize,
}

impl<'a, P: Pixel> Commit<'a, P> {
    /// Blocks until the rows are final, and returns them.
    ///
    /// Not available in the browser, whose main thread can't block: await
    /// the future there instead.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    #[must_use = "the rows it returns are overwritten by the next strip"]
    pub fn wait(mut self) -> Finished<'a, P> {
        // On a thread of the Rayon pool the filter runs on, blocking could
        // deadlock if the pool has no other thread, so it spins, running the
        // filter's tasks itself meanwhile.
        if rayon::current_thread_index().is_some() {
            return self.spin();
        }
        pollster::block_on(self)
    }

    fn spin(&mut self) -> Finished<'a, P> {
        let mut cx = Context::from_waker(Waker::noop());
        filter::spin_until(|| match Pin::new(&mut *self).poll(&mut cx) {
            Poll::Ready(finished) => Some(finished),
            Poll::Pending => None,
        })
    }
}

impl<'a, P: Pixel> Future for Commit<'a, P> {
    type Output = Finished<'a, P>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = &mut *self;
        let filter = this.filter.as_mut().expect("polled once ready");
        let finished = ready!(filter.driver.poll_final(this.needed, cx.waker()));
        let filter = this.filter.take().expect("polled once ready");
        filter.finished = finished;
        Poll::Ready(Finished {
            rows: this.first..finished,
            filter,
        })
    }
}

impl<P: Pixel> Drop for Commit<'_, P> {
    fn drop(&mut self) {
        // The next strip overwrites rows that must be final first.
        if self.filter.is_some() {
            self.spin();
        }
    }
}

impl<P: Pixel<Subpixel: OrdinalType> + 'static> Deref for StripMut<'_, P> {
    type Target = [P::Subpixel];

    fn deref(&self) -> &Self::Target {
        let filter = &self.filter;
        filter.driver.rows(filter.slot(filter.given), self.rows)
    }
}

impl<P: Pixel<Subpixel: OrdinalType> + 'static> DerefMut for StripMut<'_, P> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        let first = self.filter.slot(self.filter.given);
        self.filter.driver.rows_mut(first, self.rows)
    }
}

/// The rows a [`StripMut::commit`] made final, which its [`Commit`]
/// resolves to.
pub struct Finished<'a, P: Pixel> {
    filter: &'a StripFilter<P>,
    rows: Range<usize>,
}

impl<P: Pixel<Subpixel: OrdinalType> + 'static> Finished<'_, P> {
    /// The rows' subpixels as at most two slices, split where the filter's
    /// buffer wraps around.
    #[cfg(target_arch = "wasm32")]
    pub(crate) fn runs(&self) -> impl Iterator<Item = &[P::Subpixel]> {
        let (filter, first) = (self.filter, self.filter.slot(self.rows.start));
        let len = self.rows.len();
        let before_end = min(len, filter.driver.buffer_rows() - first);
        [(first, before_end), (0, len - before_end)]
            .into_iter()
            .filter(|&(_, count)| count > 0)
            .map(move |(first, count)| filter.driver.rows(first, count))
    }

    /// Each row's subpixels, top to bottom.
    pub fn rows(&self) -> impl ExactSizeIterator<Item = &[P::Subpixel]> {
        let filter = self.filter;
        self.rows
            .clone()
            .map(move |y| filter.driver.rows(filter.slot(y), 1))
    }
}
