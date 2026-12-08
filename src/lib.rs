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
//! [`percentile_filter`] also takes a percentile and picks that value of each
//! window instead of the median: 0.0 for the smallest, 1.0 for the largest.
//! [`percentile_filter_with_edges`] also takes [`Edges::Clip`], so that each
//! window holds only the image's own pixels instead of zeros beyond its edges.
//!
//! [`StripFilter`] filters an image that arrives a strip of rows at a time, such
//! as from a decoder, and hands back each row once it's final, so the whole
//! image is never in memory: it holds about twice the radius and a few strips
//! of rows. It gives the same pixels as [`percentile_filter`], about as fast.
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

use filter::MedianFilter;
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

/// Largest radius [`median_filter`] and [`percentile_filter`] accept.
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

/// Applies a circular-window median filter with zero padding at image edges,
/// in place.
///
/// The same as [`percentile_filter`] at the 0.5 percentile.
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
    percentile_filter(img, radius, 0.5)
}

/// Replaces each pixel, in place, with the value at `percentile` in the
/// circle of `radius` around it.
///
/// The `percentile` is 0.0 for the smallest, 0.5 for the median and 1.0 for
/// the largest, with zero padding at image edges.
///
/// Takes pixels of any number of 8- or 16-bit channels, and filters each
/// channel on its own, but for alpha: a pixel type with
/// [`HAS_ALPHA`](Pixel::HAS_ALPHA), whose alpha is its last channel, as in
/// [`image`]'s own, keeps it unchanged. A `radius` of zero leaves the image
/// unchanged.
///
/// Filters the image as it was: each pixel's window holds the original
/// pixels, never filtered ones. Clone the image first to keep it.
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
    percentile_filter_with_edges(img, radius, percentile, Edges::Zero)
}

/// A [`percentile_filter`] whose windows near the image's edges hold what
/// `edges` says.
///
/// With [`Edges::Clip`], each window holds only its pixels in the image, and
/// the value at `percentile` is taken of those. With [`Edges::Zero`], it is
/// [`percentile_filter`].
///
/// # Errors
///
/// The same as [`percentile_filter`].
pub fn percentile_filter_with_edges<P, Container>(
    img: &mut ImageBuffer<P, Container>,
    radius: u32,
    percentile: f32,
    edges: Edges,
) -> Result<(), FilterError>
where
    P: Pixel<Subpixel: OrdinalType>,
    Container: DerefMut<Target = [P::Subpixel]>,
{
    if radius > MAX_RADIUS {
        return Err(FilterError::RadiusTooLarge);
    }
    if !(0.0..=1.0).contains(&percentile) {
        return Err(FilterError::InvalidPercentile);
    }
    if radius > 0 {
        MedianFilter::new(radius as usize, percentile, edges).apply(img);
    }
    Ok(())
}

/// A [`percentile_filter`] of an image that arrives a strip of rows at a time.
///
/// Rows come from a decoder, say, and leave the same way, into an encoder:
/// the filter holds only the rows it still needs, about twice the radius and
/// a few strips, rather than the whole image.
///
/// ```no_run
/// # use median_filter::{Edges, StripFilter};
/// # fn decode(_: &mut [u8]) {}
/// # fn encode(_: &[u8]) {}
/// let mut filter = StripFilter::<image::Rgb<u8>>::new(640, 480, 25, 0.5, Edges::Zero, 16)?;
/// while let Some(mut strip) = filter.next_strip() {
///     decode(&mut strip);
///     for row in strip.commit().rows() {
///         encode(row);
///     }
/// }
/// # Ok::<_, median_filter::FilterError>(())
/// ```
pub struct StripFilter<P: Pixel> {
    driver: Box<dyn filter::StripDriver<P::Subpixel>>,
    height: usize,
    strip_rows: usize,
    /// Rows of the image given so far, and rows returned as final so far.
    given: usize,
    finished: usize,
}

impl<P: Pixel<Subpixel: OrdinalType> + 'static> StripFilter<P> {
    /// A filter of an image of `width` by `height` pixels that arrives
    /// `strip_rows` rows at a time, the last strip maybe fewer, whose windows
    /// near the image's edges hold what `edges` says, as for
    /// [`percentile_filter_with_edges`].
    ///
    /// # Errors
    ///
    /// The same as [`percentile_filter`].
    ///
    /// # Panics
    ///
    /// If `strip_rows` is zero.
    pub fn new(
        width: u32,
        height: u32,
        radius: u32,
        percentile: f32,
        edges: Edges,
        strip_rows: u32,
    ) -> Result<Self, FilterError> {
        if radius > MAX_RADIUS {
            return Err(FilterError::RadiusTooLarge);
        }
        if !(0.0..=1.0).contains(&percentile) {
            return Err(FilterError::InvalidPercentile);
        }
        assert!(strip_rows > 0, "strips must have rows");
        let (width, height, strip_rows) = (width as usize, height as usize, strip_rows as usize);
        let row_len = width * usize::from(P::CHANNEL_COUNT);
        let driver: Box<dyn filter::StripDriver<P::Subpixel>> =
            if radius == 0 || width == 0 || height == 0 {
                Box::new(filter::Unfiltered::new(row_len, strip_rows))
            } else {
                MedianFilter::new(radius as usize, percentile, edges)
                    .strips::<P>(width, height, strip_rows)
            };
        Ok(Self {
            driver,
            height,
            strip_rows,
            given: 0,
            finished: 0,
        })
    }

    /// The next strip of the image to fill, of whole rows of pixels, or
    /// `None` once all have been given. Rows returned by the previous
    /// [`StripMut::commit`] may be overwritten.
    pub fn next_strip(&mut self) -> Option<StripMut<'_, P>> {
        let rows = min(self.strip_rows, self.height - self.given);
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
    /// Filters what the rows given so far allow, and returns the rows of the
    /// image that are now final, which may be none.
    #[must_use = "the rows it returns are overwritten by the next strip"]
    pub fn commit(self) -> Finished<'a, P> {
        let filter = self.filter;
        filter.given += self.rows;
        let first = filter.finished;
        // The rows the next strip overwrites must be final, and returned.
        let next = min(filter.strip_rows, filter.height - filter.given);
        let needed = (filter.given + next).saturating_sub(filter.driver.buffer_rows());
        filter.finished = filter.driver.commit(self.rows, needed);
        Finished {
            rows: first..filter.finished,
            filter,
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
    /// The image's row of the first of them.
    #[must_use]
    pub const fn first_row(&self) -> usize {
        self.rows.start
    }

    /// How many rows are final.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Whether no rows are final.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// The rows' subpixels as at most two slices, split where the filter's
    /// buffer wraps around.
    #[cfg(target_arch = "wasm32")]
    pub(crate) fn runs(&self) -> impl Iterator<Item = &[P::Subpixel]> {
        let (filter, first) = (self.filter, self.filter.slot(self.rows.start));
        let before_end = min(self.len(), filter.driver.buffer_rows() - first);
        [(first, before_end), (0, self.len() - before_end)]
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
