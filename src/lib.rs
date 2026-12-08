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
use std::error::Error;
use std::fmt::{self, Debug};
use std::ops::DerefMut;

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
