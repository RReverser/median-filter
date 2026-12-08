use std::iter::zip;
use std::ops::RangeInclusive;

use crate::MAX_RADIUS;
use crate::geometry::{Axis, CircularRegion, TileCoord, Vec2};

/// The one-based rank of `percentile` among `count` values.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub const fn percentile_rank(percentile: f32, count: usize) -> u16 {
    percentile.mul_add((count - 1) as f32, 1.5) as u16
}

/// Stores the radius-derived geometry shared by all filter tiles.
#[derive(Clone)]
pub struct CircularKernel {
    pub radius: usize,
    /// Squared-distance cutoff used to include pixels in the support.
    pub threshold: usize,
    /// Number of pixels included in one circular window.
    pub support: usize,
    /// Horizontal offsets that trim each row of the bounding square, top to
    /// bottom, to the circular support.
    insets: [u8; Self::MAXIMUM_WINDOW],
    /// How many of the window's pixels lie in its first `depth` columns, for
    /// each `depth` up to the radius; see [`Self::edge_cut`].
    edge_cuts: [u16; MAX_RADIUS as usize + 1],
}

impl CircularKernel {
    /// Most rows or columns a window can span.
    const MAXIMUM_WINDOW: usize = 2 * MAX_RADIUS as usize + 1;

    /// Most pixels a window can cover: its whole bounding square.
    pub const MAXIMUM_SUPPORT: usize = Self::MAXIMUM_WINDOW.pow(2);

    /// Returns the distance between the window's outermost coordinates.
    pub const fn diameter(&self) -> usize {
        2 * self.radius
    }

    /// Builds circular support geometry for `radius`.
    ///
    /// Computes the distance threshold, per-row insets, and total support count.
    pub fn new(radius: usize) -> Self {
        debug_assert!(radius <= MAX_RADIUS as usize);
        let threshold = Self::threshold_for_radius(radius);
        let window_width = 2 * radius + 1;

        // Trims each row of the bounding square to a circular shape, adding
        // up what the rows lose on one side.
        let mut insets = [0; Self::MAXIMUM_WINDOW];
        let mut trimmed = 0;
        for (row, inset) in insets[..window_width].iter_mut().enumerate() {
            let half_chord = (threshold - row.abs_diff(radius).pow(2)).isqrt();
            trimmed += radius - half_chord;
            #[expect(clippy::cast_possible_truncation)]
            {
                *inset = (radius - half_chord) as u8;
            }
        }

        // The kernel shouldn't be a perfect square, but for the single pixel
        // of radius zero, which filters nothing.
        debug_assert!(radius == 0 || insets[0] > 0);

        // The bounding square, less what each row loses on both sides.
        let support = window_width.pow(2) - 2 * trimmed;

        // The circle is symmetric across its diagonal, so each column holds
        // as many pixels as the row of the same number, which loses its
        // inset on both sides: the first columns add up those rows.
        let columns = insets[..radius]
            .iter()
            .map(|&inset| window_width - 2 * usize::from(inset));
        let cuts = columns.scan(0, |cut, column| {
            *cut += column;
            Some(*cut)
        });
        let mut edge_cuts = [0; MAX_RADIUS as usize + 1];
        for (slot, cut) in zip(&mut edge_cuts[1..=radius], cuts) {
            *slot = u16::try_from(cut).expect("part of a window, whose support fits 16 bits");
        }

        Self {
            radius,
            threshold,
            support,
            insets,
            edge_cuts,
        }
    }

    /// Each row's inset from either side of the bounding square, top to
    /// bottom.
    #[inline]
    pub fn insets(&self) -> &[u8] {
        &self.insets[..=self.diameter()]
    }

    /// The one-based rank of the `percentile` of a window's pixels.
    pub const fn rank(&self, percentile: f32) -> u16 {
        percentile_rank(percentile, self.support)
    }

    /// Iterates over each row's inclusive horizontal span through the circle.
    #[inline]
    pub fn row_spans(&self) -> impl Iterator<Item = KernelSpan> + '_ {
        let diameter = self.diameter();
        self.insets()
            .iter()
            .enumerate()
            .map(move |(offset, &inset)| {
                let inset = usize::from(inset);
                KernelSpan {
                    offset,
                    extent: inset..=diameter - inset,
                }
            })
    }

    /// How many of the window's pixels lie in its first `depth` columns. The
    /// circle is symmetric along both axes and across its diagonal, so this
    /// is also how many lie in its last `depth` columns, or in its first or
    /// last `depth` rows.
    ///
    /// The window of a pixel in an image reaches past each of its edges by
    /// at most the radius, which `depth` mustn't exceed.
    #[inline]
    pub fn edge_cut(&self, depth: usize) -> usize {
        debug_assert!(depth <= self.radius, "deeper than the radius");
        usize::from(self.edge_cuts[depth])
    }

    /// Creates the circular window centered on an output pixel in the tile.
    #[inline]
    pub fn region_at_output<K: Axis>(&self, output: Vec2<usize>) -> CircularRegion<'_, K> {
        CircularRegion {
            kernel: self,
            center: TileCoord((output + self.radius).narrow()),
        }
    }

    /// Computes the squared-distance threshold for a circular kernel `radius`.
    ///
    /// The threshold determines inclusion in the circular window. A pixel at
    /// offset `(dx, dy)` is included when `dx * dx + dy * dy <= threshold`.
    /// Radius 1 is special-cased to avoid a square window shape.
    #[expect(
        clippy::cast_sign_loss,
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss
    )]
    fn threshold_for_radius(radius: usize) -> usize {
        if radius == 1 {
            1
        } else {
            (radius as f32 + 0.5).powi(2) as usize
        }
    }
}

/// One line of pixels through the circle.
///
/// The circle is symmetric, so this describes a row as well as a column.
pub struct KernelSpan {
    /// Which line this is, counting from the window's top or left edge.
    pub offset: usize,
    /// The first and last positions along the line that are in the circle.
    pub extent: RangeInclusive<usize>,
}
