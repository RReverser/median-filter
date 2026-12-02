use std::ops::RangeInclusive;

use crate::MAX_RADIUS;
use crate::geometry::{CircularRegion, TileCoord, Vec2};

/// Stores the radius-derived geometry shared by all filter tiles.
pub struct CircularKernel {
    pub radius: usize,
    /// Squared-distance cutoff used to include pixels in the support.
    pub threshold: usize,
    /// Number of pixels included in one circular window.
    pub support: usize,
    /// Horizontal offsets that trim each row of the bounding square, top to
    /// bottom, to the circular support.
    insets: [u8; Self::MAXIMUM_WINDOW],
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

        // The kernel shouldn't be a perfect square!
        debug_assert!(insets[0] > 0);

        // The bounding square, less what each row loses on both sides.
        let support = window_width.pow(2) - 2 * trimmed;

        Self {
            radius,
            threshold,
            support,
            insets,
        }
    }

    /// Iterates over each row's inclusive horizontal span through the circle.
    #[inline]
    pub fn row_spans(&self) -> impl Iterator<Item = KernelSpan> + '_ {
        let diameter = self.diameter();
        let insets = &self.insets[..=diameter];
        insets.iter().enumerate().map(move |(offset, &inset)| {
            let inset = usize::from(inset);
            KernelSpan {
                offset,
                extent: inset..=diameter - inset,
            }
        })
    }

    /// Creates the circular window centered on an output pixel in the tile.
    #[inline]
    pub fn region_at_output(&self, output: Vec2<usize>) -> CircularRegion<'_> {
        CircularRegion {
            kernel: self,
            center: TileCoord((output + Vec2([self.radius; 2])).to_bytes()),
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
