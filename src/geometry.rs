use std::fmt::Debug;
use std::iter::zip;
use std::ops::{Add, Sub};

use bytemuck::{Pod, Zeroable};

use crate::kernel::CircularKernel;
use crate::view::View;

/// A pair of numbers along the two image axes, as `[x, y]`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Zeroable, Pod)]
#[repr(transparent)]
pub struct Vec2<T>(pub [T; 2]);

impl<T> Vec2<T> {
    /// Applies `f` to both numbers.
    #[inline]
    pub fn map<U>(self, f: impl FnMut(T) -> U) -> Vec2<U> {
        Vec2(self.0.map(f))
    }
}

impl<T: Add<Output = T>> Add for Vec2<T> {
    type Output = Self;

    #[inline]
    fn add(self, other: Self) -> Self {
        let (Self([x, y]), Self([other_x, other_y])) = (self, other);
        Self([x + other_x, y + other_y])
    }
}

impl<T: Sub<Output = T>> Sub for Vec2<T> {
    type Output = Self;

    #[inline]
    fn sub(self, other: Self) -> Self {
        let (Self([x, y]), Self([other_x, other_y])) = (self, other);
        Self([x - other_x, y - other_y])
    }
}

/// Adds the same number to both axes.
impl<T: Add<Output = T> + Copy> Add<T> for Vec2<T> {
    type Output = Self;

    #[inline]
    fn add(self, other: T) -> Self {
        self + Self([other; 2])
    }
}

/// Subtracts the same number from both axes.
impl<T: Sub<Output = T> + Copy> Sub<T> for Vec2<T> {
    type Output = Self;

    #[inline]
    fn sub(self, other: T) -> Self {
        self - Self([other; 2])
    }
}

impl Vec2<u8> {
    /// Widens both numbers, as `to_bytes` narrows them.
    #[inline]
    pub fn to_usize(self) -> Vec2<usize> {
        self.map(usize::from)
    }
}

impl Vec2<usize> {
    /// Narrows both numbers to bytes, which input tile limits keep
    /// tile-local positions within.
    #[inline]
    #[expect(clippy::cast_possible_truncation)]
    pub fn to_bytes(self) -> Vec2<u8> {
        self.map(|axis| {
            debug_assert!(u8::try_from(axis).is_ok(), "coordinate out of range");
            axis as u8
        })
    }
}

/// The position of a pixel within its input tile.
#[derive(Clone, Copy, PartialEq, Eq, Zeroable, Pod)]
#[repr(transparent)]
pub struct TileCoord(pub Vec2<u8>);

/// The position of a pixel within a window, counted from the top left corner
/// of the window's bounding square.
///
/// This is how solutions are forwarded between vertically adjacent tiles.
#[derive(Clone, Copy, Zeroable)]
pub struct PixelOffset(pub Vec2<u8>);

/// A circular kernel translated to one tile-local output position.
#[derive(Clone, Copy)]
pub struct CircularRegion<'a> {
    /// Kernel geometry defining the region's shape.
    pub kernel: &'a CircularKernel,
    /// Tile-local center of the output window.
    pub center: TileCoord,
}

impl<'a> CircularRegion<'a> {
    /// Iterates over the runs of `image` pixels covered by each row of the region.
    pub fn rows<'i, T: Copy>(self, image: View<'i, T>) -> impl Iterator<Item = &'i [T]> + 'i
    where
        'a: 'i,
    {
        let Vec2([left, top]) = self.corner();
        let width = self.kernel.diameter() + 1;
        let bounds = image.sub(top..top + width, left..left + width);
        zip(bounds.rows(), self.kernel.row_spans()).map(|(row, span)| &row[span.extent])
    }

    /// Returns the top left corner of the region's bounding square.
    #[inline]
    fn corner(self) -> Vec2<usize> {
        self.center.0.to_usize() - self.kernel.radius
    }

    /// Returns where in this window the pixel at `coord` is.
    #[inline]
    pub fn offset_of(self, coord: TileCoord) -> PixelOffset {
        PixelOffset((coord.0.to_usize() - self.corner()).to_bytes())
    }

    /// Returns the pixel at `offset` in this window.
    #[inline]
    pub fn coord_at(self, offset: PixelOffset) -> TileCoord {
        TileCoord((self.corner() + offset.0.to_usize()).to_bytes())
    }
}
