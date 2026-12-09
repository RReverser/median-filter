use std::cmp::Ordering;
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

/// Orders pairs along both axes at once, unlike arrays' lexicographic order:
/// a pair is less than another if neither of its numbers is greater, and they
/// aren't equal, and the two are unordered if their axes disagree. So `<=`
/// and `>=` hold if they do on both axes, but `<` and `>` only need to hold on
/// one of them.
//
// The operators compare the axes directly, rather than through `partial_cmp`,
// whose orderings take branches to combine, and with `&`, which leaves the
// compiler one branch per comparison where `&&` gets it to carry some of
// them in flags to test later.
#[expect(
    clippy::needless_bitwise_bool,
    reason = "`&` compiles to less code here; see above"
)]
impl<T: PartialOrd> PartialOrd for Vec2<T> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        let Self([x, y]) = self;
        let Self([other_x, other_y]) = other;
        match (x.partial_cmp(other_x)?, y.partial_cmp(other_y)?) {
            (Ordering::Equal, ordering) | (ordering, Ordering::Equal) => Some(ordering),
            (x, y) => (x == y).then_some(x),
        }
    }

    #[inline]
    fn le(&self, other: &Self) -> bool {
        let (Self([x, y]), Self([other_x, other_y])) = (self, other);
        (x <= other_x) & (y <= other_y)
    }

    #[inline]
    fn ge(&self, other: &Self) -> bool {
        let (Self([x, y]), Self([other_x, other_y])) = (self, other);
        (x >= other_x) & (y >= other_y)
    }

    #[inline]
    fn lt(&self, other: &Self) -> bool {
        self.le(other) & (self != other)
    }

    #[inline]
    fn gt(&self, other: &Self) -> bool {
        self.ge(other) & (self != other)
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

/// A tile-local coordinate along one axis: a byte, for tiles of up to 256
/// pixels a side, or 16 bits, for wider ones.
pub trait Axis: Pod + Eq + Debug + Send + Sync + Into<usize> {
    /// `axis`, which input tile limits keep within this type.
    fn narrow(axis: usize) -> Self;
}

impl Axis for u8 {
    #[inline]
    #[expect(clippy::cast_possible_truncation)]
    fn narrow(axis: usize) -> Self {
        debug_assert!(Self::try_from(axis).is_ok(), "coordinate out of range");
        axis as Self
    }
}

impl Axis for u16 {
    #[inline]
    #[expect(clippy::cast_possible_truncation)]
    fn narrow(axis: usize) -> Self {
        debug_assert!(Self::try_from(axis).is_ok(), "coordinate out of range");
        axis as Self
    }
}

impl<K: Axis> Vec2<K> {
    /// Widens both numbers, as `narrow` narrows them.
    #[inline]
    pub fn to_usize(self) -> Vec2<usize> {
        self.map(Into::into)
    }
}

impl Vec2<usize> {
    /// Narrows both numbers to `K`, which input tile limits keep
    /// tile-local positions within.
    #[inline]
    pub fn narrow<K: Axis>(self) -> Vec2<K> {
        self.map(K::narrow)
    }

    /// Narrows both numbers to bytes, as `narrow`.
    #[inline]
    pub fn to_bytes(self) -> Vec2<u8> {
        self.narrow()
    }
}

/// The position of a pixel within its input tile.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Zeroable, Pod)]
#[repr(transparent)]
pub struct TileCoord<K = u8>(pub Vec2<K>);

/// The position of a pixel within a window, counted from the top left corner
/// of the window's bounding square.
///
/// This is how solutions are forwarded between vertically adjacent tiles.
#[derive(Clone, Copy, Zeroable)]
pub struct PixelOffset(pub Vec2<u8>);

/// A circular kernel translated to one tile-local output position.
#[derive(Clone, Copy)]
pub struct CircularRegion<'a, K: Axis = u8> {
    /// Kernel geometry defining the region's shape.
    pub kernel: &'a CircularKernel,
    /// Tile-local center of the output window.
    pub center: TileCoord<K>,
}

impl<'a, K: Axis> CircularRegion<'a, K> {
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
    pub fn corner(self) -> Vec2<usize> {
        self.center.0.to_usize() - self.kernel.radius
    }

    /// Returns where in this window the pixel at `coord` is.
    #[inline]
    pub fn offset_of(self, coord: TileCoord<K>) -> PixelOffset {
        PixelOffset((coord.0.to_usize() - self.corner()).to_bytes())
    }

    /// Returns the pixel at `offset` in this window.
    #[inline]
    pub fn coord_at(self, offset: PixelOffset) -> TileCoord<K> {
        TileCoord((self.corner() + offset.0.to_usize()).narrow())
    }
}

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;

    use super::Vec2;

    #[test]
    fn orders_both_axes() {
        let cases = [
            ([1, 2], [1, 2], Some(Ordering::Equal)),
            ([1, 2], [2, 3], Some(Ordering::Less)),
            ([1, 2], [1, 3], Some(Ordering::Less)),
            ([2, 3], [1, 3], Some(Ordering::Greater)),
            ([0, 9], [1, 0], None),
            ([1, 0], [0, 9], None),
            // `>=` and `<=` hold only on both axes, as the clip checks need.
            ([4, 6], [5, 5], None),
            ([3, 6], [3, 5], Some(Ordering::Greater)),
        ];
        for (a, b, ordering) in cases {
            let (a, b) = (Vec2(a), Vec2(b));
            assert_eq!(a.partial_cmp(&b), ordering, "{a:?} against {b:?}");
            // The operators, which compare the axes directly, agree.
            let is = |orderings: &[Ordering]| ordering.is_some_and(|o| orderings.contains(&o));
            assert_eq!(a < b, is(&[Ordering::Less]), "{a:?} < {b:?}");
            assert_eq!(
                a <= b,
                is(&[Ordering::Less, Ordering::Equal]),
                "{a:?} <= {b:?}"
            );
            assert_eq!(a > b, is(&[Ordering::Greater]), "{a:?} > {b:?}");
            assert_eq!(
                a >= b,
                is(&[Ordering::Greater, Ordering::Equal]),
                "{a:?} >= {b:?}"
            );
        }
    }
}
