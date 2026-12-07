//! Images of several channels filter each like a grayscale image of its own,
//! and keep their alpha.
use image::{ImageBuffer, Luma, LumaA, Pixel, Primitive, Rgb, Rgba};
use median_filter::median_filter;
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

/// Pseudo-random samples, the same on every run.
fn samples<T: Primitive>(len: usize, seed: u64) -> Vec<T> {
    let mut random = SmallRng::seed_from_u64(seed);
    std::iter::repeat_with(move || {
        let sample: u16 = random.random();
        T::from(sample).unwrap_or_else(|| T::from(sample >> 8).unwrap())
    })
    .take(len)
    .collect()
}

/// Filters a pseudo-random image of pixels `P` at each size and radius, from
/// a container `spare` samples longer than the image, and checks each channel
/// against the grayscale filter of that channel alone, and alpha against the
/// input's. A macro, as the crate's bound on samples is not public.
macro_rules! check {
    ($P:ty, $spare:expr) => {{
        type P = $P;
        let spare: usize = $spare;
        let channels = usize::from(P::CHANNEL_COUNT);
        let filtered = channels - usize::from(P::HAS_ALPHA);
        for (width, height, radius) in [(1, 1, 3), (37, 23, 4), (300, 211, 9), (64, 700, 40)] {
            let data = samples(channels * width * height + spare, (width * height) as u64);
            let image = ImageBuffer::<P, _>::from_raw(width as u32, height as u32, data).unwrap();
            let mut output = image.clone();
            median_filter(&mut output, radius).unwrap();
            for channel in 0..channels {
                let plane = ImageBuffer::from_fn(image.width(), image.height(), |x, y| {
                    Luma([image.get_pixel(x, y).channels()[channel]])
                });
                let mut expected = plane;
                if channel < filtered {
                    median_filter(&mut expected, radius).unwrap();
                }
                for (x, y, pixel) in output.enumerate_pixels() {
                    assert_eq!(
                        pixel.channels()[channel],
                        expected.get_pixel(x, y)[0],
                        "{width}x{height}, radius {radius}, channel {channel}, at {x},{y}"
                    );
                }
            }
        }
    }};
}

#[test]
fn rgba_u8() {
    check!(Rgba<u8>, 0);
}

#[test]
fn luma_alpha_u8() {
    check!(LumaA<u8>, 0);
}

#[test]
fn rgb_u16() {
    check!(Rgb<u16>, 0);
}

#[test]
fn longer_container() {
    check!(Luma<u8>, 5);
    check!(Rgba<u16>, 7);
}

/// A pixel of `N` channels, the last of them alpha if `ALPHA`: more than
/// `image`'s own pixel types have.
#[derive(Clone, Copy)]
#[repr(transparent)]
struct Bands<T, const N: usize, const ALPHA: bool>([T; N]);

impl<T: Primitive, const N: usize, const ALPHA: bool> Pixel for Bands<T, N, ALPHA> {
    type Subpixel = T;
    const CHANNEL_COUNT: u8 = N as u8;
    const COLOR_MODEL: &'static str = "bands";
    const HAS_ALPHA: bool = ALPHA;

    #[inline]
    fn channels(&self) -> &[T] {
        &self.0
    }

    #[inline]
    fn channels_mut(&mut self) -> &mut [T] {
        &mut self.0
    }

    #[inline]
    fn channels4(&self) -> (T, T, T, T) {
        unimplemented!()
    }

    #[inline]
    fn from_channels(_: T, _: T, _: T, _: T) -> Self {
        unimplemented!()
    }

    #[inline]
    fn from_slice(slice: &[T]) -> &Self {
        let array: &[T; N] = slice.try_into().unwrap();
        // SAFETY: `Bands` is a transparent `[T; N]`.
        unsafe { &*std::ptr::from_ref(array).cast() }
    }

    #[inline]
    fn from_slice_mut(slice: &mut [T]) -> &mut Self {
        let array: &mut [T; N] = slice.try_into().unwrap();
        // SAFETY: `Bands` is a transparent `[T; N]`.
        unsafe { &mut *std::ptr::from_mut(array).cast() }
    }

    #[inline]
    fn to_rgb(&self) -> Rgb<T> {
        unimplemented!()
    }

    #[inline]
    fn to_rgba(&self) -> Rgba<T> {
        unimplemented!()
    }

    #[inline]
    fn to_luma(&self) -> Luma<T> {
        unimplemented!()
    }

    #[inline]
    fn to_luma_alpha(&self) -> LumaA<T> {
        unimplemented!()
    }

    #[inline]
    fn map<F: FnMut(T) -> T>(&self, _: F) -> Self {
        unimplemented!()
    }

    #[inline]
    fn apply<F: FnMut(T) -> T>(&mut self, _: F) {
        unimplemented!()
    }

    #[inline]
    fn map_with_alpha<F: FnMut(T) -> T, G: FnMut(T) -> T>(&self, _: F, _: G) -> Self {
        unimplemented!()
    }

    #[inline]
    fn apply_with_alpha<F: FnMut(T) -> T, G: FnMut(T) -> T>(&mut self, _: F, _: G) {
        unimplemented!()
    }

    #[inline]
    fn map2<F: FnMut(T, T) -> T>(&self, _: &Self, _: F) -> Self {
        unimplemented!()
    }

    #[inline]
    fn apply2<F: FnMut(T, T) -> T>(&mut self, _: &Self, _: F) {
        unimplemented!()
    }

    #[inline]
    fn invert(&mut self) {
        unimplemented!()
    }

    #[inline]
    fn blend(&mut self, _: &Self) {
        unimplemented!()
    }
}

#[test]
fn other_pixels() {
    check!(Bands<u8, 2, false>, 0);
    check!(Bands<u16, 4, false>, 0);
    check!(Bands<u8, 6, true>, 3);
    check!(Bands<u16, 9, false>, 0);
}
