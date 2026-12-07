use image::{ImageBuffer, Luma};
use median_filter::median_filter;

/// Constant 16-bit images at radii whose input tiles are 256 by 256 pixels,
/// the most a tile can hold. Every pixel of an inner tile then has the same
/// value, so that value's count in the tile sort reaches 2^16, which wraps to
/// zero in a 16-bit table entry. The filter must neither panic on that, in a
/// build with overflow checks, nor sort the tile wrongly.
///
/// A tile's output side is the smaller of what the radius would like and
/// what leaves room for the window, rounded down to a multiple of 8. At
/// radius 72 that is 112, and at 100 it is 56, both of which give 256 with
/// the window's diameter added. The image is wide enough for whole tiles away
/// from its edges. Zero is included because a tile's border zeros are counted
/// and placed apart from its image pixels.
#[test]
fn counts_of_a_whole_tile() {
    const SIDE: u32 = 640;
    for value in [0, 7, u16::MAX] {
        let img = ImageBuffer::<Luma<u16>, _>::from_pixel(SIDE, SIDE, Luma([value]));
        for radius in [72, 100] {
            let mut out = img.clone();
            median_filter(&mut out, radius).unwrap();
            for (x, y, &Luma([pixel])) in out.enumerate_pixels() {
                // Windows within the image hold only `value`; others also
                // hold the border's zeros, so their median is one or the
                // other.
                let inside = [x, y]
                    .iter()
                    .all(|&at| (radius..SIDE - radius).contains(&at));
                if inside {
                    assert_eq!(
                        pixel, value,
                        "value {value}, radius {radius}, at ({x}, {y})"
                    );
                } else {
                    assert!(
                        pixel == value || pixel == 0,
                        "value {value}, radius {radius}, at ({x}, {y})"
                    );
                }
            }
        }
    }
}
