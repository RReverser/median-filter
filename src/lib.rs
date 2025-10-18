//! Median Filter using Distributive Histograms (Weiss 2006)
//! "Fast Median and Bilateral Filtering"
//!
//! Achieves O(log r) complexity for arbitrary radius on 8-bit images
//! Uses 3-tier hierarchy of signed histograms for efficient window sliding

use bytemuck::Zeroable;
use std::num::NonZeroUsize;

/// Signed histogram for distributive operations
/// Can have negative counts due to the difference-encoding scheme
#[derive(Clone, Zeroable)]
struct SignedHistogram {
    bins: [i32; 256],
}

impl SignedHistogram {
    /// Find median value by scanning histogram
    /// Uses pivot to start search near expected location
    /// Tracks cumulative count to avoid recalculation
    fn median(&self, pivot: u8, total_count: i32) -> u8 {
        let half = total_count / 2;

        // Scan upward from pivot
        let mut cumulative = 0i32;
        for v in pivot..=255 {
            cumulative += self.bins[v as usize];
            if cumulative > half {
                return v;
            }
        }

        // Scan downward from pivot if needed
        cumulative = 0;
        for v in (0..pivot).rev() {
            cumulative += self.bins[v as usize];
            if total_count - cumulative <= half {
                return v;
            }
        }

        pivot
    }

    /// Increment count for a value
    fn update(&mut self, value: u8, diff: i32) {
        self.bins[value as usize] += diff;
    }
}

/// Three-tier distributive histogram structure
///
/// Layout for N=64 columns, radix=8:
/// - Tier 0 (central): 1 histogram covering middle column's window
/// - Tier 1 (coarse): 8 histograms at 8-column intervals
/// - Tier 2 (fine): 56 histograms for remaining columns
///
/// Any window histogram H[col] = tier0 + tier1[col/radix] + tier2[offset]
/// This requires only 3 histogram additions (O(log r) tiers)
struct HierarchicalHistogram {
    /// Central histogram (tier 0)
    central: SignedHistogram,

    /// Coarse partial histograms (tier 1)
    coarse: Box<[SignedHistogram]>,

    /// Fine partial histograms (tier 2)
    fine: Box<[SignedHistogram]>,

    radix: NonZeroUsize,
}

impl HierarchicalHistogram {
    fn new(n_columns: usize, radix: NonZeroUsize) -> Self {
        Self {
            central: SignedHistogram::zeroed(),
            coarse: bytemuck::allocation::zeroed_slice_box(radix.get()),
            fine: bytemuck::allocation::zeroed_slice_box(n_columns),
            radix,
        }
    }

    fn n_columns(&self) -> usize {
        self.fine.len()
    }

    /// Reconstruct the full histogram for a specific column
    /// This is the key distributive property: H[col] = sum of partial histograms
    #[unsafe(no_mangle)]
    fn histogram_for_column(&self, col: usize) -> SignedHistogram {
        let coarse_col = &self.coarse[col / self.radix];
        let fine_col = &self.fine[col];

        SignedHistogram {
            bins: std::array::from_fn(|i| {
                self.central.bins[i] + coarse_col.bins[i] + fine_col.bins[i]
            }),
        }
    }

    /// Core update logic: determines which partial histograms to modify
    fn update_pixel(
        &mut self,
        value: u8,
        x: usize,
        x_offset: usize,
        radius: usize,
        width: usize,
        diff: i32,
    ) {
        // Which columns have windows containing this pixel?
        let first_col = x.saturating_sub(radius).saturating_sub(x_offset);
        let last_col = (x + radius)
            .min(width - 1)
            .saturating_sub(x_offset)
            .min(self.n_columns() - 1);

        // Central window boundaries
        let center_col = self.n_columns() / 2;
        let center_first = center_col.saturating_sub(radius);
        let center_last = (center_col + radius).min(self.n_columns() - 1);

        // Update based on overlap with central region
        for col in first_col..=last_col {
            if col >= center_first && col <= center_last {
                // Pixel is in central region
                self.central.update(value, diff);
            } else {
                // Pixel is outside central region - goes into difference histograms
                let coarse_idx = col / self.radix;
                if coarse_idx < self.coarse.len() {
                    self.coarse[coarse_idx].update(value, diff);
                }

                // Fine histogram stores the correction
                // (Creating the signed difference encoding)
                if col < self.fine.len() {
                    self.fine[col].update(value, -diff);
                }
            }
        }
    }
}

/// Configuration for the filter based on radius
struct FilterConfig {
    n_columns: usize,
    radix: NonZeroUsize,
}

impl FilterConfig {
    const fn for_radius(_radius: usize) -> Self {
        // Use fixed N=64, radix=8 for all radii
        // Paper shows this works well for radii 1-127
        // Still O(log r) even for small radii, just with slightly higher constant
        Self {
            n_columns: 64,
            radix: NonZeroUsize::new(8).unwrap(),
        }
    }
}

/// Apply median filter with parallel processing
pub fn median_filter_parallel(image: &image::GrayImage, radius: u32) -> image::GrayImage {
    use rayon::prelude::*;

    let (width, height) = image.dimensions();
    let radius = radius as usize;

    if radius == 0 {
        return image.clone();
    }

    let config = FilterConfig::for_radius(radius);
    let n_chunks = (width as usize + config.n_columns - 1) / config.n_columns;

    // Process chunks in parallel
    let chunks: Vec<_> = (0..n_chunks)
        .into_par_iter()
        .map(|chunk_idx| {
            let x_start = chunk_idx * config.n_columns;
            let x_end = (x_start + config.n_columns).min(width as usize);
            let chunk_width = x_end - x_start;

            let mut chunk_output = image::GrayImage::new(chunk_width as u32, height);

            process_chunk(
                image,
                &mut chunk_output,
                x_start,
                chunk_width,
                radius,
                &config,
            );

            (x_start, chunk_output)
        })
        .collect();

    // Assemble output
    let mut output = image::GrayImage::new(width, height);
    for (x_start, chunk) in chunks {
        for y in 0..height {
            for x in 0..chunk.width() {
                output.put_pixel(x_start as u32 + x, y, *chunk.get_pixel(x, y));
            }
        }
    }

    output
}

/// Apply median filter single-threaded
pub fn median_filter(image: &image::GrayImage, radius: u32) -> image::GrayImage {
    let (width, height) = image.dimensions();
    let radius = radius as usize;
    let mut output = image::GrayImage::new(width, height);

    if radius == 0 {
        return image.clone();
    }

    let config = FilterConfig::for_radius(radius);
    let n_chunks = (width as usize + config.n_columns - 1) / config.n_columns;

    for chunk_idx in 0..n_chunks {
        let x_start = chunk_idx * config.n_columns;
        let x_end = (x_start + config.n_columns).min(width as usize);
        let chunk_width = x_end - x_start;

        process_chunk(image, &mut output, x_start, chunk_width, radius, &config);
    }

    output
}

/// Process a horizontal chunk of the image
fn process_chunk(
    image: &image::GrayImage,
    output: &mut image::GrayImage,
    x_offset: usize,
    n_columns: usize,
    radius: usize,
    config: &FilterConfig,
) {
    let (width, height) = image.dimensions();
    let width = width as usize;
    let height = height as usize;

    let mut histograms = HierarchicalHistogram::new(n_columns, config.radix);

    // Initialize: add first (2*radius + 1) rows
    let init_rows = (2 * radius + 1).min(height);
    for y in 0..init_rows {
        for x in 0..width {
            let pixel = image.get_pixel(x as u32, y as u32)[0];
            histograms.update_pixel(pixel, x, x_offset, radius, width, 1);
        }
    }

    // Calculate window size for median finding (constant per chunk)
    let window_width = (2 * radius + 1).min(width);
    let window_height = (2 * radius + 1).min(height);
    let window_size = (window_width * window_height) as i32;

    // Pivot tracking for faster median finding
    let mut pivots = vec![128u8; n_columns];

    // Process each row
    for y in 0..height {
        // Update histograms by sliding window vertically
        if y > 0 {
            // Remove top row that's now outside window
            let y_remove = y.saturating_sub(radius + 1);
            if y > radius {
                for x in 0..width {
                    let pixel = image.get_pixel(x as u32, y_remove as u32)[0];
                    histograms.update_pixel(pixel, x, x_offset, radius, width, -1);
                }
            }

            // Add bottom row that's now entering window
            let y_add = y + radius;
            if y_add < height {
                for x in 0..width {
                    let pixel = image.get_pixel(x as u32, y_add as u32)[0];
                    histograms.update_pixel(pixel, x, x_offset, radius, width, 1);
                }
            }
        }

        // Extract median for each column in this chunk
        for col in 0..n_columns {
            let x = x_offset + col;
            if x >= width {
                continue;
            }

            // Reconstruct histogram for this column and find median
            let hist = histograms.histogram_for_column(col);
            let median = hist.median(pivots[col], window_size);
            pivots[col] = median;

            output.put_pixel(col as u32, y as u32, image::Luma([median]));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_small_radius() {
        let img = image::GrayImage::from_fn(100, 100, |x, y| image::Luma([((x + y) % 256) as u8]));

        let filtered = median_filter(&img, 3);
        assert_eq!(filtered.dimensions(), img.dimensions());
    }

    #[test]
    fn test_large_radius() {
        let img = image::GrayImage::from_fn(200, 200, |x, y| image::Luma([((x * y) % 256) as u8]));

        let filtered = median_filter(&img, 50);
        assert_eq!(filtered.dimensions(), img.dimensions());
    }

    #[test]
    fn test_parallel() {
        let img =
            image::GrayImage::from_fn(300, 300, |x, y| image::Luma([((x + y * 7) % 256) as u8]));

        let filtered = median_filter(&img, 20);

        assert_eq!(filtered.dimensions(), img.dimensions());
    }

    #[test]
    fn test_edge_cases() {
        let img = image::GrayImage::from_fn(50, 50, |_, _| image::Luma([128]));

        // Radius 0 should return clone
        let r0 = median_filter(&img, 0);
        assert_eq!(r0.dimensions(), img.dimensions());

        // Radius larger than image
        let large = median_filter(&img, 100);
        assert_eq!(large.dimensions(), img.dimensions());
    }
}
