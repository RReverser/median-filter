use median_filter::{Edges, percentile_filter_with_edges};

fn main() {
    std::env::set_current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/examples")).unwrap();

    // Load the input image (rincon.png) as grayscale
    let img = image::open("rincon.png")
        .expect("Failed to open rincon.png")
        .to_luma8();

    // Set the median filter radius
    let radius = 50;

    // Apply the median filter, over only the image's own pixels near its
    // edges, as the JavaScript bindings do
    let mut filtered = img.clone();
    percentile_filter_with_edges(&mut filtered, radius, 0.5, Edges::Clip).unwrap();
    filtered
        .save("rincon.out.png")
        .expect("Failed to save rincon.out.png");

    // For comparison, apply the median filter using the imageproc crate.
    imageproc::filter::median_filter(&img, radius, radius)
        .save("rincon.ref.png")
        .expect("Failed to save rincon.ref.png");
}
