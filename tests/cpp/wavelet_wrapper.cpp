#include "WaveletMatrix_cpu_2_parallel.h"

extern "C" {

// Apply the C++ median filter implementation.
// src: pointer to source pixels (row-major), src_step: stride (pixels) per row
// dst: pointer to destination buffer (row-major), dst_step: stride per row
// W, H: width and height
// radius: radius of the square window
void median_filter_cpp(const uint8_t* src, uint8_t* dst, uint32_t W, uint32_t H, uint32_t src_step, uint32_t dst_step, uint32_t radius) {
    using namespace wavelet_matrix_median;

    // construct and run the 2D median using WM_2DMedian
    WM_2DMedianParallel<uint8_t, WaveletMatrix<uint16_t, uint32_t>> wm;
    // val_bit_len = 8 for u8
    wm.construct(src, (int)H, (int)W, (int)src_step, 8);
    wm.median_cut_border((int)radius, dst, (int)dst_step);
}

} // extern "C"
