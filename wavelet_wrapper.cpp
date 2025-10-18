#include <algorithm>
#include <cstdint>
#include <cstring>
#ifdef _MSC_VER
#include <intrin.h>
static inline int __builtin_clz(unsigned int x) {
    unsigned long idx;
    if (x == 0) return 32;
    unsigned char nonzero = _BitScanReverse(&idx, x);
    (void)nonzero;
    return 31 - (int)idx;
}
#endif
#include "WaveletMatrix_cpu_1_simple.h"
extern "C" {

// Apply the C++ median filter implementation.
// src: pointer to source pixels (row-major), src_step: stride (pixels) per row
// dst: pointer to destination buffer (row-major), dst_step: stride per row
// W, H: width and height
// radius: radius of the square window
void median_filter_cpp(const uint8_t* src, uint8_t* dst, uint32_t W, uint32_t H, uint32_t src_step, uint32_t dst_step, uint32_t radius) {
    using namespace wavelet_matrix_median;
    // zero the destination buffer for deterministic output
    std::fill(dst, dst + (size_t)H * dst_step, 0);

    // construct and run the 2D median using WM_2DMedian
    WM_2DMedian<uint8_t, WaveletMatrix<uint16_t, uint32_t>> wm;
    // val_bit_len = 8 for u8
    wm.construct(src, (int)H, (int)W, (int)src_step, 8);
    wm.median_cut_border((int)radius, dst, (int)dst_step);
}

} // extern "C"
