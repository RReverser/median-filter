// Copyright 2025 Google LLC
//
// Minimal C-compatible wrapper around the Fast Isotropic Median Filter
// so it can be built into a static object and linked from Rust.

#include <cstring>
#include <iostream>
#include <memory>
#include <span>

#include "fast_isotropic_median_filter_simple.cc"
#include "fast_isotropic_median_filter_simple.h"
#include "image.h"
#include "thread_pool.h"

// Apply the C++ median filter implementation.
// src: pointer to source pixels (row-major), src_step: stride (pixels) per row
// dst: pointer to destination buffer (row-major), dst_step: stride per row
// W, H: width and height of the (unpadded) image
// radius: radius of the square window
template<typename T>
void median_filter(const T* src, T* dst, uint32_t W, uint32_t H,
                       uint32_t src_step, uint32_t dst_step, uint32_t radius) {
  using namespace fast_isotropic_median_filter;

  const int w = static_cast<int>(W);
  const int h = static_cast<int>(H);
  const int r = static_cast<int>(radius);

  // radius == 0 is a no-op; copy source to destination and return to avoid
  // calling the C++ implementation which expects input padded by radius.
  if (r == 0) {
    for (int y = 0; y < h; ++y) {
      const T* src_row = src + (size_t)y * src_step;
      T* dst_row = dst + (size_t)y * dst_step;
      std::memcpy(dst_row, src_row, (size_t)w * sizeof(T));
    }
    return;
  }

  // Input to the C++ algorithm expects the input to be padded by `radius`
  // on each side relative to the output. Create a padded input image and
  // copy the unpadded source into the center. Pad with zeros.
  const int in_w = w + 2 * r;
  const int in_h = h + 2 * r;

  ImageGray<T> input_padded(in_w, in_h, static_cast<T>(0));
  ImageGray<T> output(w, h);  // output size equals original (unpadded) image

  // Copy src into center of input_padded.
  for (int y = 0; y < h; ++y) {
    const T* src_row = src + (size_t)y * src_step;
    for (int x = 0; x < w; ++x) {
      input_padded(x + r, y + r) = src_row[x];
    }
  }

  // Ensure a ThreadPool is installed for the algorithm.
  static std::unique_ptr<ThreadPool> pool = nullptr;
  if (!pool) {
    pool = std::make_unique<ThreadPool>(ThreadPool::DefaultNumThreads());
    SetThreadPoolSimple(pool.get());
  }

  // Run the median filter. Use 0.5 percentile => median.
  FastIsotropicMedianFilterSimpleOptions options = {.radius = (int)radius};
  FastIsotropicMedianFilterSimpleImpl(input_padded.ReadView(), options,
                                      WriteViewGray<T>(dst, w, h, dst_step));

  std::cout << std::flush;
}

extern "C" {
  void median_filter_cpp_u8(const uint8_t* src, uint8_t* dst, uint32_t W,
                        uint32_t H, uint32_t src_step, uint32_t dst_step,
                        uint32_t radius) {
    median_filter<uint8_t>(src, dst, W, H, src_step, dst_step, radius);
  }

  void median_filter_cpp_u16(const uint16_t* src, uint16_t* dst, uint32_t W,
                         uint32_t H, uint32_t src_step, uint32_t dst_step,
                         uint32_t radius) {
    median_filter<uint16_t>(src, dst, W, H, src_step, dst_step, radius);
  }
}  // extern "C"
