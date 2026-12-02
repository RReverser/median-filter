// Copyright 2025-2026 Ingvar Stepanyan
//
// Minimal C-compatible wrapper around the Fast Isotropic Median Filter
// so it can be built into a static object and linked from Rust.

#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>

#include "fast_isotropic_median_filter.h"
#include "image.h"
#include "thread_pool.h"

// Installs the library's global ThreadPool exactly once and returns the mutex
// that serializes calls into the library.
//
// This must not live inside the `median_filter<T>` template: a function-local
// static there exists once per instantiation, so the u8 and u16 entry points
// would each install their own pool. A caller that enqueued its tiles on the
// first pool would then wait on the second one, return while its tiles were
// still being processed, and free the buffers under them.
static std::mutex& EnsureThreadPool() {
  using namespace fast_isotropic_median_filter;
  static std::mutex mutex;
  static const bool installed = [] {
    SetThreadPool(new ThreadPool(ThreadPool::DefaultNumThreads()));
    return true;
  }();
  (void)installed;
  return mutex;
}

// Apply the C++ median filter implementation.
// src: pointer to source pixels (row-major), src_step: stride (pixels) per row
// dst: pointer to destination buffer (row-major), dst_step: stride per row
// W, H: width and height of the (unpadded) image
// radius: radius of the circular window
// percentile: which of each window's values to select, from 0 to 1
template <typename T>
void median_filter(const T* src, T* dst, uint32_t W, uint32_t H,
                   uint32_t src_step, uint32_t dst_step, uint32_t radius,
                   float percentile) {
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

  ImagePlanar<T> input_padded(in_w, in_h, 1, 0);

  // Copy src into center of input_padded.
  CopyContents(
      ReadViewPlanar<T>(src, w, h, 1),
      FastCrop(input_padded.WriteView(), r, r, w + r, h + r)
  );

  // The C++ library keeps its thread pool in a single global and waits on the
  // whole pool rather than on the caller's own tasks, so it is not safe to
  // call concurrently. Serialize all calls; the pool still uses every core.
  std::lock_guard<std::mutex> lock(EnsureThreadPool());

  // Run the filter at the requested percentile.
  FastIsotropicMedianFilterOptions options;
  options.radius = radius;
  options.percentile = percentile;
  absl::Status status = FastIsotropicMedianFilter(
      input_padded.ReadView(), options,
      WriteViewPlanar<T>(dst, w, h, 1, dst_step,
                         static_cast<size_t>(dst_step) * h));
  if (!status.ok()) {
    std::cerr << "Median filter error: " << status << std::endl;
    std::abort();
  }

  std::cout << std::flush;
}

extern "C" {
void median_filter_cpp_u8(const uint8_t* src, uint8_t* dst, uint32_t W,
                          uint32_t H, uint32_t src_step, uint32_t dst_step,
                          uint32_t radius, float percentile) {
  median_filter<uint8_t>(src, dst, W, H, src_step, dst_step, radius,
                          percentile);
}

void median_filter_cpp_u16(const uint16_t* src, uint16_t* dst, uint32_t W,
                           uint32_t H, uint32_t src_step, uint32_t dst_step,
                           uint32_t radius, float percentile) {
  median_filter<uint16_t>(src, dst, W, H, src_step, dst_step, radius,
                          percentile);
}
}  // extern "C"
