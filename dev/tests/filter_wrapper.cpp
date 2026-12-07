// Copyright 2025-2026 Ingvar Stepanyan
//
// Minimal C-compatible wrapper around the Fast Isotropic Median Filter
// so it can be built into a static object and linked from Rust.

#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>

#include "fast_isotropic_median_filter.h"
#include "image.h"
#include "thread_pool.h"

// The mutex that serializes calls into the library, and its thread pools,
// one per thread count asked for, which the library holds in a global.
//
// These must not live inside the `median_filter<T>` template: a function-local
// static there exists once per instantiation, so the u8 and u16 entry points
// would each have their own, and could run at once on the same global.
static std::mutex mutex;
static std::map<uint32_t, std::unique_ptr<fast_isotropic_median_filter::ThreadPool>> pools;

// Apply the C++ median filter implementation.
// src: pointer to source pixels (row-major), src_step: stride (pixels) per row
// dst: pointer to destination buffer (row-major), dst_step: stride per row
// W, H: width and height of the (unpadded) image
// radius: radius of the circular window
// percentile: which of each window's values to select, from 0 to 1
// threads: how many threads to run the filter on
template <typename T>
void median_filter(const T* src, T* dst, uint32_t W, uint32_t H,
                   uint32_t src_step, uint32_t dst_step, uint32_t radius,
                   float percentile, uint32_t threads) {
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
  // call concurrently. Serialize all calls; the pool still uses its threads.
  std::lock_guard<std::mutex> lock(mutex);
  std::unique_ptr<ThreadPool>& pool = pools[threads];
  if (!pool) pool = std::make_unique<ThreadPool>(static_cast<int>(threads));
  SetThreadPool(pool.get());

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
                          uint32_t radius, float percentile,
                          uint32_t threads) {
  median_filter<uint8_t>(src, dst, W, H, src_step, dst_step, radius,
                          percentile, threads);
}

void median_filter_cpp_u16(const uint16_t* src, uint16_t* dst, uint32_t W,
                           uint32_t H, uint32_t src_step, uint32_t dst_step,
                           uint32_t radius, float percentile,
                           uint32_t threads) {
  median_filter<uint16_t>(src, dst, W, H, src_step, dst_step, radius,
                          percentile, threads);
}
}  // extern "C"
