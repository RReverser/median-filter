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

extern "C" {

// Apply the C++ median filter implementation.
// src: pointer to source pixels (row-major), src_step: stride (pixels) per row
// dst: pointer to destination buffer (row-major), dst_step: stride per row
// W, H: width and height of the (unpadded) image
// radius: radius of the square window
void median_filter_cpp(const uint8_t* src, uint8_t* dst, uint32_t W, uint32_t H,
                       uint32_t src_step, uint32_t dst_step, uint32_t radius) {
  using namespace fast_isotropic_median_filter;

  const int w = static_cast<int>(W);
  const int h = static_cast<int>(H);
  const int r = static_cast<int>(radius);

  // radius == 0 is a no-op; copy source to destination and return to avoid
  // calling the C++ implementation which expects input padded by radius.
  if (r == 0) {
    for (int y = 0; y < h; ++y) {
      const uint8_t* src_row = src + (size_t)y * src_step;
      uint8_t* dst_row = dst + (size_t)y * dst_step;
      std::memcpy(dst_row, src_row, (size_t)w * sizeof(uint8_t));
    }
    return;
  }

  // Input to the C++ algorithm expects the input to be padded by `radius`
  // on each side relative to the output. Create a padded input image and
  // copy the unpadded source into the center. Pad with zeros.
  const int in_w = w + 2 * r;
  const int in_h = h + 2 * r;

  ImageGrayU8 input_padded(in_w, in_h, static_cast<uint8_t>(0));
  ImageGrayU8 output(w, h);  // output size equals original (unpadded) image

  // Copy src into center of input_padded.
  for (int y = 0; y < h; ++y) {
    const uint8_t* src_row = src + (size_t)y * src_step;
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
  FastIsotropicMedianFilterSimple(input_padded.ReadView(), 0.5f,
                                  output.WriteView());

  // Copy output to dst buffer.
  for (int y = 0; y < h; ++y) {
    uint8_t* dst_row = dst + (size_t)y * dst_step;
    for (int x = 0; x < w; ++x) {
      dst_row[x] = output(x, y);
    }
  }
}

int32_t threshold_for_radius(int32_t radius) {
  return fast_isotropic_median_filter::ThresholdForRadius(radius);
}

int32_t value_in_range(uint16_t v, int32_t col, int32_t row,
                       int32_t threshold) {
  return fast_isotropic_median_filter::ValueInRange(v, col, row, threshold);
}

uint16_t find_rank(const uint16_t* omnigram, int32_t col, int32_t row,
                   int32_t threshold, int32_t direction, uint8_t* pivot,
                   uint16_t* count, uint16_t* /*cardinal_output*/) {
  using namespace fast_isotropic_median_filter;
  if (direction == 1) {
    return FindRank<kSearchUpward, uint8_t>(
        std::span(omnigram, std::dynamic_extent), col, row, threshold, 50,
        *count, *pivot);
  } else {
    return FindRank<kSearchDownward, uint8_t>(
        std::span(omnigram, std::dynamic_extent), col, row, threshold, 50,
        *count, *pivot);
  }
}

void ordinal_transform_simple_u8(const uint8_t* cardinal_input,
                                 uint16_t* ordinal_output,
                                 uint8_t* sorted_values,
                                 uint16_t* sorted_coords, size_t width,
                                 size_t height, size_t cardinal_stride,
                                 size_t ordinal_stride) {
  using namespace fast_isotropic_median_filter;
  ReadViewGray<uint8_t> cardinal_view(cardinal_input, static_cast<int>(width),
                                      static_cast<int>(height),
                                      static_cast<int>(cardinal_stride));
  WriteViewGray<uint16_t> ordinal_view(ordinal_output, static_cast<int>(width),
                                       static_cast<int>(height),
                                       static_cast<int>(ordinal_stride));
  std::span<uint8_t> sorted_values_span(sorted_values, width * height);
  std::span<uint16_t> sorted_coords_span(sorted_coords, width * height);
  OrdinalTransformSimple<uint8_t, uint16_t>(
      cardinal_view, ordinal_view, sorted_values_span, sorted_coords_span);
}

void ordinal_transform_simple_u16(const uint16_t* cardinal_input,
                                  uint16_t* ordinal_output,
                                  uint16_t* sorted_values,
                                  uint16_t* sorted_coords, size_t width,
                                  size_t height, size_t cardinal_stride,
                                  size_t ordinal_stride) {
  using namespace fast_isotropic_median_filter;
  ReadViewGray<uint16_t> cardinal_view(cardinal_input, static_cast<int>(width),
                                       static_cast<int>(height),
                                       static_cast<int>(cardinal_stride));
  WriteViewGray<uint16_t> ordinal_view(ordinal_output, static_cast<int>(width),
                                       static_cast<int>(height),
                                       static_cast<int>(ordinal_stride));
  std::span<uint16_t> sorted_values_span(sorted_values, width * height);
  std::span<uint16_t> sorted_coords_span(sorted_coords, width * height);
  OrdinalTransformSimple<uint16_t, uint16_t>(
      cardinal_view, ordinal_view, sorted_values_span, sorted_coords_span);
}

void solve_first_pixel_u8(const uint8_t* ordinal_input, uint16_t rank,
                          size_t support, const uint16_t* omnigram,
                          const uint8_t* inset,
                          const uint8_t* ordinal_to_cardinal_lut,
                          uint8_t* pivot, uint16_t* count,
                          uint8_t* cardinal_output, size_t col,
                          size_t input_width, size_t input_height,
                          size_t output_width, size_t output_height,
                          size_t ordinal_stride, size_t cardinal_stride) {
  using namespace fast_isotropic_median_filter;
  ReadViewGray<uint8_t> ordinal_view(
      ordinal_input, static_cast<int>(input_width),
      static_cast<int>(input_height), static_cast<int>(ordinal_stride));
  WriteViewGray<uint8_t> cardinal_view(
      cardinal_output, static_cast<int>(output_width),
      static_cast<int>(output_height), static_cast<int>(cardinal_stride));
  std::span<const uint8_t> lut_span(ordinal_to_cardinal_lut,
                                    std::dynamic_extent);
  SolveFirstPixel<uint8_t>(
      ordinal_view, static_cast<int>(rank), static_cast<int>(support),
      std::span(omnigram, std::dynamic_extent),
      std::span(inset, std::dynamic_extent), lut_span, *pivot, *count,
      cardinal_view, static_cast<int>(col));
}

void solve_first_pixel_u16(const uint8_t* ordinal_input, uint16_t rank,
                           size_t support, const uint16_t* omnigram,
                           const uint8_t* inset,
                           const uint16_t* ordinal_to_cardinal_lut,
                           uint8_t* pivot, uint16_t* count,
                           uint16_t* cardinal_output, size_t col,
                           size_t input_width, size_t input_height,
                           size_t output_width, size_t output_height,
                           size_t ordinal_stride, size_t cardinal_stride) {
  using namespace fast_isotropic_median_filter;
  ReadViewGray<uint8_t> ordinal_view(
      ordinal_input, static_cast<int>(input_width),
      static_cast<int>(input_height), static_cast<int>(ordinal_stride));
  WriteViewGray<uint16_t> cardinal_view(
      cardinal_output, static_cast<int>(output_width),
      static_cast<int>(output_height), static_cast<int>(cardinal_stride));
  // For 16-bit cardinal values the LUT is expected to have 65536 entries.
  std::span<const uint16_t> lut_span(ordinal_to_cardinal_lut, 65536);
  SolveFirstPixel<uint16_t>(
      ordinal_view, static_cast<int>(rank), static_cast<int>(support),
      std::span(omnigram, std::dynamic_extent),
      std::span(inset, std::dynamic_extent), lut_span, *pivot, *count,
      cardinal_view, static_cast<int>(col));
}

void solve_first_row_u8(const uint8_t* ordinal_input, uint16_t rank,
                        size_t support, const uint16_t* omnigram,
                        const uint8_t* inset,
                        const uint8_t* ordinal_to_cardinal_lut, uint8_t* pivot,
                        uint16_t* count, uint8_t* cardinal_output,
                        size_t input_width, size_t input_height,
                        size_t output_width, size_t output_height,
                        size_t ordinal_stride, size_t cardinal_stride) {
  using namespace fast_isotropic_median_filter;
  ReadViewGray<uint8_t> ordinal_view(
      ordinal_input, static_cast<int>(input_width),
      static_cast<int>(input_height), static_cast<int>(ordinal_stride));
  WriteViewGray<uint8_t> cardinal_view(
      cardinal_output, static_cast<int>(output_width),
      static_cast<int>(output_height), static_cast<int>(cardinal_stride));
  std::span<const uint8_t> lut_span(ordinal_to_cardinal_lut,
                                    std::dynamic_extent);
  std::span<const uint16_t> omnigram_span(omnigram, std::dynamic_extent);
  std::span<const uint8_t> inset_span(inset, std::dynamic_extent);
  std::span<uint8_t> pivot_span(pivot, output_width);
  std::span<uint16_t> count_span(count, output_width);
  SolveFirstRow<uint8_t, uint8_t>(ordinal_view, static_cast<int>(rank),
                                  static_cast<int>(support), omnigram_span,
                                  inset_span, lut_span, pivot_span, count_span,
                                  cardinal_view);
}

void solve_first_row_u16(const uint8_t* ordinal_input, uint16_t rank,
                         size_t support, const uint16_t* omnigram,
                         const uint8_t* inset,
                         const uint16_t* ordinal_to_cardinal_lut,
                         uint8_t* pivot, uint16_t* count,
                         uint16_t* cardinal_output, size_t input_width,
                         size_t input_height, size_t output_width,
                         size_t output_height, size_t ordinal_stride,
                         size_t cardinal_stride) {
  using namespace fast_isotropic_median_filter;
  ReadViewGray<uint8_t> ordinal_view(
      ordinal_input, static_cast<int>(input_width),
      static_cast<int>(input_height), static_cast<int>(ordinal_stride));
  WriteViewGray<uint16_t> cardinal_view(
      cardinal_output, static_cast<int>(output_width),
      static_cast<int>(output_height), static_cast<int>(cardinal_stride));
  std::span<const uint16_t> lut_span(ordinal_to_cardinal_lut,
                                     std::dynamic_extent);
  std::span<const uint16_t> omnigram_span(omnigram, std::dynamic_extent);
  std::span<const uint8_t> inset_span(inset, std::dynamic_extent);
  std::span<uint8_t> pivot_span(pivot, output_width);
  SolveFirstRow<uint8_t, uint16_t>(
      ordinal_view, static_cast<int>(rank), static_cast<int>(support),
      omnigram_span, inset_span, lut_span, pivot_span,
      std::span(count, output_width), cardinal_view);
}

uint16_t search_up_down(size_t col, size_t row, size_t threshold, uint16_t rank,
                        const uint16_t* omnigram, uint8_t* pivot,
                        uint16_t* count) {
  using namespace fast_isotropic_median_filter;
  return SearchUpDown(static_cast<int>(col), static_cast<int>(row),
                      static_cast<int>(threshold), static_cast<int>(rank),
                      std::span<const uint16_t>(omnigram, std::dynamic_extent),
                      *pivot, *count);
}

void transpose_first_rows_u8(const uint8_t* ordinal_input, size_t width,
                             size_t height, size_t stride, int radius,
                             const uint8_t* inset, size_t inset_length,
                             uint8_t* pixels_left, size_t pixels_left_length,
                             uint8_t* pixels_right,
                             size_t pixels_right_length) {
  using namespace fast_isotropic_median_filter;
  ReadViewGray<uint8_t> ordinal_view(ordinal_input, static_cast<int>(width),
                                     static_cast<int>(height),
                                     static_cast<int>(stride));
  std::span<const uint8_t> inset_span(inset, inset_length);
  std::span<uint8_t> pixels_left_span(pixels_left, pixels_left_length);
  std::span<uint8_t> pixels_right_span(pixels_right, pixels_right_length);

  TransposeFirstRows<uint8_t>(ordinal_view, radius, inset_span,
                              pixels_left_span, pixels_right_span);
}

void transpose_first_rows_u16(const uint16_t* ordinal_input, size_t width,
                              size_t height, size_t stride, int radius,
                              const uint8_t* inset, size_t inset_length,
                              uint16_t* pixels_left, size_t pixels_left_length,
                              uint16_t* pixels_right,
                              size_t pixels_right_length) {
  using namespace fast_isotropic_median_filter;
  ReadViewGray<uint16_t> ordinal_view(ordinal_input, static_cast<int>(width),
                                      static_cast<int>(height),
                                      static_cast<int>(stride));
  std::span<const uint8_t> inset_span(inset, inset_length);
  std::span<uint16_t> pixels_left_span(pixels_left, pixels_left_length);
  std::span<uint16_t> pixels_right_span(pixels_right, pixels_right_length);

  TransposeFirstRows<uint16_t>(ordinal_view, radius, inset_span,
                               pixels_left_span, pixels_right_span);
}

}  // extern "C"
