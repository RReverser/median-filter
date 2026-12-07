// ITK's rank filter with the same circular window as this crate, for
// `benches/median_bench.rs` to compare with.

#include <algorithm>
#include <cstdint>

#include "itkFlatStructuringElement.h"
#include "itkImage.h"
#include "itkImportImageFilter.h"
#include "itkMultiThreaderBase.h"
#include "itkRankImageFilter.h"

namespace {

// Filters `src` into `dst`, both `width` by `height`, with the window of
// radius `radius`: the offsets whose squared distance is at most
// `threshold`, the crate's `CircularKernel::threshold`, on `threads`
// threads.
template <typename Pixel>
void Median(const Pixel* src, Pixel* dst, uint32_t width, uint32_t height,
            uint32_t radius, uint32_t threshold, uint32_t threads) {
  using Image = itk::Image<Pixel, 2>;
  using Kernel = itk::FlatStructuringElement<2>;

  auto import = itk::ImportImageFilter<Pixel, 2>::New();
  typename Image::RegionType region;
  region.SetSize({width, height});
  import->SetRegion(region);
  import->SetImportPointer(const_cast<Pixel*>(src), width * height, false);

  typename Kernel::RadiusType kernel_radius;
  kernel_radius.Fill(radius);
  Kernel kernel;
  kernel.SetRadius(kernel_radius);
  for (auto it = kernel.Begin(); it != kernel.End(); ++it) {
    auto offset = kernel.GetOffset(it - kernel.Begin());
    *it = uint64_t(offset[0] * offset[0] + offset[1] * offset[1]) <= threshold;
  }

  auto rank = itk::RankImageFilter<Image, Image, Kernel>::New();
  rank->SetInput(import->GetOutput());
  rank->SetKernel(kernel);
  rank->SetRank(0.5);
  rank->SetNumberOfWorkUnits(threads);
  rank->GetMultiThreader()->SetMaximumNumberOfThreads(threads);
  rank->GetMultiThreader()->SetNumberOfWorkUnits(threads);
  rank->Update();
  const Pixel* out = rank->GetOutput()->GetBufferPointer();
  std::copy(out, out + size_t(width) * height, dst);
}

}  // namespace

extern "C" void itk_median_u8(const uint8_t* src, uint8_t* dst, uint32_t width,
                              uint32_t height, uint32_t radius, uint32_t threshold,
                              uint32_t threads) {
  Median(src, dst, width, height, radius, threshold, threads);
}

extern "C" void itk_median_u16(const uint16_t* src, uint16_t* dst, uint32_t width,
                               uint32_t height, uint32_t radius, uint32_t threshold,
                               uint32_t threads) {
  Median(src, dst, width, height, radius, threshold, threads);
}
