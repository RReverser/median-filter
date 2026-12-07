# Builds `itk_median.cpp` as a shared library against an installed ITK, for
# `build.rs` with the `__itk` feature.
cmake_minimum_required(VERSION 3.16)
# C too: the dependencies ITK's CMake config looks for need it.
project(itk_median C CXX)
find_package(ITK REQUIRED COMPONENTS ITKCommon ITKMathematicalMorphology)
include(${ITK_USE_FILE})
add_library(itk_median SHARED itk_median.cpp)
target_compile_features(itk_median PRIVATE cxx_std_17)
target_link_libraries(itk_median PRIVATE ${ITK_LIBRARIES})
install(TARGETS itk_median LIBRARY DESTINATION lib)
