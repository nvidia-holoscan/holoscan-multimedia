// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>

#include "video_decoder_op/detail/surface_validation.hpp"

namespace {
namespace detail = holoscan::multimedia::detail;

/// Build metadata without touching CUDA. Representative test: AcceptsBothOpaqueByteCarriers.
detail::DecodedSurface make_surface(detail::SurfaceFormat format, std::uint32_t width = 321U,
                                    std::uint32_t height = 241U) {
  const auto layout =
      detail::frame_layout(width, height, format == detail::SurfaceFormat::kP010 ? 2U : 1U);
  static const char storage = 0;  // Only pointer presence is checked; no bytes are read.
  detail::DecodedSurface surface;
  surface.device_ptr = &storage;
  surface.width = width;
  surface.height = height;
  surface.format = format;
  surface.significant_bits = format == detail::SurfaceFormat::kP010 ? 10U : 0U;
  surface.size_bytes = layout->total_bytes;
  surface.planes = {{0U, static_cast<std::uint32_t>(layout->row_stride_bytes), layout->luma_bytes},
                    {layout->luma_bytes, static_cast<std::uint32_t>(layout->row_stride_bytes),
                     layout->chroma_bytes}};
  return surface;
}

TEST(SurfaceValidationTest, AcceptsBothOpaqueByteCarriers) {
  // Key setup: odd dimensions exercise rounded chroma geometry and aligned row padding.
  EXPECT_FALSE(detail::decoded_surface_error(make_surface(detail::SurfaceFormat::kNV12)));
  EXPECT_FALSE(detail::decoded_surface_error(make_surface(detail::SurfaceFormat::kP010)));
}

TEST(SurfaceValidationTest, RefusesUnknownFormatsAndIncorrectPrecision) {
  // Key setup: each case keeps a valid layout and changes only the format or its precision, so
  // the refusal comes from the enum and significant_bits relationship, not from geometry.
  auto surface = make_surface(detail::SurfaceFormat::kNV12);
  surface.format = static_cast<detail::SurfaceFormat>(255);
  EXPECT_TRUE(detail::decoded_surface_error(surface));
  surface = make_surface(detail::SurfaceFormat::kP010);
  surface.significant_bits = 8U;
  EXPECT_TRUE(detail::decoded_surface_error(surface));
  surface = make_surface(detail::SurfaceFormat::kNV12);
  surface.significant_bits = 10U;
  EXPECT_TRUE(detail::decoded_surface_error(surface));
}

TEST(SurfaceValidationTest, RefusesTruncatedBackingAndMissingPlanes) {
  // Key setup: one byte short of the aligned span, then a surface missing its chroma plane.
  auto surface = make_surface(detail::SurfaceFormat::kNV12);
  --surface.size_bytes;
  EXPECT_TRUE(detail::decoded_surface_error(surface));
  surface = make_surface(detail::SurfaceFormat::kNV12);
  surface.planes.pop_back();
  EXPECT_TRUE(detail::decoded_surface_error(surface));
}

TEST(SurfaceValidationTest, RefusesOverlappingOverflowingOrMisalignedPlanes) {
  // Key setup: chroma aliasing luma, a chroma offset that would overflow, and a luma pitch one
  // byte off the 256-byte-aligned stride. Each would otherwise reach the device copy.
  auto surface = make_surface(detail::SurfaceFormat::kP010);
  surface.planes[1].offset_bytes = 0U;
  EXPECT_TRUE(detail::decoded_surface_error(surface));
  surface.planes[1].offset_bytes = std::numeric_limits<std::uint64_t>::max();
  EXPECT_TRUE(detail::decoded_surface_error(surface));
  surface = make_surface(detail::SurfaceFormat::kP010);
  --surface.planes[0].row_stride_bytes;
  EXPECT_TRUE(detail::decoded_surface_error(surface));
}

TEST(SurfaceValidationTest, RefusesZeroDimensionsAndMissingPointer) {
  // Key setup: degenerate metadata that a misbehaving backend could report.
  auto surface = make_surface(detail::SurfaceFormat::kNV12);
  surface.width = 0U;
  EXPECT_TRUE(detail::decoded_surface_error(surface));
  surface = make_surface(detail::SurfaceFormat::kNV12);
  surface.device_ptr = nullptr;
  EXPECT_TRUE(detail::decoded_surface_error(surface));
}
}  // namespace
