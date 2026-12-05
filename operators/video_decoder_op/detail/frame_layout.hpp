// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <limits>
#include <optional>

/// @file
/// Byte layout of a decoded NV12 or P010 frame.
///
/// Private to the module. Kept free of the codec headers so it can be tested without a GPU.

namespace holoscan::multimedia::detail {

/// Alignment of every row in a decoded frame, in bytes.
///
/// The module chooses the row stride rather than inheriting the decoder's mapped pitch, which is a
/// driver detail with no documented upper bound. A stride the module owns is what lets the output
/// pool be sized once from the declared maximum dimensions and be guaranteed to fit every frame.
inline constexpr std::uint32_t kRowAlignmentBytes = 256;

/// Plane sizes of one frame: a full-height luma plane followed by a half-height interleaved chroma
/// plane at the same row stride.
struct FrameLayout {
  std::uint64_t row_stride_bytes = 0;
  std::uint32_t chroma_height = 0;
  std::uint64_t luma_bytes = 0;
  std::uint64_t chroma_bytes = 0;
  std::uint64_t total_bytes = 0;
};

/// @brief Compute the layout of a 4:2:0 frame at the module's row alignment.
///
/// Chroma rounds up in both directions so an odd-sized frame keeps the chroma row and column that
/// describe its last luma row and column. Both byte counts grow monotonically with width, height
/// and sample size, so the layout of the declared maximum dimensions at two bytes per sample bounds
/// every smaller frame.
///
/// @param width Visible width in pixels.
/// @param height Visible height in pixels.
/// @param bytes_per_sample 1 for NV12, 2 for P010.
/// @return The layout, or empty when a byte count would not fit in 64 bits.
[[nodiscard]] constexpr std::optional<FrameLayout> frame_layout(
    std::uint32_t width, std::uint32_t height, std::uint32_t bytes_per_sample) noexcept {
  constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();

  // A chroma row holds one interleaved pair per two luma columns, rounded up.
  const std::uint64_t chroma_columns = (static_cast<std::uint64_t>(width) + 1U) / 2U;
  const std::uint64_t row_bytes = chroma_columns * 2U * bytes_per_sample;
  const std::uint64_t stride =
      (row_bytes + kRowAlignmentBytes - 1U) / kRowAlignmentBytes * kRowAlignmentBytes;
  const std::uint32_t chroma_height = static_cast<std::uint32_t>((height + 1ULL) / 2U);

  if (height != 0U && stride > kMax / height) {
    return std::nullopt;
  }
  const std::uint64_t luma_bytes = stride * height;
  if (chroma_height != 0U && stride > kMax / chroma_height) {
    return std::nullopt;
  }
  const std::uint64_t chroma_bytes = stride * chroma_height;
  if (luma_bytes > kMax - chroma_bytes) {
    return std::nullopt;
  }
  return FrameLayout{.row_stride_bytes = stride,
                     .chroma_height = chroma_height,
                     .luma_bytes = luma_bytes,
                     .chroma_bytes = chroma_bytes,
                     .total_bytes = luma_bytes + chroma_bytes};
}

}  // namespace holoscan::multimedia::detail
