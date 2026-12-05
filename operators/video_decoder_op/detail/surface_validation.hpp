// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <string_view>

#include "video_decoder_op/detail/codec_backend.hpp"
#include "video_decoder_op/detail/frame_layout.hpp"

namespace holoscan::multimedia::detail {

/// Validate the backend's owned, aligned NV12/P010 layout before copying any frame in a burst.
/// Enum promises alone cannot prove precision, plane geometry, or addressable span. This check
/// allocates nothing; a diagnostic string is built by the caller only on failure.
[[nodiscard]] inline std::optional<std::string_view> decoded_surface_error(
    const DecodedSurface& surface) noexcept {
  if (surface.width == 0U || surface.height == 0U || surface.device_ptr == nullptr) {
    return "VideoDecoderOp: decoded surface requires nonzero dimensions and a device pointer";
  }
  std::uint32_t bytes_per_sample = 0;
  switch (surface.format) {
    case SurfaceFormat::kNV12:
      bytes_per_sample = 1U;
      if (surface.significant_bits != 0U && surface.significant_bits != 8U) {
        return "VideoDecoderOp: NV12 surface precision must be 8 bits (or implicit)";
      }
      break;
    case SurfaceFormat::kP010:
      bytes_per_sample = 2U;
      if (surface.significant_bits != 10U) {
        return "VideoDecoderOp: P010 surface precision must be 10 bits";
      }
      break;
    default:
      return "VideoDecoderOp: backend returned an unsupported surface format";
  }
  const auto layout = frame_layout(surface.width, surface.height, bytes_per_sample);
  if (!layout || surface.size_bytes != layout->total_bytes || surface.planes.size() != 2U) {
    return "VideoDecoderOp: decoded surface span or plane count disagrees with its format";
  }
  const auto& luma = surface.planes[0];
  const auto& chroma = surface.planes[1];
  if (luma.offset_bytes != 0U || luma.row_stride_bytes != layout->row_stride_bytes ||
      luma.size_bytes != layout->luma_bytes || chroma.offset_bytes != layout->luma_bytes ||
      chroma.row_stride_bytes != layout->row_stride_bytes ||
      chroma.size_bytes != layout->chroma_bytes) {
    return "VideoDecoderOp: decoded surface planes disagree with the aligned NV12/P010 layout";
  }
  return std::nullopt;
}

}  // namespace holoscan::multimedia::detail
