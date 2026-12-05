// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <string>

/// @file
/// Bit-depth admission for decoded surfaces.
///
/// Private to the module. Kept free of the codec headers so it can be tested without a GPU.

namespace holoscan::multimedia::detail {

/// @brief Explain why a stream's bit depth cannot be described by the surface formats, if it
/// cannot.
///
/// The decoder emits NV12 (8-bit) or P010 (10-bit), and the image descriptor states which. A deeper
/// stream decoded into a 16-bit container would otherwise be labelled as 10-bit, so the consumer
/// would read the wrong precision with no error anywhere.
///
/// @param luma_minus8 The stream's luma bit depth minus 8, as the parser reports it.
/// @param chroma_minus8 The stream's chroma bit depth minus 8.
/// @return Empty when the depth is supported, otherwise the reason it is not.
[[nodiscard]] inline std::optional<std::string> unsupported_bit_depth(unsigned int luma_minus8,
                                                                      unsigned int chroma_minus8) {
  const std::string luma = std::to_string(luma_minus8 + 8U) + "-bit";
  if (luma_minus8 != chroma_minus8) {
    return "NVDEC: the stream has " + luma + " luma and " + std::to_string(chroma_minus8 + 8U) +
           "-bit chroma; the output formats assume one depth for every plane";
  }
  if (luma_minus8 != 0U && luma_minus8 != 2U) {
    return "NVDEC: " + luma +
           " streams are not supported; the decoder emits NV12 (8-bit) or "
           "P010 (10-bit)";
  }
  return std::nullopt;
}

}  // namespace holoscan::multimedia::detail
