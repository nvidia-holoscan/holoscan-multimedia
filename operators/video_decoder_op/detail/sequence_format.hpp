// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// clang-format off: IncludeBlocks: Regroup would sort <holoscan/...> in among the standard
// library headers, which is the order cpplint's build/include_order check rejects.
#include <ffnvcodec/dynlink_loader.h>
// clang-format on

namespace holoscan::multimedia::detail {

/// Everything the live decoder was created from for one sequence.
///
/// A repeated sequence header is common and must not rebuild the decoder, but a header that
/// changed any of these must, because the decoder fixes them at creation: the displayed region
/// sets the size of the surfaces it produces, the scan mode selects its deinterlacing, and the
/// surface count sizes its pool. Two sequences compare equal exactly when the decoder built for
/// the first is also right for the second, so every field creation reads belongs here.
struct SequenceFormat {
  unsigned int coded_width = 0;
  unsigned int coded_height = 0;
  int chroma_format = -1;
  unsigned char bit_depth_luma_minus8 = 0;
  int codec = -1;
  int display_left = 0;
  int display_top = 0;
  int display_right = 0;
  int display_bottom = 0;
  bool progressive = false;
  unsigned int decode_surfaces = 0;

  [[nodiscard]] bool operator==(const SequenceFormat&) const = default;
};

/// @return The creation-relevant fields of a parsed sequence header.
[[nodiscard]] inline SequenceFormat sequence_format(const CUVIDEOFORMAT& format) noexcept {
  return SequenceFormat{
      .coded_width = format.coded_width,
      .coded_height = format.coded_height,
      .chroma_format = static_cast<int>(format.chroma_format),
      .bit_depth_luma_minus8 = static_cast<unsigned char>(format.bit_depth_luma_minus8),
      .codec = static_cast<int>(format.codec),
      .display_left = format.display_area.left,
      .display_top = format.display_area.top,
      .display_right = format.display_area.right,
      .display_bottom = format.display_area.bottom,
      .progressive = format.progressive_sequence != 0,
      .decode_surfaces = format.min_num_decode_surfaces,
  };
}

}  // namespace holoscan::multimedia::detail
