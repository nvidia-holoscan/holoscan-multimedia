// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "video_decoder_op/detail/codec_backend.hpp"

/// @file
/// Colour space derived from a bitstream's signalled VUI values.
///
/// Private to the module. Kept free of the codec headers so it can be tested without a GPU.

namespace holoscan::multimedia::detail {

/// @brief Map signalled colour primaries and transfer characteristics onto a surface colour space.
///
/// The inputs are the ITU-T H.273 / ISO 23001-8 `colour_primaries` and `transfer_characteristics`
/// codes that both H.264 and HEVC VUI carry. Primaries alone cannot distinguish SDR from HDR, so
/// BT.2020 primaries are resolved by transfer: PQ (16) and HLG (18) have their own values, and the
/// BT.2020 transfer (14, 15, or 1, which is the same curve) maps to plain REC2020.
///
/// Anything the schema cannot name stays unspecified rather than being approximated, because a
/// wrong colour space is worse than an absent one: a consumer told REC709 will convert with the
/// wrong matrix instead of asking. That includes BT.2020 primaries with an unstated transfer, and
/// PQ or HLG on any other primaries.
///
/// @param primaries H.273 `colour_primaries` code.
/// @param transfer H.273 `transfer_characteristics` code.
/// @param video_signal_present Whether the stream carries any signal description at all.
[[nodiscard]] constexpr SurfaceColorSpace to_color_space(unsigned char primaries,
                                                         unsigned char transfer,
                                                         bool video_signal_present) noexcept {
  constexpr unsigned char kBt2020Primaries = 9;
  constexpr unsigned char kTransferPq = 16;
  constexpr unsigned char kTransferHlg = 18;

  if (!video_signal_present) {
    return SurfaceColorSpace::kUnspecified;
  }
  const bool hdr_transfer = transfer == kTransferPq || transfer == kTransferHlg;
  if (primaries == kBt2020Primaries) {
    if (transfer == kTransferPq) {
      return SurfaceColorSpace::kRec2020Pq;
    }
    if (transfer == kTransferHlg) {
      return SurfaceColorSpace::kRec2020Hlg;
    }
    // BT.709 transfer (1) and the BT.2020 10- and 12-bit transfers (14, 15) are the same curve.
    return (transfer == 1 || transfer == 14 || transfer == 15) ? SurfaceColorSpace::kRec2020
                                                               : SurfaceColorSpace::kUnspecified;
  }
  if (hdr_transfer) {
    return SurfaceColorSpace::kUnspecified;
  }
  switch (primaries) {
    case 1:  // BT.709
      return SurfaceColorSpace::kRec709;
    case 5:  // BT.470 System B/G
    case 6:  // BT.601 525-line (SMPTE 170M)
    case 7:  // SMPTE 240M
      return SurfaceColorSpace::kRec601;
    default:
      return SurfaceColorSpace::kUnspecified;
  }
}

}  // namespace holoscan::multimedia::detail
