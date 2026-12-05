// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "frame_report_sink.hpp"  // NOLINT(build/include_subdir)

// clang-format off: IncludeBlocks: Regroup would sort <holoscan/...> in among the standard
// library headers, which is the order cpplint's build/include_order check rejects.
#include <chrono>
#include <iostream>
#include <thread>
#include <utility>
// clang-format on

namespace holoscan::multimedia::example {
namespace {

[[nodiscard]] const char* encoding_name(holoscan::schema::ImageEncoding encoding) {
  switch (encoding) {
    case holoscan::schema::ImageEncoding_NV12:
      return "NV12";
    case holoscan::schema::ImageEncoding_P010:
      return "P010";
    default:
      return "other";
  }
}

[[nodiscard]] const char* color_space_name(holoscan::schema::ColorSpace space) {
  switch (space) {
    case holoscan::schema::ColorSpace_REC601:
      return "REC601";
    case holoscan::schema::ColorSpace_REC709:
      return "REC709";
    case holoscan::schema::ColorSpace_REC2020:
      return "REC2020";
    case holoscan::schema::ColorSpace_REC2020_PQ:
      return "REC2020_PQ";
    case holoscan::schema::ColorSpace_REC2020_HLG:
      return "REC2020_HLG";
    default:
      return "UNSPECIFIED";
  }
}

}  // namespace

FrameReportSinkOp::FrameReportSinkOp(std::shared_ptr<DecodeProgress> progress,
                                     std::uint64_t stop_after, std::uint32_t sink_delay_ms)
    : progress_(std::move(progress)), stop_after_(stop_after), sink_delay_ms_(sink_delay_ms) {}

void FrameReportSinkOp::setup(holoscan::OperatorSpec& spec) {
  spec.input(frame, "frame")
      .queue_depth(1U)
      .expects_field(holoscan::schema::ImageFields::encoding,
                     {holoscan::schema::ImageEncoding_NV12, holoscan::schema::ImageEncoding_P010});
}

holoscan::Contract FrameReportSinkOp::contract() const {
  holoscan::Contract result;
  result.trigger(holoscan::OnEach{frame});
  return result;
}

holoscan::expected<void, holoscan::Error> FrameReportSinkOp::compute(
    holoscan::ExecutionContext& /*context*/) {
  auto image = frame.receive_data();
  if (!image) {
    return holoscan::make_unexpected(std::move(image).error());
  }

  // Describe the first frame, so the format the decoder chose is visible without a debugger.
  if (!described_) {
    described_ = true;
    std::cout << "first frame: " << image->width << "x" << image->height << " "
              << encoding_name(image->encoding)
              << " color_space=" << color_space_name(image->color_space)
              << " planes=" << image->plane_layouts.size() << '\n';
    for (std::size_t i = 0; i < image->plane_layouts.size(); ++i) {
      const auto& plane = image->plane_layouts[i];
      std::cout << "  plane " << i << ": offset=" << plane.offset_bytes()
                << " row_stride=" << plane.row_stride_bytes() << " size=" << plane.size_bytes()
                << '\n';
    }
  }

  if (sink_delay_ms_ != 0U) {
    std::this_thread::sleep_for(std::chrono::milliseconds{sink_delay_ms_});
  }

  const std::uint64_t count = progress_->frames.fetch_add(1) + 1;
  if (stop_after_ != 0U && count >= stop_after_) {
    progress_->complete.store(true);
  }
  return {};
}

}  // namespace holoscan::multimedia::example
