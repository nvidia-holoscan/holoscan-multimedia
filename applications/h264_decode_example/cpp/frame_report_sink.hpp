// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// clang-format off: IncludeBlocks: Regroup would sort <holoscan/...> in among the standard
// library headers, which is the order cpplint's build/include_order check rejects.
#include <cstdint>
#include <memory>

#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/port.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>

#include "decode_progress.hpp"  // NOLINT(build/include_subdir)
// clang-format on

namespace holoscan::multimedia::example {

/// @brief Counts decoded frames and reports the first one's description.
///
/// Stands in for a real consumer. A display pipeline would use a HolovizOp NV12 image layer
/// here; the point of this sink is to show what the decoder actually emits without needing a
/// display attached.
class FrameReportSinkOp final : public holoscan::Operator<> {
 public:
  /// @param progress   Shared counter the caller polls.
  /// @param stop_after Mark the run complete after this many frames; zero means never.
  /// @param sink_delay_ms Milliseconds to spend on each frame, standing in for a consumer slower
  ///                      than the source (a display, a network sink).
  FrameReportSinkOp(std::shared_ptr<DecodeProgress> progress, std::uint64_t stop_after,
                    std::uint32_t sink_delay_ms = 0U);

  void setup(holoscan::OperatorSpec& spec) override;
  [[nodiscard]] holoscan::Contract contract() const override;
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override;

  /// Decoded frames from the decoder.
  holoscan::Input<holoscan::schema::ImageT> frame;

 private:
  std::shared_ptr<DecodeProgress> progress_;
  std::uint64_t stop_after_;
  std::uint32_t sink_delay_ms_;
  bool described_ = false;
};

}  // namespace holoscan::multimedia::example
