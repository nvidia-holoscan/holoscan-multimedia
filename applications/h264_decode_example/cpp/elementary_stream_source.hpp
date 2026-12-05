// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// clang-format off: IncludeBlocks: Regroup would sort <holoscan/...> in among the standard
// library headers, which is the order cpplint's build/include_order check rejects.
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/port.hpp>
#include <holoscan/core/temporal_contract.hpp>

#include "decode_progress.hpp"  // NOLINT(build/include_subdir)
// clang-format on

namespace holoscan::multimedia::example {

/// @brief Reads an H.264/HEVC Annex-B elementary stream and emits it as packets.
///
/// Splits the file on Annex-B start codes and emits one access unit per tick. This is example
/// code, not a shipped operator: it reads the whole file into memory at `start()` and does no
/// container demuxing, which is fine for demonstrating the decoder and wrong for anything else.
class ElementaryStreamSourceOp final : public holoscan::Operator<> {
 public:
  /// @param path     Path to an Annex-B elementary stream file.
  /// @param progress Shared state the source publishes the expected frame count to, just before it
  ///                 sends end of stream, so the application can tell when the decoder has drained.
  ElementaryStreamSourceOp(std::string path, std::shared_ptr<DecodeProgress> progress);

  void setup(holoscan::OperatorSpec& spec) override;
  [[nodiscard]] holoscan::Contract contract() const override;
  void start() override;
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override;

  /// One access unit of compressed bytes, host-resident.
  holoscan::Output<holoscan::Tensor> packets;

  /// @return Number of access units the file was split into, valid after start().
  [[nodiscard]] std::size_t packet_count() const noexcept { return offsets_.size(); }

 private:
  std::string path_;
  std::shared_ptr<DecodeProgress> progress_;
  /// Pictures in the stream, counted in start(): the frames the decoder will deliver.
  std::uint64_t expected_frames_ = 0;
  std::vector<std::uint8_t> bitstream_;
  /// Byte offset of each access unit, plus a trailing sentinel at the end of the stream.
  std::vector<std::size_t> offsets_;
  std::size_t next_ = 0;
  /// Set once the zero-length end-of-stream packet has been emitted. After that the source stays
  /// quiet: it does not ask the run to stop, because stopping closes admission to callbacks that
  /// are still queued. The application stops once the sink has received `expected_frames_`.
  bool flushed_ = false;
};

}  // namespace holoscan::multimedia::example
