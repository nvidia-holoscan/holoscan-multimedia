// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// clang-format off: IncludeBlocks: Regroup would sort <holoscan/...> in among the standard
// library headers, which is the order cpplint's build/include_order check rejects.
#include <cstdint>
#include <fstream>
#include <memory>
#include <string>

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

/// @brief Appends each encoded access unit to an Annex-B elementary stream file.
///
/// Example code, not a shipped operator. The encoder emits Annex-B access units (with the
/// sequence header on each IDR), so concatenating them gives a file `ffplay` and `ffprobe` read.
class PacketFileSinkOp final : public holoscan::Operator<> {
 public:
  /// @param path     File to write; truncated if it exists.
  /// @param progress Shared state whose `frames` counts the packets written.
  PacketFileSinkOp(std::string path, std::shared_ptr<DecodeProgress> progress);

  void setup(holoscan::OperatorSpec& spec) override;
  [[nodiscard]] holoscan::Contract contract() const override;
  void start() override;
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override;
  void stop() override;

  /// Encoded access units from the encoder.
  holoscan::Input<holoscan::Tensor> packets;

 private:
  std::string path_;
  std::shared_ptr<DecodeProgress> progress_;
  std::ofstream file_;
};

}  // namespace holoscan::multimedia::example
