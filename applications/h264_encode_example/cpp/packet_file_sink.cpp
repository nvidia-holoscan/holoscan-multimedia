// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "packet_file_sink.hpp"  // NOLINT(build/include_subdir)

// clang-format off: IncludeBlocks: Regroup would sort <holoscan/...> in among the standard
// library headers, which is the order cpplint's build/include_order check rejects.
#include <ios>
#include <memory>
#include <string>
#include <utility>
// clang-format on

namespace holoscan::multimedia::example {

PacketFileSinkOp::PacketFileSinkOp(std::string path, std::shared_ptr<DecodeProgress> progress)
    : path_(std::move(path)), progress_(std::move(progress)) {}

void PacketFileSinkOp::setup(holoscan::OperatorSpec& spec) {
  spec.input(packets, "packets").queue_depth(1U);
}

holoscan::Contract PacketFileSinkOp::contract() const {
  holoscan::Contract result;
  result.trigger(holoscan::OnEach{packets});
  return result;
}

void PacketFileSinkOp::start() { file_.open(path_, std::ios::binary | std::ios::trunc); }

holoscan::expected<void, holoscan::Error> PacketFileSinkOp::compute(
    holoscan::ExecutionContext& /*context*/) {
  auto received = packets.receive();
  if (!received) {
    return holoscan::make_unexpected(std::move(received).error());
  }
  if (!file_.is_open()) {
    return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kNotReady,
                                                     "PacketFileSinkOp could not open " + path_});
  }

  const holoscan::Tensor& packet = received->data;
  file_.write(static_cast<const char*>(packet.data()),
              static_cast<std::streamsize>(packet.nbytes()));
  file_.flush();
  if (!file_) {
    return holoscan::make_unexpected(
        holoscan::Error{holoscan::ErrorCode::kFailure, "write to " + path_ + " failed"});
  }
  progress_->frames.fetch_add(1);
  return {};
}

void PacketFileSinkOp::stop() { file_.close(); }

}  // namespace holoscan::multimedia::example
