// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <cstdint>

namespace holoscan::multimedia::example {

/// @brief State the source, the sink and the application share.
///
/// Operator state read back through a graph handle is not the instance the Runtime computes with,
/// so the operators and the application share this object instead.
struct DecodeProgress {
  /// Frames the sink has received.
  std::atomic<std::uint64_t> frames{0};
  /// Set by the sink when a requested frame count has been reached.
  std::atomic<bool> complete{false};
  /// Frames the decoder will deliver for the whole stream, published by the source before it sends
  /// end of stream. Zero until then. One frame per access unit holds for the bundled stream; it
  /// would not for field-coded video, where two fields make one frame.
  std::atomic<std::uint64_t> expected_frames{0};
};

}  // namespace holoscan::multimedia::example
