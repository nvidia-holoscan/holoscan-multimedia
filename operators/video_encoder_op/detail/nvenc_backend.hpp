// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// clang-format off: IncludeBlocks: Regroup would sort <holoscan/...> in among the standard
// library headers, which is the order cpplint's build/include_order check rejects.
#include <cuda.h>
#include <ffnvcodec/dynlink_loader.h>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <string_view>
#include <vector>

#include "video_encoder_op/detail/encoder_backend.hpp"
// clang-format on

namespace holoscan::multimedia::detail {

/// @brief NVENC implementation of the encoder backend.
///
/// Uses the Video Codec SDK's encode API, with the declarations supplied by ffnvcodec's MIT
/// headers and `libnvidia-encode` resolved through `dlopen`. Nothing driver-owned is linked or
/// redistributed, which is the same arrangement the decoder's NVDEC backend uses and the reason
/// this module ships under Apache-2.0 alone.
///
/// CUDA driver contexts are thread-local, and the Runtime may run `start()` and `compute()` on
/// different threads, so `encode()`, `flush()` and teardown bind the context themselves rather
/// than relying on whatever `initialize()` left current. The decoder learned this the hard way.
class NvencBackend final : public VideoEncoderBackend {
 public:
  NvencBackend() = default;
  ~NvencBackend() override;

  NvencBackend(const NvencBackend&) = delete;
  NvencBackend& operator=(const NvencBackend&) = delete;
  NvencBackend(NvencBackend&&) = delete;
  NvencBackend& operator=(NvencBackend&&) = delete;

  [[nodiscard]] holoscan::expected<void, holoscan::Error> initialize(
      const EncoderConfig& config) override;

  [[nodiscard]] holoscan::expected<std::vector<EncodedPacket>, holoscan::Error> encode(
      const SourceFrame& frame) override;

  [[nodiscard]] holoscan::expected<std::vector<EncodedPacket>, holoscan::Error> flush() override;

  [[nodiscard]] const std::vector<std::uint8_t>& sequence_header() const noexcept override {
    return sequence_header_;
  }

  [[nodiscard]] std::string_view name() const noexcept override { return "NVENC"; }

 private:
  /// Submits one picture, or an end-of-stream marker when `frame` is null, and collects whatever
  /// the encoder completed. Both `encode()` and `flush()` route through here because NVENC's
  /// drain is an ordinary submission with the EOS flag set.
  [[nodiscard]] holoscan::expected<std::vector<EncodedPacket>, holoscan::Error> submit(
      const SourceFrame* frame);

  /// Releases the oldest in-flight input resource. Called once per collected output.
  void release_oldest_input();

  /// Releases every in-flight input resource, for drain and teardown.
  void release_all_inputs();

  /// Reads back one completed access unit into `packet_storage_`.
  [[nodiscard]] holoscan::expected<EncodedPacket, holoscan::Error> collect_output();

  void release();

  NvencFunctions* nvenc_ = nullptr;
  NV_ENCODE_API_FUNCTION_LIST api_{};
  void* encoder_ = nullptr;

  CUcontext context_ = nullptr;
  /// Recorded at initialize() so release() can drop the primary-context reference without
  /// needing a context to already be current on the calling thread.
  CUdevice device_ = 0;

  EncoderConfig config_{};

  /// Output bitstream buffer. One is enough: the operator copies each packet into a pooled
  /// tensor before the next submission, so no second buffer is ever in flight.
  void* bitstream_buffer_ = nullptr;

  /// Host copy of the most recent access unit. Reused across submissions, which is what the
  /// `EncodedPacket` lifetime note in the interface describes.
  std::vector<std::uint8_t> packet_storage_;

  /// Input resources the encoder may still be reading.
  ///
  /// A preset with lookahead returns NV_ENC_ERR_NEED_MORE_INPUT and keeps the frame, so a
  /// resource cannot be unregistered when its submission returns -- only when the output it
  /// produced comes back. Releasing eagerly leaves the driver reading a deregistered surface,
  /// which segfaults inside libnvidia-encode rather than reporting an error. Entries are
  /// released first-in-first-out, one per collected access unit.
  struct InFlightInput {
    NV_ENC_REGISTERED_PTR registered = nullptr;
    NV_ENC_INPUT_PTR mapped = nullptr;
  };
  std::deque<InFlightInput> in_flight_;

  /// SPS/PPS, or VPS/SPS/PPS, captured once at initialize().
  std::vector<std::uint8_t> sequence_header_;
};

}  // namespace holoscan::multimedia::detail
