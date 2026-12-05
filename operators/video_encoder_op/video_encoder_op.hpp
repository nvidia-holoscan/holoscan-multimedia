// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// clang-format off: IncludeBlocks: Regroup would sort <holoscan/...> in among the standard
// library headers, which is the order cpplint's build/include_order check rejects.
#include <cstdint>
#include <memory>

#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/port.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>
// clang-format on

namespace holoscan::multimedia {

namespace detail {
class VideoEncoderBackend;
}  // namespace detail

/// Compressed video formats the encoder can produce.
enum class EncoderCodec : std::uint8_t {
  kH264,
  kHEVC,
};

/// How the encoder trades bitrate against quality.
enum class RateControl : std::uint8_t {
  /// Constant quality, variable bitrate. The default.
  kConstantQuality,
  /// Target the configured average bitrate.
  kConstantBitrate,
};

/// @brief Hardware-accelerated video encoder.
///
/// Consumes device-resident frames as `holoscan::schema::ImageT` and emits compressed bitstream
/// packets.
///
/// ### Ports
///
/// | Port | Type | Description |
/// |---|---|---|
/// | `frame` (input) | `holoscan::schema::ImageT` | One frame in device memory, NV12. |
/// | `packets` (output) | `holoscan::Tensor` | One compressed access unit: rank-1 `uint8` host bytes. |
///
/// This is `VideoDecoderOp` inverted, and deliberately so: the port types are the same two in
/// the opposite order, so a decode-then-encode pipeline needs no adapter between them, and a
/// transcode is three operators with nothing in the middle.
///
/// ### Accepted input
///
/// Frames must be **8-bit NV12 in device memory**, carrying `plane_layouts` — exactly what
/// `VideoDecoderOp` emits for 8-bit streams and what a camera capture path produces. RGB input is
/// rejected rather than silently converted: a colour conversion is a full pass over the pixels
/// and a choice the pipeline should make explicitly, in an operator that does only that. P010 is
/// rejected as well, because the encode session is always an 8-bit one.
///
/// The planes must be the layout NVENC can read in place: the chroma plane directly after the
/// luma plane, with the same row stride. The luma plane may start at a nonzero offset. Any other
/// arrangement is refused with an error instead of being encoded as different pixels.
///
/// The operator waits for the frame's Tensor to be ready (its producer's CUDA work to finish)
/// before NVENC reads it, which blocks the encoding thread for that long.
///
/// The encoder registers the caller's device allocation with NVENC rather than copying it into
/// an encoder-owned surface, so a frame that came from the decoder is encoded where it already
/// lives.
///
/// ### Sizing
///
/// `width` and `height` are the exact encode dimensions, not maxima. NVENC resolves them into a
/// hardware configuration when the session opens, so unlike the decoder's declared maxima these
/// are fixed: a frame of a different size is an error rather than a reconfiguration. The output
/// port's pooled tensors are sized from `max_packet_bytes`.
///
/// ### Timing
///
/// The operator triggers on each arriving frame. Encoders buffer for rate control, so a frame
/// may complete zero packets or several; every completed packet is emitted. `stop()` drains the
/// encoder, so the frames still held when the stream ends are not lost.
///
/// @code
/// auto encoder = graph.make_operator<holoscan::multimedia::VideoEncoderOp>(
///     "encoder", holoscan::multimedia::EncoderCodec::kH264, 1920U, 1080U);
/// graph.add_flow(decoder->frame(), encoder->frame());
/// graph.add_flow(encoder->packets(), writer->packets());
/// @endcode
class VideoEncoderOp : public holoscan::Operator<> {
 public:
  /// @param codec   Bitstream codec to produce.
  /// @param width   Exact encode width in pixels. Must be non-zero.
  /// @param height  Exact encode height in pixels. Must be non-zero.
  VideoEncoderOp(EncoderCodec codec, std::uint32_t width, std::uint32_t height);

  VideoEncoderOp(const VideoEncoderOp&) = delete;
  VideoEncoderOp& operator=(const VideoEncoderOp&) = delete;
  VideoEncoderOp(VideoEncoderOp&&) = delete;
  VideoEncoderOp& operator=(VideoEncoderOp&&) = delete;
  ~VideoEncoderOp() override;

  void setup(holoscan::OperatorSpec& spec) override;
  [[nodiscard]] holoscan::Contract contract() const override;
  void start() override;
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override;
  void stop() override;

  /// One frame in device memory, NV12, carrying plane layouts.
  [[nodiscard]] const holoscan::Input<holoscan::schema::ImageT>& frame() const noexcept {
    return frame_;
  }
  [[nodiscard]] holoscan::Input<holoscan::schema::ImageT>& frame() noexcept { return frame_; }

  /// One compressed access unit, host-resident bytes.
  [[nodiscard]] const holoscan::Output<holoscan::Tensor>& packets() const noexcept {
    return packets_;
  }
  [[nodiscard]] holoscan::Output<holoscan::Tensor>& packets() noexcept { return packets_; }

  /// @return Codec the encoder was constructed for.
  [[nodiscard]] EncoderCodec codec() const noexcept { return codec_; }
  /// @return Configured encode width in pixels.
  [[nodiscard]] std::uint32_t width() const noexcept { return width_; }
  /// @return Configured encode height in pixels.
  [[nodiscard]] std::uint32_t height() const noexcept { return height_; }

  /// Sets the rate-control mode. Call before the graph compiles; ignored afterwards.
  void set_rate_control(RateControl mode, std::uint32_t bitrate_bps = 0) noexcept {
    rate_control_ = mode;
    bitrate_bps_ = bitrate_bps;
  }

  /// Sets the distance between IDR frames. Call before the graph compiles.
  void set_gop_length(std::uint32_t frames) noexcept { gop_length_ = frames; }

 private:
  holoscan::Input<holoscan::schema::ImageT> frame_;
  holoscan::Output<holoscan::Tensor> packets_;

  EncoderCodec codec_;
  std::uint32_t width_;
  std::uint32_t height_;
  RateControl rate_control_ = RateControl::kConstantQuality;
  std::uint32_t bitrate_bps_ = 0;
  std::uint32_t gop_length_ = 30;

  std::unique_ptr<detail::VideoEncoderBackend> backend_;
};

}  // namespace holoscan::multimedia
