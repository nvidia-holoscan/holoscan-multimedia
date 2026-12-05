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
class VideoDecoderBackend;
}  // namespace detail

/// Compressed video formats `VideoDecoderOp` can decode.
enum class VideoCodec : std::uint8_t {
  kH264,
  kHEVC,
};

/// @brief Hardware-accelerated video decoder.
///
/// Consumes compressed bitstream packets and emits decoded frames as device-resident
/// `holoscan::schema::ImageT`.
///
/// ### Ports
///
/// | Port | Type | Description |
/// |---|---|---|
/// | `packets` (input) | `holoscan::Tensor` | One compressed packet: rank-1 `uint8` host bytes. |
/// | `frame` (output) | `holoscan::schema::ImageT` | One decoded frame in device memory. |
///
/// The operator decodes; it does not demux. A packet source (an elementary-stream reader, a
/// container demuxer, a network receiver) supplies the input. Keeping those separate means a
/// pipeline pays for a demuxer only when it has a container to open, and the same decoder serves
/// a file, a capture card, and a network stream.
///
/// ### Emitted frames
///
/// Frames are emitted in the decoder's native format — `NV12`, or `P010` for 10-bit streams —
/// with `encoding`, `color_space`, `significant_bits`, and `plane_layouts` stamped from what the
/// bitstream declared. They are **not** converted to RGB.
///
/// That is a deliberate choice rather than a missing feature. Hardware decoders produce 4:2:0
/// chroma-subsampled surfaces; converting every frame to RGBA would triple the bytes, cost a
/// full pass over the pixels, and discard the color space — for a consumer that may well want
/// YUV anyway. `HolovizOp` accepts NV12 image layers directly and does the conversion on the GPU
/// as part of sampling, so the common display path needs no conversion at all. A consumer that
/// genuinely needs RGB can convert explicitly, and pays for it only then.
///
/// ### Sizing
///
/// `max_width` and `max_height` are declared maxima, not the decoded size. The output port's
/// pooled tensors are sized to them once at `setup()`, and every decoded frame may be any size
/// within them — the same idiom `HolovizOp`'s image layers use. A stream that resolves larger
/// than the declared maximum is a terminal error rather than a silent reallocation.
///
/// ### Timing
///
/// The operator triggers on each arriving packet. Decoders reorder, so a packet may complete
/// zero frames or several; the operator emits every frame a packet completes, in presentation
/// order.
///
/// @code
/// auto decoder = graph.make_operator<holoscan::multimedia::VideoDecoderOp>(
///     "decoder", holoscan::multimedia::VideoCodec::kH264, 1920U, 1080U);
/// graph.add_flow(reader->packets(), decoder->packets());
/// graph.add_flow(decoder->frame(), viz->image_layer_input(0));
/// @endcode
class VideoDecoderOp : public holoscan::Operator<> {
 public:
  /// @param codec      Bitstream codec to configure the decoder for.
  /// @param max_width  Declared maximum decoded width in pixels. Must be non-zero.
  /// @param max_height Declared maximum decoded height in pixels. Must be non-zero.
  VideoDecoderOp(VideoCodec codec, std::uint32_t max_width, std::uint32_t max_height);

  VideoDecoderOp(const VideoDecoderOp&) = delete;
  VideoDecoderOp& operator=(const VideoDecoderOp&) = delete;
  VideoDecoderOp(VideoDecoderOp&&) = delete;
  VideoDecoderOp& operator=(VideoDecoderOp&&) = delete;
  ~VideoDecoderOp() override;

  /// Compressed packet input. Port name: "packets".
  [[nodiscard]] const holoscan::Input<holoscan::Tensor>& packets() const noexcept {
    return packets_;
  }
  [[nodiscard]] holoscan::Input<holoscan::Tensor>& packets() noexcept { return packets_; }

  /// Decoded frame output. Port name: "frame".
  [[nodiscard]] const holoscan::Output<holoscan::schema::ImageT>& frame() const noexcept {
    return frame_;
  }
  [[nodiscard]] holoscan::Output<holoscan::schema::ImageT>& frame() noexcept { return frame_; }

  /// @return The codec this operator was constructed with.
  [[nodiscard]] VideoCodec codec() const noexcept { return codec_; }

  /// @return The declared maximum decoded width in pixels.
  [[nodiscard]] std::uint32_t max_width() const noexcept { return max_width_; }

  /// @return The declared maximum decoded height in pixels.
  [[nodiscard]] std::uint32_t max_height() const noexcept { return max_height_; }

  void setup(holoscan::OperatorSpec& spec) override;

  /// Trigger on each arriving packet.
  [[nodiscard]] holoscan::Contract contract() const override;

  /// Decode one packet and emit every frame it completes.
  ///
  /// The first call opens the hardware decode session on the CUDA device of the activation
  /// stream, which is where the Runtime places this operator's output. Placement is a
  /// deployment-time decision, so the device is read from it rather than configured on the
  /// operator; a decode engine that is missing on that device is reported from this call.
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override;

  /// Release the hardware decode session.
  void stop() override;

 private:
  VideoCodec codec_;
  std::uint32_t max_width_;
  std::uint32_t max_height_;

  holoscan::Input<holoscan::Tensor> packets_;
  holoscan::Output<holoscan::schema::ImageT> frame_;

  /// Open the decode session on `device`.
  [[nodiscard]] holoscan::expected<void, holoscan::Error> open_session(int device);

  /// Decode session, opened by the first compute() and alive until stop().
  std::unique_ptr<detail::VideoDecoderBackend> backend_;
  /// CUDA device the session decodes on; negative until the session is open.
  int device_ = -1;
};

}  // namespace holoscan::multimedia
