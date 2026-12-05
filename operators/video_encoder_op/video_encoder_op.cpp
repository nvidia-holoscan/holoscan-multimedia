// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "video_encoder_op/video_encoder_op.hpp"

// clang-format off: IncludeBlocks: Regroup would sort <holoscan/...> in among the standard
// library headers, which is the order cpplint's build/include_order check rejects.
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include <holoscan/core/payload_options.hpp>
#include <holoscan/core/tensor_contract.hpp>
#include <holoscan/core/tensor_dtype.hpp>
#include <holoscan/core/tensor_output_loan.hpp>

#include "video_encoder_op/detail/encoder_backend.hpp"
// clang-format on

namespace holoscan::multimedia {
namespace {

constexpr DLDataType kPacketDtype = holoscan::dtype::kUInt8;

template <typename T>
[[nodiscard]] holoscan::unexpected<holoscan::Error> failure(holoscan::ErrorCode code, T&& message) {
  return holoscan::make_unexpected(holoscan::Error{code, std::forward<T>(message)});
}

[[nodiscard]] detail::EncoderCodec to_backend_codec(EncoderCodec codec) noexcept {
  return codec == EncoderCodec::kHEVC ? detail::EncoderCodec::kHEVC : detail::EncoderCodec::kH264;
}

[[nodiscard]] detail::EncoderRateControl to_backend_rate_control(RateControl mode) noexcept {
  return mode == RateControl::kConstantBitrate ? detail::EncoderRateControl::kConstantBitrate
                                               : detail::EncoderRateControl::kConstantQuality;
}

/// Maps the schema's encoding onto the backend's input format.
///
/// Only 8-bit NV12 is accepted. Anything else — RGB in particular — is refused rather than
/// converted, because a conversion is a full pass over the pixels and belongs in an operator the
/// pipeline chose to insert. P010 is refused too: the session is always opened as an 8-bit one,
/// so accepting 10-bit frames would encode them with the wrong configuration.
[[nodiscard]] holoscan::expected<detail::EncoderInputFormat, holoscan::Error> to_input_format(
    holoscan::schema::ImageEncoding encoding) {
  switch (encoding) {
    case holoscan::schema::ImageEncoding_NV12:
      return detail::EncoderInputFormat::kNV12;
    default:
      return failure(holoscan::ErrorCode::kInvalidArgument,
                     "VideoEncoderOp accepts NV12 frames only; received encoding " +
                         std::to_string(static_cast<int>(encoding)) +
                         ". Convert explicitly before encoding.");
  }
}

/// Worst-case bytes for one compressed access unit.
///
/// Two bounds, whichever is larger.
///
/// Half the luma plane plus a header allowance covers a constant-quality keyframe at a low QP,
/// and keeps the pooled packet tensors an order of magnitude smaller than the frames they came
/// from.
///
/// That bound alone is wrong under constant bitrate, where the caller names the rate and the
/// frame size follows from it rather than from the dimensions. At 100 Mbps and 30 fps the
/// average frame is already about 416 KiB, well past the dimension bound at 640x480, so a valid
/// access unit would reach the rejection path below. Size from the rate instead: the per-frame
/// average, times a factor for a keyframe that spends more than its share.
///
/// A packet that does not fit is a terminal error rather than a silent truncation.
/// Frames per second the operator configures the session with. Mirrors EncoderConfig's default
/// and feeds the constant-bitrate packet bound below.
constexpr std::uint32_t kFrameRate = 30U;

constexpr std::uint64_t kKeyframeBurstFactor = 4U;

[[nodiscard]] constexpr std::uint64_t max_packet_bytes(std::uint32_t width, std::uint32_t height,
                                                       std::uint32_t bitrate_bps,
                                                       std::uint32_t frame_rate) noexcept {
  const std::uint64_t by_dimensions = static_cast<std::uint64_t>(width) * height / 2U + 65536U;
  if (bitrate_bps == 0U || frame_rate == 0U) {
    return by_dimensions;
  }
  const std::uint64_t by_bitrate =
      (static_cast<std::uint64_t>(bitrate_bps) / 8U / frame_rate) * kKeyframeBurstFactor + 65536U;
  return by_dimensions > by_bitrate ? by_dimensions : by_bitrate;
}

}  // namespace

VideoEncoderOp::VideoEncoderOp(EncoderCodec codec, std::uint32_t width, std::uint32_t height)
    : codec_(codec), width_(width), height_(height) {}

VideoEncoderOp::~VideoEncoderOp() = default;

void VideoEncoderOp::setup(holoscan::OperatorSpec& spec) {
  if (width_ == 0U || height_ == 0U) {
    throw holoscan::RuntimeError(holoscan::ErrorCode::kInvalidArgument,
                                 "VideoEncoderOp width and height must be non-zero");
  }

  // NVENC registers a CUDA device pointer. Plane descriptors locate the pixels, so neither
  // a particular Tensor rank nor contiguous rows are required by the encoder.
  spec.input(frame_, "frame")
      .queue_depth(1U)
      .tensor_field(holoscan::schema::ImageTensorFields::data)
      .expects_tensor(holoscan::TensorInputSpec{
          .representation = {.memory_kind = holoscan::MemoryKind::kCudaDevice,
                             .dtype = holoscan::dtype::kUInt8}})
      .expects_field(holoscan::schema::ImageFields::encoding,
                     {holoscan::schema::ImageEncoding_NV12});

  spec.output(packets_, "packets")
      .produces_tensor(holoscan::TensorOutputSpec{
          .representation = {.memory_kind = holoscan::MemoryKind::kHost,
                             .dtype = kPacketDtype,
                             .rank = 1U},
          .bounds =
              holoscan::tensor_bounds(max_packet_bytes(width_, height_, bitrate_bps_, kFrameRate)),
          .storage = holoscan::TensorOutputStorage::kRuntimePool,
      });
}

holoscan::Contract VideoEncoderOp::contract() const {
  holoscan::Contract result;
  result.trigger(holoscan::OnEach{frame_});
  return result;
}

void VideoEncoderOp::start() {
  auto backend = detail::make_video_encoder_backend();
  if (!backend) {
    throw holoscan::RuntimeError(backend.error());
  }

  const detail::EncoderConfig config{
      .codec = to_backend_codec(codec_),
      .input_format = detail::EncoderInputFormat::kNV12,
      .width = width_,
      .height = height_,
      .rate_control = to_backend_rate_control(rate_control_),
      .bitrate_bps = bitrate_bps_,
      .gop_length = gop_length_,
  };
  auto initialized = (*backend)->initialize(config);
  if (!initialized) {
    throw holoscan::RuntimeError(initialized.error());
  }
  backend_ = std::move(*backend);
}

void VideoEncoderOp::stop() {
  // Drain before tearing down, so frames the encoder was still holding are not lost. Nothing can
  // be emitted from stop(), so the packets are discarded -- but draining still lets the backend
  // release its session cleanly rather than being destroyed mid-sequence.
  if (backend_) {
    static_cast<void>(backend_->flush());
  }
  backend_.reset();
}

holoscan::expected<void, holoscan::Error> VideoEncoderOp::compute(
    holoscan::ExecutionContext& context) {
  if (!backend_) {
    return failure(holoscan::ErrorCode::kNotReady, "VideoEncoderOp encode session is not open");
  }

  auto received = frame_.receive();
  if (!received) {
    return holoscan::make_unexpected(std::move(received).error());
  }

  const holoscan::schema::ImageT& image = received->data;
  auto format = to_input_format(image.encoding);
  if (!format) {
    return holoscan::make_unexpected(std::move(format).error());
  }
  if (image.plane_layouts.empty()) {
    return failure(holoscan::ErrorCode::kInvalidArgument,
                   "VideoEncoderOp received a frame with no plane layouts; a multi-planar "
                   "encoding cannot be located without them");
  }

  if (!image.data) {
    return failure(holoscan::ErrorCode::kInvalidArgument,
                   "VideoEncoderOp received an ImageT carrying no data Tensor");
  }
  const holoscan::Tensor& tensor = *image.data;
  const void* source = tensor.data();
  if (source == nullptr) {
    return failure(holoscan::ErrorCode::kInvalidArgument,
                   "VideoEncoderOp received a frame whose Tensor has no data pointer");
  }

  // The producer may still be writing this frame on its own stream. NVENC reads the allocation
  // from the host callback without using the activation stream, so nothing else orders its reads
  // after those writes, and a pointer to unfinished pixels would be encoded as if it were the
  // frame. Wait on the Tensor's readiness before handing the pointer over.
  if (auto ready = tensor.synchronize_for_host(); !ready) {
    return holoscan::make_unexpected(std::move(ready).error());
  }

  detail::SourceFrame source_frame{
      .device_ptr = source,
      .width = static_cast<std::uint32_t>(image.width),
      .height = static_cast<std::uint32_t>(image.height),
      .format = *format,
      .timestamp = received->metadata.capture_timestamp_ns,
  };
  source_frame.planes.reserve(image.plane_layouts.size());
  for (const auto& plane : image.plane_layouts) {
    source_frame.planes.push_back(detail::EncoderPlaneDescriptor{
        .offset_bytes = plane.offset_bytes(),
        .row_stride_bytes = static_cast<std::uint32_t>(plane.row_stride_bytes()),
        .size_bytes = plane.size_bytes(),
    });
  }

  // Receiving a typed Image already checks every plane against the Tensor's stride-aware
  // addressable span. Comparing against nbytes() here as well would be wrong: that is the logical
  // size, which is smaller than the span of a pitched Tensor with padding, and would refuse a
  // valid frame. The backend validates the two-plane geometry NVENC registration can express.

  auto encoded = backend_->encode(source_frame);
  if (!encoded) {
    return holoscan::make_unexpected(std::move(encoded).error());
  }

  const std::uint64_t packet_bound = max_packet_bytes(width_, height_, bitrate_bps_, kFrameRate);
  for (const detail::EncodedPacket& packet : *encoded) {
    if (packet.size_bytes > packet_bound) {
      return failure(holoscan::ErrorCode::kFailure,
                     "VideoEncoderOp produced a " + std::to_string(packet.size_bytes) +
                         "-byte packet, which exceeds the declared bound " +
                         std::to_string(packet_bound));
    }

    // The encoder buffers, so the packet leaving here may belong to a frame received several
    // compute() calls ago. Carry the source frame's capture time rather than this activation's,
    // which would attribute the packet to the wrong moment and break the timestamp chain
    // through a decode-then-encode path.
    const holoscan::EmitOptions options{
        .capture_time = holoscan::TimePoint{.timestamp_ns = packet.timestamp,
                                            .clock_id = received->metadata.source_clock_id}};

    const std::array<std::int64_t, 1> shape{static_cast<std::int64_t>(packet.size_bytes)};
    auto loan = packets_.allocate_tensor(
        holoscan::TensorLoanRequest{.shape = shape, .dtype = kPacketDtype});
    if (!loan) {
      return holoscan::make_unexpected(std::move(loan).error());
    }
    auto written = loan->write_host_and_commit([&](const holoscan::TensorOutputWriteGuard& guard)
                                                   -> holoscan::expected<void, holoscan::Error> {
      if (guard.byte_size() < packet.size_bytes) {
        return holoscan::make_unexpected(holoscan::Error{
            holoscan::ErrorCode::kFailure, "VideoEncoderOp packet loan is too small"});
      }
      std::memcpy(guard.data(), packet.data, packet.size_bytes);
      return {};
    });
    if (!written) {
      return holoscan::make_unexpected(std::move(written).error());
    }

    auto emitted = packets_.emit(std::move(*loan), options);
    if (!emitted) {
      return emitted;
    }
  }

  return {};
}

}  // namespace holoscan::multimedia
