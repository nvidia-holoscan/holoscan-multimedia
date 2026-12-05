// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "video_decoder_op/video_decoder_op.hpp"

// clang-format off: IncludeBlocks: Regroup would sort <holoscan/...> in among the standard
// library headers, which is the order cpplint's build/include_order check rejects.
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <holoscan/core/payload_options.hpp>
#include <holoscan/core/tensor_contract.hpp>
#include <holoscan/core/tensor_dtype.hpp>
#include <holoscan/core/tensor_output_loan.hpp>

#include "video_decoder_op/detail/codec_backend.hpp"
#include "video_decoder_op/detail/frame_layout.hpp"
#include "video_decoder_op/detail/surface_validation.hpp"
// clang-format on

namespace holoscan::multimedia {
namespace {

/// Compressed packets arrive as a flat byte buffer.
constexpr DLDataType kPacketDtype = holoscan::dtype::kUInt8;
/// Decoded surfaces are handed on as an opaque byte backing that `plane_layouts` carves up.
constexpr DLDataType kSurfaceDtype = holoscan::dtype::kUInt8;

[[nodiscard]] holoscan::unexpected<holoscan::Error> failure(holoscan::ErrorCode code,
                                                            std::string message) {
  return holoscan::make_unexpected(holoscan::Error{code, std::move(message)});
}

[[nodiscard]] detail::VideoCodec to_backend_codec(VideoCodec codec) noexcept {
  return codec == VideoCodec::kHEVC ? detail::VideoCodec::kHEVC : detail::VideoCodec::kH264;
}

[[nodiscard]] holoscan::schema::ImageEncoding to_schema_encoding(
    detail::SurfaceFormat format) noexcept {
  switch (format) {
    case detail::SurfaceFormat::kP010:
      return holoscan::schema::ImageEncoding_P010;
    case detail::SurfaceFormat::kNV12:
    default:
      return holoscan::schema::ImageEncoding_NV12;
  }
}

[[nodiscard]] holoscan::schema::ColorSpace to_schema_color_space(
    detail::SurfaceColorSpace color_space) noexcept {
  switch (color_space) {
    case detail::SurfaceColorSpace::kRec601:
      return holoscan::schema::ColorSpace_REC601;
    case detail::SurfaceColorSpace::kRec709:
      return holoscan::schema::ColorSpace_REC709;
    case detail::SurfaceColorSpace::kRec2020:
      return holoscan::schema::ColorSpace_REC2020;
    case detail::SurfaceColorSpace::kRec2020Pq:
      return holoscan::schema::ColorSpace_REC2020_PQ;
    case detail::SurfaceColorSpace::kRec2020Hlg:
      return holoscan::schema::ColorSpace_REC2020_HLG;
    case detail::SurfaceColorSpace::kUnspecified:
    default:
      return holoscan::schema::ColorSpace_UNSPECIFIED;
  }
}

/// Most frames one packet can complete.
///
/// A decoder holds frames back for reordering, and the end-of-stream flush releases everything it
/// still holds at once, so one activation can publish several frames. The decoded picture buffer
/// is at most 16 frames for both H.264 and HEVC, which bounds the burst. The output declares this
/// so the runtime provisions enough pool slots; left at its default of one, a stream with
/// B-frames fails with the pool exhausted after a handful of frames.
constexpr std::uint32_t kMaxFramesPerPacket = 16U;

/// Worst-case bytes for one decoded frame at the declared maxima, or empty if that does not fit.
///
/// Sized for P010 4:2:0 at the module's row alignment, so the pool is large enough for either
/// surface format the backend can produce. The row stride is chosen by the module rather than
/// inherited from the decoder, which is what makes this a bound and not an estimate: every frame
/// at or below the declared maxima needs no more than this.
[[nodiscard]] std::optional<std::uint64_t> max_frame_bytes(std::uint32_t max_width,
                                                           std::uint32_t max_height) noexcept {
  const auto layout = detail::frame_layout(max_width, max_height, 2U);
  if (!layout) {
    return std::nullopt;
  }
  return layout->total_bytes;
}

}  // namespace

VideoDecoderOp::VideoDecoderOp(VideoCodec codec, std::uint32_t max_width, std::uint32_t max_height)
    : codec_(codec), max_width_(max_width), max_height_(max_height) {}

VideoDecoderOp::~VideoDecoderOp() = default;

void VideoDecoderOp::setup(holoscan::OperatorSpec& spec) {
  if (max_width_ == 0U || max_height_ == 0U) {
    throw holoscan::RuntimeError(holoscan::ErrorCode::kInvalidArgument,
                                 "VideoDecoderOp max_width and max_height must be non-zero");
  }

  const std::optional<std::uint64_t> frame_bound = max_frame_bytes(max_width_, max_height_);
  if (!frame_bound) {
    throw holoscan::RuntimeError(holoscan::ErrorCode::kInvalidArgument,
                                 "VideoDecoderOp max_width and max_height are too large: a frame "
                                 "of that size does not fit in 64 bits");
  }

  spec.input(packets_, "packets")
      .queue_depth(1U)
      .expects_tensor(holoscan::TensorInputSpec{
          // compute() hands data() and nbytes() to the parser as one packed byte range, so a
          // strided view must be refused at connection time rather than decoded as garbage.
          .representation = {.memory_kind = holoscan::MemoryKind::kHost,
                             .dtype = kPacketDtype,
                             .rank = 1U,
                             .strides = holoscan::TensorStridePolicy::kContiguousOnly},
      });

  // The burst bound belongs to the output as a whole, so it is declared before the field is.
  // A decoder holds frames back for reordering, so one packet can complete several frames.
  auto& output = spec.output(frame_, "frame");
  output.max_emits_per_compute(kMaxFramesPerPacket);
  output
      // The tensor lives in ImageT's `data` field, so the port declares that field rather than a
      // whole-payload schema option. Its byte bound uses the immutable constructor dimensions.
      .tensor_field(holoscan::schema::ImageTensorFields::data)
      .produces_tensor(
          holoscan::TensorOutputSpec{
              .representation = {.memory_kind = holoscan::MemoryKind::kCudaDevice,
                                 .dtype = kSurfaceDtype,
                                 .rank = 1U},
              .bounds = holoscan::tensor_bounds(*frame_bound),
              .storage = holoscan::TensorOutputStorage::kRuntimePool,
          })
      .produces_field(holoscan::schema::ImageFields::encoding,
                      {holoscan::schema::ImageEncoding_NV12, holoscan::schema::ImageEncoding_P010})
      .produces_field(
          holoscan::schema::ImageFields::color_space,
          {holoscan::schema::ColorSpace_UNSPECIFIED, holoscan::schema::ColorSpace_REC601,
           holoscan::schema::ColorSpace_REC709, holoscan::schema::ColorSpace_REC2020,
           holoscan::schema::ColorSpace_REC2020_PQ, holoscan::schema::ColorSpace_REC2020_HLG})
      .produces_field(holoscan::schema::ImageFields::color_range,
                      {holoscan::schema::ColorRange_UNSPECIFIED})
      .produces_field(holoscan::schema::ImageFields::chroma_location,
                      {holoscan::schema::ChromaLocation_UNSPECIFIED});
}

holoscan::Contract VideoDecoderOp::contract() const {
  holoscan::Contract result;
  result.trigger(holoscan::OnEach{packets_});
  return result;
}

holoscan::expected<void, holoscan::Error> VideoDecoderOp::open_session(int device) {
  auto backend = detail::make_video_decoder_backend();
  if (!backend) {
    return holoscan::make_unexpected(std::move(backend).error());
  }
  auto initialized = (*backend)->initialize(to_backend_codec(codec_), device);
  if (!initialized) {
    return initialized;
  }
  backend_ = std::move(*backend);
  device_ = device;
  return {};
}

void VideoDecoderOp::stop() {
  backend_.reset();
  device_ = -1;
}

holoscan::expected<void, holoscan::Error> VideoDecoderOp::compute(
    holoscan::ExecutionContext& context) {
  const cudaStream_t stream = context.cuda_stream().get();
  if (stream == nullptr) {
    return failure(holoscan::ErrorCode::kNotSupported,
                   "VideoDecoderOp requires a runtime CUDA stream");
  }
  if (!backend_) {
    int device = -1;
    if (const cudaError_t status = cudaStreamGetDevice(stream, &device); status != cudaSuccess) {
      return failure(
          holoscan::ErrorCode::kFailure,
          std::string("VideoDecoderOp could not resolve the device of its CUDA stream: ") +
              cudaGetErrorString(status));
    }
    if (auto opened = open_session(device); !opened) {
      return opened;
    }
  }

  auto packet = packets_.receive_data();
  if (!packet) {
    return holoscan::make_unexpected(std::move(packet).error());
  }
  const auto* bytes = static_cast<const std::uint8_t*>(packet->data());
  const auto size = static_cast<std::size_t>(packet->nbytes());
  if (bytes == nullptr && size != 0U) {
    return failure(holoscan::ErrorCode::kInvalidArgument,
                   "VideoDecoderOp received a packet with no accessible data");
  }

  auto surfaces = backend_->decode(bytes, size, context.activation_time().timestamp_ns);
  if (!surfaces) {
    return holoscan::make_unexpected(std::move(surfaces).error());
  }

  // The output was declared with a burst bound, and exceeding it would fail partway through
  // emitting. Refuse up front with the reason.
  if (surfaces->size() > kMaxFramesPerPacket) {
    return failure(holoscan::ErrorCode::kResourceExhausted,
                   "VideoDecoderOp: one packet completed " + std::to_string(surfaces->size()) +
                       " frames, more than the " + std::to_string(kMaxFramesPerPacket) +
                       " the output is provisioned for");
  }

  // Validate the complete burst before the first copy or publication. A later invalid surface
  // must not leave an earlier frame from the same packet visible to consumers.
  for (const detail::DecodedSurface& surface : *surfaces) {
    // A stream that resolves beyond the declared maxima cannot be served from a pool sized at
    // setup(). Fail rather than silently emit a truncated frame.
    if (surface.width > max_width_ || surface.height > max_height_) {
      return failure(holoscan::ErrorCode::kInvalidArgument,
                     "VideoDecoderOp decoded a " + std::to_string(surface.width) + "x" +
                         std::to_string(surface.height) +
                         " frame, which exceeds the declared maximum " +
                         std::to_string(max_width_) + "x" + std::to_string(max_height_));
    }

    if (const auto error = detail::decoded_surface_error(surface)) {
      return failure(holoscan::ErrorCode::kInvalidArgument, std::string(*error));
    }
  }

  const holoscan::EmitOptions options{.capture_time = context.activation_time()};
  for (const detail::DecodedSurface& surface : *surfaces) {
    const std::array<std::int64_t, 1> shape{static_cast<std::int64_t>(surface.size_bytes)};
    auto loan =
        frame_.allocate_tensor(holoscan::TensorLoanRequest{.shape = shape, .dtype = kSurfaceDtype});
    if (!loan) {
      return holoscan::make_unexpected(std::move(loan).error());
    }
    // The surface is device memory on the decode device. If the output pool was placed elsewhere
    // the copy below would silently cross devices, so refuse instead of bridging it.
    if (const holoscan::DeviceId placed = loan->device_id(); placed.value != device_) {
      return failure(holoscan::ErrorCode::kInvalidArgument,
                     "VideoDecoderOp decodes on CUDA device " + std::to_string(device_) +
                         " but its output is placed on device " + std::to_string(placed.value) +
                         "; place the decoder and its output on the same device");
    }
    auto writer = loan->write(context.cuda_stream());
    if (!writer) {
      return holoscan::make_unexpected(std::move(writer).error());
    }
    // Device-to-device on the activation stream: the surface never leaves the GPU.
    const cudaError_t copied = cudaMemcpyAsync(
        writer->data(), surface.device_ptr, surface.size_bytes, cudaMemcpyDeviceToDevice, stream);
    if (copied != cudaSuccess) {
      return failure(holoscan::ErrorCode::kFailure,
                     std::string("VideoDecoderOp failed to copy the decoded surface: ") +
                         cudaGetErrorString(copied));
    }
    auto committed = std::move(*writer).commit();
    if (!committed) {
      return holoscan::make_unexpected(std::move(committed).error());
    }

    // emit_tensor() takes the pixels from the loan, so only the semantic fields are set here.
    holoscan::schema::ImageT descriptor{};
    descriptor.height = static_cast<std::int32_t>(surface.height);
    descriptor.width = static_cast<std::int32_t>(surface.width);
    descriptor.encoding = to_schema_encoding(surface.format);
    descriptor.color_space = to_schema_color_space(surface.color_space);
    descriptor.significant_bits = surface.significant_bits;
    // NV12 and P010 are multi-planar, so the schema requires one entry per plane: a single
    // Tensor has one base address and one stride set, which cannot locate two planes on its own.
    descriptor.plane_layouts.reserve(surface.planes.size());
    for (const detail::PlaneDescriptor& plane : surface.planes) {
      descriptor.plane_layouts.emplace_back(plane.offset_bytes, plane.row_stride_bytes,
                                            plane.size_bytes);
    }

    auto emitted = frame_.emit_tensor(std::move(*loan), descriptor, options);
    if (!emitted) {
      return emitted;
    }
  }

  // The copies above read from backend-owned buffers that the next decode() overwrites, and it
  // overwrites them with a cuMemcpyDtoD on the legacy default stream. Holoscan streams are
  // non-blocking, so the legacy stream does not serialize against them and nothing else here
  // orders the two. Without this wait the backend can rewrite a surface while the copy out of it
  // is still in flight, which shows up as an occasional torn or duplicated frame rather than an
  // error. Draining here is what makes the backend's "valid until the next decode()" contract
  // true. A zero-copy path that decodes straight into the loan would remove the need for it.
  if (const cudaError_t synced = cudaStreamSynchronize(stream); synced != cudaSuccess) {
    return failure(holoscan::ErrorCode::kFailure,
                   std::string("VideoDecoderOp failed to drain the decode stream: ") +
                       cudaGetErrorString(synced));
  }
  return {};
}

}  // namespace holoscan::multimedia
