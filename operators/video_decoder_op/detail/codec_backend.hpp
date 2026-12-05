// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// clang-format off: IncludeBlocks: Regroup would sort <holoscan/...> in among the standard
// library headers, which is the order cpplint's build/include_order check rejects.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <holoscan/core/errors.hpp>
#include <holoscan/core/expected.hpp>
// clang-format on

/// @file
/// Internal codec backend interface.
///
/// This header is private to the module: it is not installed and is not part of the operators'
/// public API. Adding a backend must not change any public header.
///
/// The interface deliberately speaks in *device-resident surfaces plus format metadata* rather
/// than in converted frames. A hardware decoder produces NV12 or P010 in device memory; handing
/// that back as-is, described rather than transformed, is what lets the operator stamp
/// `encoding`, `color_space`, and `plane_layouts` onto a `schema::ImageT` without a pass over the
/// pixels and without a host round trip. A backend that converted to RGBA here would throw away
/// the color space and impose a cost the consumer may not want to pay.

namespace holoscan::multimedia::detail {

/// Compressed video formats a backend may support.
enum class VideoCodec : std::uint8_t {
  kH264,
  kHEVC,
};

/// Sample layout of a decoded surface, mirroring the `schema::ImageEncoding` values the operator
/// stamps. Kept separate from the schema enum so the backend layer carries no schema dependency.
enum class SurfaceFormat : std::uint8_t {
  /// 8-bit 4:2:0, Y plane followed by an interleaved UV plane at half width and half height.
  kNV12,
  /// 10-bit 4:2:0 in the high bits of 16-bit words, laid out as NV12 is.
  kP010,
};

/// Color primaries and transfer function a backend reports for a decoded surface, mirroring
/// `schema::ColorSpace`.
enum class SurfaceColorSpace : std::uint8_t {
  kUnspecified,
  kRec601,
  kRec709,
  /// BT.2020 primaries with the BT.2020 transfer function.
  kRec2020,
  /// BT.2020 primaries with the BT.2100 perceptual quantizer transfer function.
  kRec2020Pq,
  /// BT.2020 primaries with the BT.2100 hybrid log-gamma transfer function.
  kRec2020Hlg,
};

/// Where one plane of a decoded surface lives, relative to the surface base pointer.
struct PlaneDescriptor {
  std::uint64_t offset_bytes = 0;      ///< Byte offset of the plane's first row from the base.
  std::uint32_t row_stride_bytes = 0;  ///< Byte distance between consecutive rows.
  std::uint64_t size_bytes = 0;        ///< Byte extent reserved for the plane, padding included.
};

/// A decoded frame, still in device memory and still in the decoder's native format.
///
/// @note `device_ptr` is owned by the backend. Every surface returned by one `decode()` call
/// has its own buffer and they are all valid together, which is what lets a caller iterate a
/// multi-frame batch. They stay valid until the next `decode()` call, which may reuse the
/// buffers, or until the backend is destroyed. The operator copies each surface into a pooled
/// tensor before returning from `compute()`; it never retains this pointer.
struct DecodedSurface {
  const void* device_ptr = nullptr;
  std::uint32_t width = 0;   ///< Visible width in pixels.
  std::uint32_t height = 0;  ///< Visible height in pixels.
  SurfaceFormat format = SurfaceFormat::kNV12;
  SurfaceColorSpace color_space = SurfaceColorSpace::kUnspecified;
  /// Bits of real precision per component, 0 when it equals the container width.
  std::uint8_t significant_bits = 0;
  /// One entry per plane, in the order the format defines.
  std::vector<PlaneDescriptor> planes;
  /// Total addressable byte extent of the surface, used to bound the operator's copy.
  std::uint64_t size_bytes = 0;
  /// Presentation timestamp as reported by the bitstream, in the stream's own time base.
  std::int64_t timestamp = 0;
};

/// Stream properties a backend discovers from the bitstream once the first frames are parsed.
struct StreamInfo {
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  SurfaceFormat format = SurfaceFormat::kNV12;
  SurfaceColorSpace color_space = SurfaceColorSpace::kUnspecified;
  std::uint8_t significant_bits = 0;
};

/// @brief Decodes a compressed video bitstream into device-resident surfaces.
///
/// Lifecycle mirrors the operator's: construct cheaply, acquire the hardware session in
/// `initialize()`, decode in `decode()`, release in the destructor. Implementations are not
/// required to be thread-safe; the operator drives one backend from one thread.
class VideoDecoderBackend {
 public:
  VideoDecoderBackend() = default;
  virtual ~VideoDecoderBackend() = default;

  VideoDecoderBackend(const VideoDecoderBackend&) = delete;
  VideoDecoderBackend& operator=(const VideoDecoderBackend&) = delete;
  VideoDecoderBackend(VideoDecoderBackend&&) = delete;
  VideoDecoderBackend& operator=(VideoDecoderBackend&&) = delete;

  /// @brief Acquire the hardware decode session.
  /// @param codec Bitstream codec to configure the parser and decoder for.
  /// @param device_ordinal CUDA device to decode on. The caller resolves it from where the
  ///        decoded frames are placed; the backend never picks a device of its own, because a
  ///        decode device that differs from the output device is a misconfiguration to report,
  ///        not something to bridge with a cross-device copy.
  /// @return `kInvalidArgument` if `device_ordinal` does not name a visible device. Otherwise an
  ///         error if no decode engine is available or the codec is unsupported on this device.
  ///         Callers surface this rather than falling back silently: a pipeline that asked for
  ///         hardware decode and quietly got something else is a performance bug that is hard to
  ///         see. The calling thread's current CUDA context is the same on return as on entry,
  ///         whether or not initialization succeeded.
  [[nodiscard]] virtual holoscan::expected<void, holoscan::Error> initialize(
      VideoCodec codec, int device_ordinal) = 0;

  /// @brief Submit one compressed packet and collect whatever frames it completes.
  ///
  /// A decoder reorders, so the mapping from packets to frames is not one to one: a packet may
  /// complete zero frames or several. Returning a batch rather than a single frame keeps that
  /// fact in the interface instead of hiding it behind an internal queue the caller cannot see.
  ///
  /// @param data Packet bytes. May be host memory; the backend copies what it needs.
  /// @param size Packet length in bytes. Zero signals end of stream and flushes the decoder.
  /// @param timestamp Presentation timestamp carried through to the decoded surfaces.
  /// @return Surfaces completed by this packet, in presentation order. Each is valid only until
  ///         the next `decode()` call.
  [[nodiscard]] virtual holoscan::expected<std::vector<DecodedSurface>, holoscan::Error> decode(
      const std::uint8_t* data, std::size_t size, std::int64_t timestamp) = 0;

  /// @brief Stream properties, valid once at least one packet has been decoded.
  [[nodiscard]] virtual const StreamInfo& stream_info() const noexcept = 0;

  /// @brief Human-readable backend name, for diagnostics.
  [[nodiscard]] virtual std::string name() const = 0;
};

/// @brief Construct the decode backend for this platform.
///
/// Today this always yields the NVDEC backend. It is a factory rather than a direct
/// construction so that a platform backend can be selected here, in one place, rather than at
/// every call site.
[[nodiscard]] holoscan::expected<std::unique_ptr<VideoDecoderBackend>, holoscan::Error>
make_video_decoder_backend();

/// @brief Construct the platform's own backend, ignoring any factory set for testing.
[[nodiscard]] holoscan::expected<std::unique_ptr<VideoDecoderBackend>, holoscan::Error>
make_platform_video_decoder_backend();

/// @brief Produces the backend `make_video_decoder_backend()` returns.
using VideoDecoderBackendFactory =
    std::function<holoscan::expected<std::unique_ptr<VideoDecoderBackend>, holoscan::Error>()>;

/// @brief Test seam: replace the factory and return the one it displaces.
///
/// The session lifecycle that `VideoDecoderOp` owns, when it opens, whether a failed open can be
/// retried and which device it opens on, is only observable through the backend it creates.
/// Passing an empty function restores the platform default. Not for production use; set it
/// before a run starts, because the operator reads it when it opens its session.
VideoDecoderBackendFactory exchange_video_decoder_backend_factory(
    VideoDecoderBackendFactory factory);

}  // namespace holoscan::multimedia::detail
