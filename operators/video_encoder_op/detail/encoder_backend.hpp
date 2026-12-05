// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// clang-format off: IncludeBlocks: Regroup would sort <holoscan/...> in among the standard
// library headers, which is the order cpplint's build/include_order check rejects.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

#include <holoscan/core/errors.hpp>
#include <holoscan/core/expected.hpp>
// clang-format on

/// @file
/// Internal video encoder backend interface.
///
/// Private to the module: not installed, not part of the operator's public API — the same
/// contract the decoder's `codec_backend.hpp` holds.
///
/// There is one backend and none planned for 5.x: Thor reaches NVENC through the Video Codec
/// SDK, the same API as x86 and SBSA. The interface earns its place as an API boundary rather
/// than as platform dispatch — it keeps the ffnvcodec and CUDA driver headers out of
/// `video_encoder_op.hpp`, which forward declares this class and holds it behind a pointer.
///
/// The interface mirrors the decoder's, inverted. The decoder takes compressed bytes and hands
/// back device-resident surfaces plus the metadata describing them; the encoder takes a
/// device-resident surface plus that same metadata and hands back compressed bytes. Keeping the
/// vocabulary identical in both directions is what makes an encode-decode round trip expressible
/// without a translation layer between them.

namespace holoscan::multimedia::detail {

/// Compressed video formats a backend may produce.
enum class EncoderCodec : std::uint8_t {
  kH264,
  kHEVC,
};

/// Sample layout of a surface handed to the encoder, mirroring `schema::ImageEncoding`.
///
/// Only 8-bit NV12 is supported. A 10-bit input needs a session configured for a 10-bit profile
/// and output, which this backend does not do, so it is refused rather than accepted and then
/// encoded with an 8-bit session.
enum class EncoderInputFormat : std::uint8_t {
  /// 8-bit 4:2:0, Y plane followed by an interleaved UV plane at half width and half height.
  kNV12,
};

/// How the backend should trade bitrate against quality.
enum class EncoderRateControl : std::uint8_t {
  /// Constant quality, variable bitrate. The default: it keeps quality predictable and lets the
  /// bitrate follow the content, which is what a recording path usually wants.
  kConstantQuality,
  /// Target the configured average bitrate.
  kConstantBitrate,
};

/// One plane of an input surface, relative to the surface base pointer. Identical in shape to
/// the decoder's `PlaneDescriptor`, so a decoded frame can be fed straight back in.
struct EncoderPlaneDescriptor {
  std::uint64_t offset_bytes = 0;      ///< Byte offset of the plane's first row from the base.
  std::uint32_t row_stride_bytes = 0;  ///< Byte distance between consecutive rows.
  std::uint64_t size_bytes = 0;        ///< Byte extent reserved for the plane, padding included.
};

/// A frame presented for encoding, in device memory and in the encoder's native input format.
///
/// @note `device_ptr` is owned by the caller and is only read during the `encode()` call that
/// receives it. The backend does not retain it.
struct SourceFrame {
  const void* device_ptr = nullptr;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  EncoderInputFormat format = EncoderInputFormat::kNV12;
  /// One entry per plane, in the order the format defines.
  std::vector<EncoderPlaneDescriptor> planes;
  /// Presentation timestamp, carried through to the emitted bitstream.
  std::int64_t timestamp = 0;
};

/// Settings fixed for the lifetime of an encode session.
///
/// These are session parameters rather than per-frame ones because NVENC resolves them into a
/// hardware configuration at session creation; changing one means a new session.
struct EncoderConfig {
  EncoderCodec codec = EncoderCodec::kH264;
  EncoderInputFormat input_format = EncoderInputFormat::kNV12;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  EncoderRateControl rate_control = EncoderRateControl::kConstantQuality;
  /// Average bitrate in bits per second. Read only under `kConstantBitrate`.
  std::uint32_t bitrate_bps = 0;
  /// Quality target under `kConstantQuality`, on NVENC's 0-51 scale where lower is better.
  std::uint8_t target_quality = 25;
  /// Distance between IDR frames. A smaller interval costs bitrate and buys seekability.
  std::uint32_t gop_length = 30;
  /// Frame rate numerator and denominator, written into the bitstream's timing information.
  std::uint32_t frame_rate_numerator = 30;
  std::uint32_t frame_rate_denominator = 1;
};

/// One compressed access unit produced by the encoder.
struct EncodedPacket {
  /// Host-resident compressed bytes. Owned by the backend and valid until the next `encode()`
  /// or `flush()` call, which may reuse the buffer, or until the backend is destroyed. The
  /// operator copies it into a pooled tensor before returning from `compute()`.
  const std::uint8_t* data = nullptr;
  std::size_t size_bytes = 0;
  /// Presentation timestamp carried from the source frame that produced this packet.
  std::int64_t timestamp = 0;
  /// True when this access unit begins with an IDR and can be decoded without prior frames.
  bool is_keyframe = false;
};

/// @brief Encodes device-resident frames into a compressed video bitstream.
///
/// Lifecycle mirrors the operator's and the decoder backend's: construct cheaply, acquire the
/// hardware session in `initialize()`, encode in `encode()`, drain in `flush()`, release in the
/// destructor. Implementations are not required to be thread-safe; the operator drives one
/// backend from one thread. Driver contexts are thread-local, so an implementation binds its own
/// rather than assuming the calling thread carries one.
class VideoEncoderBackend {
 public:
  VideoEncoderBackend() = default;
  virtual ~VideoEncoderBackend() = default;

  VideoEncoderBackend(const VideoEncoderBackend&) = delete;
  VideoEncoderBackend& operator=(const VideoEncoderBackend&) = delete;
  VideoEncoderBackend(VideoEncoderBackend&&) = delete;
  VideoEncoderBackend& operator=(VideoEncoderBackend&&) = delete;

  /// Acquires the hardware encode session.
  ///
  /// @return `kNotSupported` when this host has no usable encode engine, which a caller may
  /// treat as "skip" rather than "fail"; other codes indicate a real failure.
  [[nodiscard]] virtual holoscan::expected<void, holoscan::Error> initialize(
      const EncoderConfig& config) = 0;

  /// Submits one frame and returns whatever access units became complete.
  ///
  /// Encoders buffer for lookahead and B-frame reordering, so a submission may complete zero
  /// packets or several. An empty result is normal, not an error.
  [[nodiscard]] virtual holoscan::expected<std::vector<EncodedPacket>, holoscan::Error> encode(
      const SourceFrame& frame) = 0;

  /// Drains the frames the encoder is still holding. Call once, after the last `encode()`.
  [[nodiscard]] virtual holoscan::expected<std::vector<EncodedPacket>, holoscan::Error> flush() = 0;

  /// Codec-level headers (SPS/PPS for H.264, VPS/SPS/PPS for HEVC), valid after `initialize()`.
  ///
  /// Returned separately rather than only in-band so a caller writing a container can place them
  /// where the container wants them.
  [[nodiscard]] virtual const std::vector<std::uint8_t>& sequence_header() const noexcept = 0;

  /// Human-readable backend name, for diagnostics.
  [[nodiscard]] virtual std::string_view name() const noexcept = 0;
};

/// Creates the encoder backend for this build.
///
/// Always the NVENC backend. A factory rather than direct construction so that construction
/// failure is expressible and no caller names a concrete backend.
[[nodiscard]] holoscan::expected<std::unique_ptr<VideoEncoderBackend>, holoscan::Error>
make_video_encoder_backend();

}  // namespace holoscan::multimedia::detail
