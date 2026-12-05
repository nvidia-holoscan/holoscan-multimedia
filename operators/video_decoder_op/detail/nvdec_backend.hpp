// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// clang-format off: IncludeBlocks: Regroup would sort <holoscan/...> in among the standard
// library headers, which is the order cpplint's build/include_order check rejects.
#include <cuda.h>
#include <ffnvcodec/dynlink_loader.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "video_decoder_op/detail/codec_backend.hpp"
#include "video_decoder_op/detail/sequence_format.hpp"
// clang-format on

namespace holoscan::multimedia::detail {

/// @brief NVDEC decode backend, driven through the cuvid parser and decoder.
///
/// The cuvid entry points are resolved at run time from the installed driver's `libnvcuvid`
/// (see cmake/VideoCodecDependency.cmake for why the module carries no link-time dependency on
/// it), so a build produced on a machine without the codec libraries still runs anywhere a
/// driver provides them — and fails with a clear message where one does not.
///
/// ### Callback flow
///
/// cuvid drives decoding through three callbacks the parser invokes from inside
/// `cuvidParseVideoData`:
///
/// - *sequence*: the parser has read a sequence header and reports the stream's geometry and
///   chroma format. The decoder is created (or reconfigured) here, because this is the first
///   point at which its dimensions are known.
/// - *decode*: a picture is ready to be submitted to the hardware.
/// - *display*: a picture is ready to be shown, in presentation order rather than decode order.
///   Surfaces are mapped and copied out here.
///
/// All three run on the calling thread, synchronously inside `decode()`, so the backend needs no
/// internal locking and the surfaces it collects are complete by the time `decode()` returns.
///
/// That calling thread is not necessarily the one that ran `initialize()`. CUDA driver contexts
/// are thread-local, so `decode()` and `release()` bind the context themselves rather than
/// assuming the Runtime kept them on one thread.
class NvdecBackend final : public VideoDecoderBackend {
 public:
  NvdecBackend() = default;
  ~NvdecBackend() override;

  [[nodiscard]] holoscan::expected<void, holoscan::Error> initialize(VideoCodec codec,
                                                                     int device_ordinal) override;

  [[nodiscard]] holoscan::expected<std::vector<DecodedSurface>, holoscan::Error> decode(
      const std::uint8_t* data, std::size_t size, std::int64_t timestamp) override;

  [[nodiscard]] const StreamInfo& stream_info() const noexcept override { return stream_info_; }

  [[nodiscard]] std::string name() const override { return "NVDEC"; }

 private:
  // cuvid parser callbacks. Static thunks that forward to the instance in `user_data`, which is
  // the shape cuvid's C API requires.
  static int CUDAAPI handle_sequence(void* user_data, CUVIDEOFORMAT* format);
  static int CUDAAPI handle_decode(void* user_data, CUVIDPICPARAMS* pic_params);
  static int CUDAAPI handle_display(void* user_data, CUVIDPARSERDISPINFO* disp_info);

  int on_sequence(CUVIDEOFORMAT* format);
  int on_decode(CUVIDPICPARAMS* pic_params);
  int on_display(CUVIDPARSERDISPINFO* disp_info);

  void release();

  CuvidFunctions* cuvid_ = nullptr;
  CUcontext context_ = nullptr;
  // Recorded at initialize() so release() can drop the primary-context reference without
  // needing a context to already be current on the calling thread.
  CUdevice device_ = 0;
  /// The sequence the live decoder was built for, so a repeated but unchanged sequence header can
  /// be recognised and ignored. It holds every field creation reads; see SequenceFormat.
  SequenceFormat active_format_{};
  CUvideoctxlock ctx_lock_ = nullptr;
  CUvideoparser parser_ = nullptr;
  CUvideodecoder decoder_ = nullptr;

  cudaVideoCodec cuvid_codec_ = cudaVideoCodec_H264;
  cudaVideoSurfaceFormat surface_format_ = cudaVideoSurfaceFormat_NV12;
  unsigned int decode_surfaces_ = 0U;

  StreamInfo stream_info_{};

  /// A device buffer owned by this backend, holding one decoded frame.
  struct FrameBuffer {
    CUdeviceptr ptr = 0;
    std::size_t bytes = 0;
  };

  /// Device buffers the mapped surfaces are copied into, **one per surface in the current
  /// batch**.
  ///
  /// A single shared buffer would be wrong here: one `cuvidParseVideoData` call can complete
  /// several pictures, and every `DecodedSurface` it produces would then point at the same
  /// memory — so the caller would see the last decoded frame repeated N times instead of N
  /// distinct frames. The buffers are retained and reused across calls, so steady-state decoding
  /// does not allocate.
  std::vector<FrameBuffer> frame_buffers_;

  /// Surfaces completed by the packet currently being decoded.
  std::vector<DecodedSurface> pending_;
  /// Error captured inside a callback, surfaced once `cuvidParseVideoData` returns.
  std::string callback_error_;
  /// Error code for `callback_error_`. kNotSupported only where the hardware answered that it
  /// cannot decode this stream, so a caller can tell "no capability" from "something broke".
  holoscan::ErrorCode callback_error_code_ = holoscan::ErrorCode::kFailure;
  /// Timestamp assigned to surfaces produced by the packet currently being decoded.
  std::int64_t current_timestamp_ = 0;
};

}  // namespace holoscan::multimedia::detail
