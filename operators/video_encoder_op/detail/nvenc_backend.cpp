// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "video_encoder_op/detail/nvenc_backend.hpp"

// clang-format off: IncludeBlocks: Regroup would sort <holoscan/...> in among the standard
// library headers, which is the order cpplint's build/include_order check rejects.
#include <cuda.h>
#include <ffnvcodec/dynlink_loader.h>

#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>
// clang-format on

namespace holoscan::multimedia::detail {
namespace {

template <typename T>
[[nodiscard]] holoscan::unexpected<holoscan::Error> failure(holoscan::ErrorCode code,
                                                            T&& message) {
  return holoscan::make_unexpected(holoscan::Error{code, std::forward<T>(message)});
}

[[nodiscard]] std::string describe(CUresult result) {
  const char* name = nullptr;
  cuGetErrorName(result, &name);
  return name != nullptr ? std::string{name} : std::to_string(static_cast<int>(result));
}

[[nodiscard]] std::string describe(NVENCSTATUS status) {
  // NVENC has no string-conversion entry point, so the numeric code plus the few that callers
  // actually act on is the most useful thing to report.
  switch (status) {
    case NV_ENC_SUCCESS:
      return "NV_ENC_SUCCESS";
    case NV_ENC_ERR_NO_ENCODE_DEVICE:
      return "NV_ENC_ERR_NO_ENCODE_DEVICE";
    case NV_ENC_ERR_UNSUPPORTED_DEVICE:
      return "NV_ENC_ERR_UNSUPPORTED_DEVICE";
    case NV_ENC_ERR_UNSUPPORTED_PARAM:
      return "NV_ENC_ERR_UNSUPPORTED_PARAM";
    case NV_ENC_ERR_OUT_OF_MEMORY:
      return "NV_ENC_ERR_OUT_OF_MEMORY";
    case NV_ENC_ERR_INVALID_VERSION:
      return "NV_ENC_ERR_INVALID_VERSION";
    case NV_ENC_ERR_NEED_MORE_INPUT:
      return "NV_ENC_ERR_NEED_MORE_INPUT";
    case NV_ENC_ERR_INVALID_DEVICE:
      return "NV_ENC_ERR_INVALID_DEVICE";
    case NV_ENC_ERR_INVALID_PTR:
      return "NV_ENC_ERR_INVALID_PTR";
    case NV_ENC_ERR_RESOURCE_REGISTER_FAILED:
      return "NV_ENC_ERR_RESOURCE_REGISTER_FAILED";
    case NV_ENC_ERR_RESOURCE_NOT_REGISTERED:
      return "NV_ENC_ERR_RESOURCE_NOT_REGISTERED";
    case NV_ENC_ERR_RESOURCE_NOT_MAPPED:
      return "NV_ENC_ERR_RESOURCE_NOT_MAPPED";
    default:
      return "NVENCSTATUS " + std::to_string(static_cast<int>(status));
  }
}

/// Makes a CUDA context current for the duration of a scope.
///
/// Driver contexts are thread-local and the Runtime may move the operator between threads, so
/// every entry point that touches the driver or an NVENC session establishes it rather than
/// assuming one is current.
class ScopedContext {
 public:
  explicit ScopedContext(CUcontext context)
      : pushed_(context != nullptr && cuCtxPushCurrent(context) == CUDA_SUCCESS) {}

  ~ScopedContext() {
    if (pushed_) {
      CUcontext popped = nullptr;
      static_cast<void>(cuCtxPopCurrent(&popped));
    }
  }

  ScopedContext(const ScopedContext&) = delete;
  ScopedContext& operator=(const ScopedContext&) = delete;
  ScopedContext(ScopedContext&&) = delete;
  ScopedContext& operator=(ScopedContext&&) = delete;

  [[nodiscard]] bool ok() const noexcept { return pushed_; }

 private:
  bool pushed_;
};

[[nodiscard]] GUID codec_guid(EncoderCodec codec) {
  return codec == EncoderCodec::kHEVC ? NV_ENC_CODEC_HEVC_GUID : NV_ENC_CODEC_H264_GUID;
}

/// Where NVENC should read a frame: the base of the luma plane and the pitch that applies to
/// both planes.
struct RegisteredLayout {
  const void* base = nullptr;
  std::uint32_t pitch = 0;
};

/// Checks that a frame's plane descriptors describe the one geometry zero-copy registration can
/// express, and returns where to register it.
///
/// NVENC is given a single base pointer and a single pitch for an NV12 resource, and finds the
/// interleaved UV plane itself, directly after `pitch * height` bytes of luma. A frame whose
/// luma starts at an offset can still be registered by moving the base. One whose UV plane is
/// elsewhere, or has a different pitch, would be read as other pixels entirely, and ignoring
/// that would encode the wrong image without any error, so it is refused here instead.
[[nodiscard]] holoscan::expected<RegisteredLayout, holoscan::Error> registered_layout(
    const SourceFrame& frame) {
  if (frame.planes.size() != 2U) {
    return failure(holoscan::ErrorCode::kInvalidArgument,
                   "NVENC: an NV12 frame needs exactly two plane layouts (luma and chroma) but " +
                       std::to_string(frame.planes.size()) + " were given");
  }
  const EncoderPlaneDescriptor& luma = frame.planes[0];
  const EncoderPlaneDescriptor& chroma = frame.planes[1];

  if (luma.row_stride_bytes < frame.width) {
    return failure(holoscan::ErrorCode::kInvalidArgument,
                   "NVENC: the luma row stride of " + std::to_string(luma.row_stride_bytes) +
                       " bytes is smaller than the frame width of " + std::to_string(frame.width));
  }
  if (chroma.row_stride_bytes != luma.row_stride_bytes) {
    return failure(holoscan::ErrorCode::kInvalidArgument,
                   "NVENC: the chroma row stride (" + std::to_string(chroma.row_stride_bytes) +
                       ") differs from the luma row stride (" +
                       std::to_string(luma.row_stride_bytes) +
                       "), which zero-copy registration cannot express");
  }

  const std::uint64_t luma_bytes = static_cast<std::uint64_t>(luma.row_stride_bytes) * frame.height;
  const std::uint64_t chroma_rows = (static_cast<std::uint64_t>(frame.height) + 1U) / 2U;
  const std::uint64_t chroma_bytes = static_cast<std::uint64_t>(chroma.row_stride_bytes) * chroma_rows;
  if (luma.size_bytes < luma_bytes || chroma.size_bytes < chroma_bytes) {
    return failure(holoscan::ErrorCode::kInvalidArgument,
                   "NVENC: a plane's size is smaller than its rows need");
  }
  if (chroma.offset_bytes != luma.offset_bytes + luma_bytes) {
    return failure(holoscan::ErrorCode::kInvalidArgument,
                   "NVENC: the chroma plane must start immediately after the luma plane (offset " +
                       std::to_string(luma.offset_bytes + luma_bytes) + ") but starts at " +
                       std::to_string(chroma.offset_bytes) +
                       "; a gap between the planes cannot be registered zero-copy");
  }

  return RegisteredLayout{
      .base = static_cast<const std::uint8_t*>(frame.device_ptr) + luma.offset_bytes,
      .pitch = luma.row_stride_bytes,
  };
}

}  // namespace

NvencBackend::~NvencBackend() { release(); }

void NvencBackend::release() {
  // Destroying encoder resources is a driver call like any other and needs the context current;
  // without this the bitstream buffer and the session leak on a foreign thread, silently.
  {
    ScopedContext scope{context_};
    if (encoder_ != nullptr) {
      release_all_inputs();
      if (bitstream_buffer_ != nullptr && api_.nvEncDestroyBitstreamBuffer != nullptr) {
        static_cast<void>(api_.nvEncDestroyBitstreamBuffer(encoder_, bitstream_buffer_));
        bitstream_buffer_ = nullptr;
      }
      if (api_.nvEncDestroyEncoder != nullptr) {
        static_cast<void>(api_.nvEncDestroyEncoder(encoder_));
      }
      encoder_ = nullptr;
    }
  }

  // Deliberately not calling nvenc_free_functions(): it dlclose()s libnvidia-encode, and
  // repeatedly unloading and reloading the driver library within one process destabilises it --
  // several create/destroy cycles are enough to crash inside the driver. The handle is a
  // process-lifetime resource, like the CUDA driver itself, so it is left loaded. The function
  // table is cleared so a use-after-release is a null dereference here rather than a call into
  // an unloaded library.
  nvenc_ = nullptr;
  api_ = NV_ENCODE_API_FUNCTION_LIST{};

  // Use the device recorded at initialize() rather than cuCtxGetDevice(), which needs a current
  // context and so would skip the release on exactly the threads the guard above exists for.
  if (context_ != nullptr) {
    static_cast<void>(cuDevicePrimaryCtxRelease(device_));
    context_ = nullptr;
  }
}

holoscan::expected<void, holoscan::Error> NvencBackend::initialize(const EncoderConfig& config) {
  config_ = config;

  if (config_.width == 0U || config_.height == 0U) {
    return failure(holoscan::ErrorCode::kInvalidArgument,
                   "NVENC: frame dimensions must be non-zero");
  }

  if (const CUresult result = cuInit(0); result != CUDA_SUCCESS) {
    return failure(holoscan::ErrorCode::kNotSupported,
                   "NVENC: CUDA driver initialization failed (" + describe(result) + ")");
  }

  // Share the primary context rather than creating a private one, so the frames this encoder is
  // handed stay directly usable without a cross-context copy.
  CUdevice device = 0;
  if (const CUresult result = cuDeviceGet(&device, 0); result != CUDA_SUCCESS) {
    return failure(holoscan::ErrorCode::kNotSupported,
                   "NVENC: no CUDA device available (" + describe(result) + ")");
  }
  device_ = device;
  if (const CUresult result = cuDevicePrimaryCtxRetain(&context_, device); result != CUDA_SUCCESS) {
    context_ = nullptr;
    return failure(holoscan::ErrorCode::kFailure,
                   "NVENC: failed to retain the primary CUDA context (" + describe(result) + ")");
  }

  ScopedContext scope{context_};
  if (!scope.ok()) {
    return failure(holoscan::ErrorCode::kFailure, "NVENC: failed to bind the CUDA context");
  }

  // Resolve the encode entry points from the driver's libnvidia-encode. Absence means this host
  // has no usable encode engine, which is a skip rather than a defect.
  if (nvenc_load_functions(&nvenc_, nullptr) != 0 || nvenc_ == nullptr) {
    return failure(holoscan::ErrorCode::kNotSupported,
                   "NVENC: libnvidia-encode is unavailable; this host has no encode engine");
  }

  api_ = NV_ENCODE_API_FUNCTION_LIST{};
  api_.version = NV_ENCODE_API_FUNCTION_LIST_VER;
  if (const NVENCSTATUS status = nvenc_->NvEncodeAPICreateInstance(&api_);
      status != NV_ENC_SUCCESS) {
    return failure(holoscan::ErrorCode::kNotSupported,
                   "NVENC: NvEncodeAPICreateInstance failed (" + describe(status) + ")");
  }

  NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS session{};
  session.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
  session.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
  session.device = context_;
  session.apiVersion = NVENCAPI_VERSION;
  if (const NVENCSTATUS status = api_.nvEncOpenEncodeSessionEx(&session, &encoder_);
      status != NV_ENC_SUCCESS) {
    encoder_ = nullptr;
    return failure(holoscan::ErrorCode::kNotSupported,
                   "NVENC: failed to open an encode session (" + describe(status) +
                       "); this GPU may have no encode engine");
  }

  // Start from a driver-provided preset rather than hand-filling a config: the preset carries
  // the tuning the driver considers sane for this codec and generation, and only the fields this
  // module genuinely owns are overridden below.
  const GUID codec = codec_guid(config_.codec);
  const GUID preset = NV_ENC_PRESET_P4_GUID;
  const NV_ENC_TUNING_INFO tuning = NV_ENC_TUNING_INFO_HIGH_QUALITY;

  NV_ENC_PRESET_CONFIG preset_config{};
  preset_config.version = NV_ENC_PRESET_CONFIG_VER;
  preset_config.presetCfg.version = NV_ENC_CONFIG_VER;
  if (const NVENCSTATUS status =
          api_.nvEncGetEncodePresetConfigEx(encoder_, codec, preset, tuning, &preset_config);
      status != NV_ENC_SUCCESS) {
    return failure(holoscan::ErrorCode::kNotSupported,
                   "NVENC: this GPU does not support the requested codec (" + describe(status) +
                       ")");
  }

  NV_ENC_CONFIG encode_config = preset_config.presetCfg;
  encode_config.version = NV_ENC_CONFIG_VER;
  encode_config.gopLength = config_.gop_length;
  encode_config.frameIntervalP = 1;  // IPPP: no B-frames, so output order matches input order.

  if (config_.rate_control == EncoderRateControl::kConstantBitrate) {
    encode_config.rcParams.rateControlMode = NV_ENC_PARAMS_RC_CBR;
    encode_config.rcParams.averageBitRate = config_.bitrate_bps;
    encode_config.rcParams.maxBitRate = config_.bitrate_bps;
  } else {
    encode_config.rcParams.rateControlMode = NV_ENC_PARAMS_RC_CONSTQP;
    const std::uint32_t qp = config_.target_quality;
    encode_config.rcParams.constQP = NV_ENC_QP{.qpInterP = qp, .qpInterB = qp, .qpIntra = qp};
  }

  // IDR at every GOP boundary, and headers repeated with each one, so a consumer joining mid
  // stream can start decoding at the next keyframe without a side channel.
  if (config_.codec == EncoderCodec::kHEVC) {
    encode_config.encodeCodecConfig.hevcConfig.idrPeriod = config_.gop_length;
    encode_config.encodeCodecConfig.hevcConfig.repeatSPSPPS = 1U;
  } else {
    encode_config.encodeCodecConfig.h264Config.idrPeriod = config_.gop_length;
    encode_config.encodeCodecConfig.h264Config.repeatSPSPPS = 1U;
  }

  NV_ENC_INITIALIZE_PARAMS init{};
  init.version = NV_ENC_INITIALIZE_PARAMS_VER;
  init.encodeGUID = codec;
  init.presetGUID = preset;
  init.tuningInfo = tuning;
  init.encodeWidth = config_.width;
  init.encodeHeight = config_.height;
  init.darWidth = config_.width;
  init.darHeight = config_.height;
  init.frameRateNum = config_.frame_rate_numerator;
  init.frameRateDen = config_.frame_rate_denominator;
  init.enablePTD = 1U;  // Let the driver decide picture types; we only pace IDRs via gopLength.
  init.encodeConfig = &encode_config;
  if (const NVENCSTATUS status = api_.nvEncInitializeEncoder(encoder_, &init);
      status != NV_ENC_SUCCESS) {
    return failure(holoscan::ErrorCode::kFailure,
                   "NVENC: nvEncInitializeEncoder failed (" + describe(status) + ")");
  }

  NV_ENC_CREATE_BITSTREAM_BUFFER bitstream{};
  bitstream.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
  if (const NVENCSTATUS status = api_.nvEncCreateBitstreamBuffer(encoder_, &bitstream);
      status != NV_ENC_SUCCESS) {
    return failure(holoscan::ErrorCode::kFailure,
                   "NVENC: failed to create the output bitstream buffer (" + describe(status) +
                       ")");
  }
  bitstream_buffer_ = bitstream.bitstreamBuffer;

  // Capture the codec headers once, so a caller writing a container has them without having to
  // parse them back out of the first access unit.
  std::vector<std::uint8_t> header(1024U);
  std::uint32_t header_size = 0U;
  NV_ENC_SEQUENCE_PARAM_PAYLOAD payload{};
  payload.version = NV_ENC_SEQUENCE_PARAM_PAYLOAD_VER;
  payload.inBufferSize = static_cast<std::uint32_t>(header.size());
  payload.spsppsBuffer = header.data();
  payload.outSPSPPSPayloadSize = &header_size;
  if (const NVENCSTATUS status = api_.nvEncGetSequenceParams(encoder_, &payload);
      status == NV_ENC_SUCCESS) {
    header.resize(header_size);
    sequence_header_ = std::move(header);
  }

  return {};
}

holoscan::expected<EncodedPacket, holoscan::Error> NvencBackend::collect_output() {
  NV_ENC_LOCK_BITSTREAM lock{};
  lock.version = NV_ENC_LOCK_BITSTREAM_VER;
  lock.outputBitstream = bitstream_buffer_;
  lock.doNotWait = 0U;  // Synchronous: the operator wants the packet before it returns.
  if (const NVENCSTATUS status = api_.nvEncLockBitstream(encoder_, &lock);
      status != NV_ENC_SUCCESS) {
    return failure(holoscan::ErrorCode::kFailure,
                   "NVENC: nvEncLockBitstream failed (" + describe(status) + ")");
  }

  packet_storage_.resize(lock.bitstreamSizeInBytes);
  if (lock.bitstreamSizeInBytes > 0U) {
    std::memcpy(packet_storage_.data(), lock.bitstreamBufferPtr, lock.bitstreamSizeInBytes);
  }
  const EncodedPacket packet{
      .data = packet_storage_.data(),
      .size_bytes = packet_storage_.size(),
      .timestamp = static_cast<std::int64_t>(lock.outputTimeStamp),
      .is_keyframe = lock.pictureType == NV_ENC_PIC_TYPE_IDR ||
                     lock.pictureType == NV_ENC_PIC_TYPE_I,
  };

  if (const NVENCSTATUS status = api_.nvEncUnlockBitstream(encoder_, bitstream_buffer_);
      status != NV_ENC_SUCCESS) {
    return failure(holoscan::ErrorCode::kFailure,
                   "NVENC: nvEncUnlockBitstream failed (" + describe(status) + ")");
  }
  return packet;
}

holoscan::expected<std::vector<EncodedPacket>, holoscan::Error> NvencBackend::submit(
    const SourceFrame* frame) {
  if (encoder_ == nullptr) {
    return failure(holoscan::ErrorCode::kNotReady, "NVENC: encode() called before initialize()");
  }

  ScopedContext scope{context_};
  if (!scope.ok()) {
    return failure(holoscan::ErrorCode::kFailure,
                   "NVENC: failed to bind the CUDA context on the encoding thread");
  }

  NV_ENC_REGISTERED_PTR registered = nullptr;
  NV_ENC_INPUT_PTR mapped = nullptr;
  RegisteredLayout layout;

  if (frame != nullptr) {
    if (frame->width != config_.width || frame->height != config_.height) {
      return failure(holoscan::ErrorCode::kInvalidArgument,
                     "NVENC: frame is " + std::to_string(frame->width) + "x" +
                         std::to_string(frame->height) + " but the session was configured for " +
                         std::to_string(config_.width) + "x" + std::to_string(config_.height));
    }
    auto checked = registered_layout(*frame);
    if (!checked) {
      return holoscan::make_unexpected(std::move(checked).error());
    }
    layout = *checked;

    // The session runs on one device and registration of a pointer from another one fails deep
    // inside the driver, where it surfaces as a generic registration error. Ask the driver who
    // owns the memory first, so the caller is told which placement is wrong rather than being
    // handed an NVENC status to decode.
    int frame_device = 0;
    if (const CUresult result = cuPointerGetAttribute(
            &frame_device, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
            reinterpret_cast<CUdeviceptr>(layout.base));
        result != CUDA_SUCCESS) {
      return failure(holoscan::ErrorCode::kInvalidArgument,
                     "NVENC: the frame is not CUDA device memory this encoder can read (" +
                         describe(result) + ")");
    }
    if (frame_device != static_cast<int>(device_)) {
      return failure(holoscan::ErrorCode::kInvalidArgument,
                     "NVENC: the frame is on CUDA device " + std::to_string(frame_device) +
                         " but the encode session runs on CUDA device " +
                         std::to_string(static_cast<int>(device_)) +
                         "; place the encoder on the frame's device");
    }

    // Register the caller's device allocation rather than copying into an NVENC-owned input
    // buffer: the frame is already where the encoder wants it, and a decode-then-encode path
    // should not pay for a round trip through an intermediate surface.
    NV_ENC_REGISTER_RESOURCE resource{};
    resource.version = NV_ENC_REGISTER_RESOURCE_VER;
    resource.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
    resource.width = frame->width;
    resource.height = frame->height;
    resource.pitch = layout.pitch;
    resource.resourceToRegister = const_cast<void*>(layout.base);
    resource.bufferFormat = NV_ENC_BUFFER_FORMAT_NV12;
    resource.bufferUsage = NV_ENC_INPUT_IMAGE;
    if (const NVENCSTATUS status = api_.nvEncRegisterResource(encoder_, &resource);
        status != NV_ENC_SUCCESS) {
      return failure(holoscan::ErrorCode::kFailure,
                     "NVENC: nvEncRegisterResource failed (" + describe(status) + ")");
    }
    registered = resource.registeredResource;

    NV_ENC_MAP_INPUT_RESOURCE map{};
    map.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
    map.registeredResource = registered;
    if (const NVENCSTATUS status = api_.nvEncMapInputResource(encoder_, &map);
        status != NV_ENC_SUCCESS) {
      static_cast<void>(api_.nvEncUnregisterResource(encoder_, registered));
      return failure(holoscan::ErrorCode::kFailure,
                     "NVENC: nvEncMapInputResource failed (" + describe(status) + ")");
    }
    mapped = map.mappedResource;
  }

  NV_ENC_PIC_PARAMS pic{};
  pic.version = NV_ENC_PIC_PARAMS_VER;
  if (frame != nullptr) {
    pic.inputBuffer = mapped;
    pic.bufferFmt = NV_ENC_BUFFER_FORMAT_NV12;
    pic.inputWidth = frame->width;
    pic.inputHeight = frame->height;
    pic.inputPitch = layout.pitch;
    pic.outputBitstream = bitstream_buffer_;
    pic.inputTimeStamp = static_cast<std::uint64_t>(frame->timestamp);
    pic.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
  } else {
    // Draining is an ordinary submission carrying only the end-of-stream flag.
    pic.encodePicFlags = NV_ENC_PIC_FLAG_EOS;
  }

  const NVENCSTATUS status = api_.nvEncEncodePicture(encoder_, &pic);

  // The encoder may still be reading this surface, so record it rather than releasing it here.
  // It is unregistered when the output it produced is collected; see in_flight_.
  if (registered != nullptr) {
    in_flight_.push_back(InFlightInput{.registered = registered, .mapped = mapped});
  }

  std::vector<EncodedPacket> packets;
  if (status == NV_ENC_ERR_NEED_MORE_INPUT) {
    // A lookahead preset buffers before producing anything. No packet yet, nothing has gone
    // wrong, and the frame above stays registered because the encoder still holds it.
    return packets;
  }
  if (status != NV_ENC_SUCCESS) {
    release_all_inputs();
    return failure(holoscan::ErrorCode::kFailure,
                   "NVENC: nvEncEncodePicture failed (" + describe(status) + ")");
  }

  // An end-of-stream submission produces no new bitstream, so there is nothing to lock. Calling
  // nvEncLockBitstream anyway blocks forever with doNotWait = 0: H.264 happened to return zero
  // bytes, HEVC deadlocked, and since stop() drives flush() that hung the whole pipeline on
  // shutdown. Every encode() already drains its own output through the single bitstream buffer,
  // so by the time EOS is submitted nothing is outstanding.
  if (frame == nullptr) {
    release_all_inputs();
    return packets;
  }

  auto packet = collect_output();
  if (!packet) {
    release_all_inputs();
    return holoscan::make_unexpected(std::move(packet).error());
  }
  // One output corresponds to one submitted picture, so retire the oldest registration.
  release_oldest_input();
  if (packet->size_bytes > 0U) {
    packets.push_back(*packet);
  }
  return packets;
}

void NvencBackend::release_oldest_input() {
  if (in_flight_.empty()) {
    return;
  }
  const InFlightInput input = in_flight_.front();
  in_flight_.pop_front();
  if (input.mapped != nullptr && api_.nvEncUnmapInputResource != nullptr) {
    static_cast<void>(api_.nvEncUnmapInputResource(encoder_, input.mapped));
  }
  if (input.registered != nullptr && api_.nvEncUnregisterResource != nullptr) {
    static_cast<void>(api_.nvEncUnregisterResource(encoder_, input.registered));
  }
}

void NvencBackend::release_all_inputs() {
  while (!in_flight_.empty()) {
    release_oldest_input();
  }
}

holoscan::expected<std::vector<EncodedPacket>, holoscan::Error> NvencBackend::encode(
    const SourceFrame& frame) {
  return submit(&frame);
}

holoscan::expected<std::vector<EncodedPacket>, holoscan::Error> NvencBackend::flush() {
  return submit(nullptr);
}

holoscan::expected<std::unique_ptr<VideoEncoderBackend>, holoscan::Error>
make_video_encoder_backend() {
  return std::unique_ptr<VideoEncoderBackend>{std::make_unique<NvencBackend>()};
}

}  // namespace holoscan::multimedia::detail
