// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "video_decoder_op/detail/nvdec_backend.hpp"

// clang-format off: IncludeBlocks: Regroup would sort <holoscan/...> in among the standard
// library headers, which is the order cpplint's build/include_order check rejects.
#include <cuda.h>
#include <ffnvcodec/dynlink_loader.h>

#include <algorithm>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>
// clang-format on

#include "video_decoder_op/detail/bit_depth.hpp"
#include "video_decoder_op/detail/color_space.hpp"
#include "video_decoder_op/detail/frame_layout.hpp"

namespace holoscan::multimedia::detail {
namespace {

[[nodiscard]] holoscan::unexpected<holoscan::Error> failure(holoscan::ErrorCode code,
                                                            std::string message) {
  return holoscan::make_unexpected(holoscan::Error{code, std::move(message)});
}

/// Render a CUDA driver error as "name: description", falling back to the numeric code when the
/// driver cannot name it.
[[nodiscard]] std::string describe(CUresult result) {
  const char* name = nullptr;
  const char* description = nullptr;
  cuGetErrorName(result, &name);
  cuGetErrorString(result, &description);
  if (name != nullptr && description != nullptr) {
    return std::string(name) + ": " + description;
  }
  return "CUDA driver error " + std::to_string(static_cast<int>(result));
}

/// Bits of real precision a cuvid surface format carries in its container.
[[nodiscard]] std::uint8_t significant_bits_for(cudaVideoSurfaceFormat format) noexcept {
  return format == cudaVideoSurfaceFormat_P016 ? 10U : 0U;
}

[[nodiscard]] SurfaceFormat to_surface_format(cudaVideoSurfaceFormat format) noexcept {
  return format == cudaVideoSurfaceFormat_P016 ? SurfaceFormat::kP010 : SurfaceFormat::kNV12;
}

/// Makes a CUDA context current for the duration of a scope.
///
/// CUDA driver contexts are thread-local, and a multi-threaded scheduler is free to run
/// `initialize()`, `decode()` and `release()` on different threads. Any driver call made without
/// the context current fails with `CUDA_ERROR_INVALID_CONTEXT`, so every entry point that touches
/// the driver establishes it, and restores the caller's context on the way out.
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

}  // namespace

NvdecBackend::~NvdecBackend() { release(); }

void NvdecBackend::release() {
  // Freeing device memory is a driver call like any other, so it needs the context current. A
  // release() that runs on a thread without it leaks every frame buffer, silently.
  ScopedContext scope{context_};
  if (cuvid_ != nullptr) {
    if (parser_ != nullptr) {
      cuvid_->cuvidDestroyVideoParser(parser_);
      parser_ = nullptr;
    }
    if (decoder_ != nullptr) {
      cuvid_->cuvidDestroyDecoder(decoder_);
      decoder_ = nullptr;
    }
    if (ctx_lock_ != nullptr) {
      cuvid_->cuvidCtxLockDestroy(ctx_lock_);
      ctx_lock_ = nullptr;
    }
  }
  for (FrameBuffer& buffer : frame_buffers_) {
    if (buffer.ptr != 0U) {
      cuMemFree(buffer.ptr);
    }
  }
  frame_buffers_.clear();
  if (cuvid_ != nullptr) {
    cuvid_free_functions(&cuvid_);
    cuvid_ = nullptr;
  }
  // context_ is the primary context, retained in initialize(); release our reference. Use the
  // device recorded at initialize() rather than cuCtxGetDevice(), which needs a current context
  // and so would skip the release on exactly the threads this guard exists for.
  if (context_ != nullptr) {
    static_cast<void>(cuDevicePrimaryCtxRelease(device_));
    context_ = nullptr;
  }
}

holoscan::expected<void, holoscan::Error> NvdecBackend::initialize(VideoCodec codec,
                                                                   int device_ordinal) {
  cuvid_codec_ = codec == VideoCodec::kHEVC ? cudaVideoCodec_HEVC : cudaVideoCodec_H264;

  if (const CUresult result = cuInit(0); result != CUDA_SUCCESS) {
    return failure(holoscan::ErrorCode::kNotSupported,
                   "NVDEC: CUDA driver initialization failed (" + describe(result) + ")");
  }

  int device_count = 0;
  if (const CUresult result = cuDeviceGetCount(&device_count); result != CUDA_SUCCESS) {
    return failure(holoscan::ErrorCode::kNotSupported,
                   "NVDEC: no CUDA device available (" + describe(result) + ")");
  }
  if (device_ordinal < 0 || device_ordinal >= device_count) {
    return failure(holoscan::ErrorCode::kInvalidArgument,
                   "NVDEC: device ordinal " + std::to_string(device_ordinal) +
                       " is not a visible CUDA device; " + std::to_string(device_count) +
                       " device(s) are visible");
  }

  CUdevice device = 0;
  if (const CUresult result = cuDeviceGet(&device, device_ordinal); result != CUDA_SUCCESS) {
    return failure(holoscan::ErrorCode::kNotSupported,
                   "NVDEC: no CUDA device available (" + describe(result) + ")");
  }
  device_ = device;

  // Share the device's primary context rather than creating a private one, so decoded surfaces
  // are directly usable by the rest of the pipeline, which runs on that same context.
  if (const CUresult result = cuDevicePrimaryCtxRetain(&context_, device); result != CUDA_SUCCESS) {
    context_ = nullptr;
    return failure(holoscan::ErrorCode::kFailure,
                   "NVDEC: failed to retain the primary CUDA context (" + describe(result) + ")");
  }

  // Everything below runs with that context current and then puts the caller's context back. A
  // permanent cuCtxSetCurrent here would retarget every later driver call on this thread, which
  // is the Runtime's thread and may be bound to a different device.
  const ScopedContext scope{context_};
  if (!scope.ok()) {
    return failure(holoscan::ErrorCode::kFailure, "NVDEC: failed to bind the CUDA context");
  }

  // Resolve the cuvid entry points from the driver's libnvcuvid.
  if (cuvid_load_functions(&cuvid_, nullptr) != 0 || cuvid_ == nullptr) {
    return failure(holoscan::ErrorCode::kNotSupported,
                   "NVDEC: libnvcuvid could not be loaded. The installed NVIDIA driver does not "
                   "provide a video decode engine, or this device has none.");
  }

  if (const CUresult result = cuvid_->cuvidCtxLockCreate(&ctx_lock_, context_);
      result != CUDA_SUCCESS) {
    return failure(holoscan::ErrorCode::kFailure,
                   "NVDEC: cuvidCtxLockCreate failed (" + describe(result) + ")");
  }

  CUVIDPARSERPARAMS parser_params{};
  parser_params.CodecType = cuvid_codec_;
  // Decode-picture buffer count. cuvid needs enough surfaces to hold the reference frames the
  // stream uses plus the ones in flight for display; the sequence callback lowers this to what
  // the stream actually asks for once it is known.
  parser_params.ulMaxNumDecodeSurfaces = 20U;
  // Report pictures for display as soon as they are ready rather than buffering ahead, which is
  // what keeps latency bounded in a streaming pipeline.
  parser_params.ulMaxDisplayDelay = 0U;
  parser_params.pUserData = this;
  parser_params.pfnSequenceCallback = handle_sequence;
  parser_params.pfnDecodePicture = handle_decode;
  parser_params.pfnDisplayPicture = handle_display;

  if (const CUresult result = cuvid_->cuvidCreateVideoParser(&parser_, &parser_params);
      result != CUDA_SUCCESS) {
    return failure(holoscan::ErrorCode::kFailure,
                   "NVDEC: cuvidCreateVideoParser failed (" + describe(result) + ")");
  }
  return {};
}

int CUDAAPI NvdecBackend::handle_sequence(void* user_data, CUVIDEOFORMAT* format) {
  return static_cast<NvdecBackend*>(user_data)->on_sequence(format);
}

int CUDAAPI NvdecBackend::handle_decode(void* user_data, CUVIDPICPARAMS* pic_params) {
  return static_cast<NvdecBackend*>(user_data)->on_decode(pic_params);
}

int CUDAAPI NvdecBackend::handle_display(void* user_data, CUVIDPARSERDISPINFO* disp_info) {
  return static_cast<NvdecBackend*>(user_data)->on_display(disp_info);
}

int NvdecBackend::on_sequence(CUVIDEOFORMAT* format) {
  // Returning 0 aborts parsing; returning the surface count tells cuvid how many decode surfaces
  // the parser may keep in flight.
  if (format == nullptr) {
    callback_error_ = "NVDEC: sequence callback received no format";
    return 0;
  }

  // Reject a depth the output formats cannot describe before anything is built from it: past this
  // point every sequence deeper than 8 bits is a 10-bit P010 surface.
  if (const auto reason =
          unsupported_bit_depth(format->bit_depth_luma_minus8, format->bit_depth_chroma_minus8)) {
    callback_error_ = *reason;
    return 0;
  }

  // 10-bit streams decode to P016 containers; 8-bit ones to NV12.
  surface_format_ =
      format->bit_depth_luma_minus8 > 0 ? cudaVideoSurfaceFormat_P016 : cudaVideoSurfaceFormat_NV12;

  const unsigned int width = format->display_area.right - format->display_area.left;
  const unsigned int height = format->display_area.bottom - format->display_area.top;

  stream_info_.width = width;
  stream_info_.height = height;
  stream_info_.format = to_surface_format(surface_format_);
  stream_info_.significant_bits = significant_bits_for(surface_format_);
  stream_info_.color_space =
      to_color_space(format->video_signal_description.color_primaries,
                     format->video_signal_description.transfer_characteristics,
                     format->video_signal_description.video_full_range_flag != 0 ||
                         format->video_signal_description.color_primaries != 2);

  decode_surfaces_ = format->min_num_decode_surfaces;

  // A CUDA device is not the same thing as a decode engine, and a decode engine does not
  // support every codec, chroma format and bit depth. Ask the driver before building a decoder,
  // so an unsupported stream is rejected here with a readable reason instead of failing opaquely
  // inside cuvidCreateDecoder or, worse, decoding into surfaces whose layout we then mis-describe.
  // cuvidGetDecoderCaps is an optional symbol in the dynlink table; skip the gate if it is absent
  // rather than refusing to decode on a driver that simply does not export it.
  if (cuvid_->cuvidGetDecoderCaps != nullptr) {
    CUVIDDECODECAPS caps{};
    caps.eCodecType = format->codec;
    caps.eChromaFormat = format->chroma_format;
    caps.nBitDepthMinus8 = format->bit_depth_luma_minus8;
    if (const CUresult result = cuvid_->cuvidGetDecoderCaps(&caps); result != CUDA_SUCCESS) {
      callback_error_ = "NVDEC: cuvidGetDecoderCaps failed (" + describe(result) + ")";
      return 0;
    }
    if (caps.bIsSupported == 0) {
      // The hardware answered. This is an absent capability, not a malfunction, and the
      // functional tests rely on the distinction to skip rather than fail.
      callback_error_code_ = holoscan::ErrorCode::kNotSupported;
      callback_error_ = "NVDEC: this GPU cannot decode the stream (codec " +
                        std::to_string(static_cast<int>(format->codec)) + ", chroma format " +
                        std::to_string(static_cast<int>(format->chroma_format)) + ", " +
                        std::to_string(format->bit_depth_luma_minus8 + 8U) + "-bit)";
      return 0;
    }
    if (format->coded_width > caps.nMaxWidth || format->coded_height > caps.nMaxHeight ||
        format->coded_width < caps.nMinWidth || format->coded_height < caps.nMinHeight) {
      callback_error_ = "NVDEC: stream is " + std::to_string(format->coded_width) + "x" +
                        std::to_string(format->coded_height) +
                        ", outside this decoder's supported range " +
                        std::to_string(caps.nMinWidth) + "x" + std::to_string(caps.nMinHeight) +
                        " to " + std::to_string(caps.nMaxWidth) + "x" +
                        std::to_string(caps.nMaxHeight);
      return 0;
    }
  }

  // A second sequence header on the same stream re-enters here, and most of the time it is
  // identical to the first: encoders repeat SPS/PPS at every IDR so a receiver joining mid
  // stream can start decoding, which is standard for streaming and is what this module's own
  // encoder does. Tearing the decoder down and rebuilding it for a header that changed nothing
  // discards every surface still in flight for no reason, so only rebuild when the sequence
  // genuinely changed.
  //
  // "Changed" has to cover everything creation reads, not just the coded size: a sequence that
  // keeps its coded size but changes the displayed crop, the scan mode or the surface count would
  // otherwise be taken for unchanged and keep a decoder built for the old values, while the
  // stream info reported downstream already describes the new ones.
  const SequenceFormat incoming = sequence_format(*format);
  if (decoder_ != nullptr && incoming == active_format_) {
    return static_cast<int>(decode_surfaces_);
  }

  // Something did change. Tear the decoder down and build it again rather than reconfiguring in
  // place: resolution changes are rare, and rebuilding is the path that is correct for every
  // change cuvid can report, not just the ones cuvidReconfigureDecoder accepts.
  if (decoder_ != nullptr) {
    cuvid_->cuvidDestroyDecoder(decoder_);
    decoder_ = nullptr;
  }
  active_format_ = incoming;

  CUVIDDECODECREATEINFO create_info{};
  create_info.CodecType = format->codec;
  create_info.ChromaFormat = format->chroma_format;
  create_info.OutputFormat = surface_format_;
  create_info.bitDepthMinus8 = format->bit_depth_luma_minus8;
  create_info.DeinterlaceMode = format->progressive_sequence ? cudaVideoDeinterlaceMode_Weave
                                                             : cudaVideoDeinterlaceMode_Adaptive;
  create_info.ulNumOutputSurfaces = 2U;
  // Dedicated decode engine rather than a CUDA-kernel fallback: the point of this backend.
  create_info.ulCreationFlags = cudaVideoCreate_PreferCUVID;
  create_info.ulNumDecodeSurfaces = decode_surfaces_;
  create_info.vidLock = ctx_lock_;
  create_info.ulWidth = format->coded_width;
  create_info.ulHeight = format->coded_height;
  create_info.ulTargetWidth = width;
  create_info.ulTargetHeight = height;
  create_info.display_area.left = static_cast<int16_t>(format->display_area.left);
  create_info.display_area.top = static_cast<int16_t>(format->display_area.top);
  create_info.display_area.right = static_cast<int16_t>(format->display_area.right);
  create_info.display_area.bottom = static_cast<int16_t>(format->display_area.bottom);

  if (const CUresult result = cuvid_->cuvidCreateDecoder(&decoder_, &create_info);
      result != CUDA_SUCCESS) {
    callback_error_ = "NVDEC: cuvidCreateDecoder failed (" + describe(result) + ")";
    decoder_ = nullptr;
    return 0;
  }
  return static_cast<int>(decode_surfaces_);
}

int NvdecBackend::on_decode(CUVIDPICPARAMS* pic_params) {
  if (decoder_ == nullptr || pic_params == nullptr) {
    callback_error_ = "NVDEC: decode callback ran before the decoder was created";
    return 0;
  }
  if (const CUresult result = cuvid_->cuvidDecodePicture(decoder_, pic_params);
      result != CUDA_SUCCESS) {
    callback_error_ = "NVDEC: cuvidDecodePicture failed (" + describe(result) + ")";
    return 0;
  }
  return 1;
}

int NvdecBackend::on_display(CUVIDPARSERDISPINFO* disp_info) {
  if (decoder_ == nullptr || disp_info == nullptr) {
    callback_error_ = "NVDEC: display callback ran before the decoder was created";
    return 0;
  }

  CUVIDPROCPARAMS proc_params{};
  proc_params.progressive_frame = disp_info->progressive_frame;
  proc_params.second_field = disp_info->repeat_first_field + 1;
  proc_params.top_field_first = disp_info->top_field_first;
  proc_params.unpaired_field = disp_info->repeat_first_field < 0 ? 1 : 0;

  CUdeviceptr mapped = 0;
  unsigned int mapped_pitch = 0;
  if (const CUresult result = cuvid_->cuvidMapVideoFrame(decoder_, disp_info->picture_index,
                                                         &mapped, &mapped_pitch, &proc_params);
      result != CUDA_SUCCESS) {
    callback_error_ = "NVDEC: cuvidMapVideoFrame failed (" + describe(result) + ")";
    return 0;
  }

  // The mapped surface belongs to cuvid's decode pool and must be returned before this callback
  // ends, or the decoder runs out of pictures. Copy it into a buffer this backend owns, so the
  // surface handed to the operator outlives the mapping.
  //
  // The copy repacks into the module's own layout rather than keeping the mapped pitch: the pitch
  // is the driver's choice and has no documented upper bound, so a frame at the declared maximum
  // dimensions could otherwise need more bytes than the output pool was sized for.
  const std::uint32_t width = stream_info_.width;
  const std::uint32_t height = stream_info_.height;
  const std::uint32_t bytes_per_sample = surface_format_ == cudaVideoSurfaceFormat_P016 ? 2U : 1U;
  const std::optional<FrameLayout> layout = frame_layout(width, height, bytes_per_sample);
  if (!layout) {
    cuvid_->cuvidUnmapVideoFrame(decoder_, mapped);
    callback_error_ = "NVDEC: a " + std::to_string(width) + "x" + std::to_string(height) +
                      " frame does not fit in 64 bits";
    return 0;
  }
  const std::size_t luma_bytes = static_cast<std::size_t>(layout->luma_bytes);
  const std::size_t chroma_bytes = static_cast<std::size_t>(layout->chroma_bytes);
  const std::size_t total_bytes = static_cast<std::size_t>(layout->total_bytes);

  // Each surface in a batch gets its own buffer, indexed by its position in the batch. Reusing
  // one buffer across the batch would hand the caller N pointers to the same memory.
  const std::size_t slot = pending_.size();
  if (slot >= frame_buffers_.size()) {
    frame_buffers_.resize(slot + 1U);
  }
  FrameBuffer& buffer = frame_buffers_[slot];
  if (total_bytes > buffer.bytes) {
    if (buffer.ptr != 0U) {
      cuMemFree(buffer.ptr);
      buffer.ptr = 0U;
      buffer.bytes = 0U;
    }
    if (const CUresult result = cuMemAlloc(&buffer.ptr, total_bytes); result != CUDA_SUCCESS) {
      cuvid_->cuvidUnmapVideoFrame(decoder_, mapped);
      callback_error_ = "NVDEC: failed to allocate a " + std::to_string(total_bytes) +
                        " byte frame buffer (" + describe(result) + ")";
      buffer.ptr = 0U;
      return 0;
    }
    buffer.bytes = total_bytes;
  }

  // Copy each plane row by row from the mapped pitch into the module's stride. The chroma plane
  // follows the full-height luma plane in the mapped surface, at the mapped pitch.
  const std::size_t luma_row_bytes = static_cast<std::size_t>(width) * bytes_per_sample;
  const std::size_t chroma_row_bytes =
      static_cast<std::size_t>((width + 1U) / 2U) * 2U * bytes_per_sample;
  CUDA_MEMCPY2D copy{};
  copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
  copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
  copy.srcPitch = mapped_pitch;
  copy.dstPitch = static_cast<std::size_t>(layout->row_stride_bytes);

  copy.srcDevice = mapped;
  copy.dstDevice = buffer.ptr;
  copy.WidthInBytes = luma_row_bytes;
  copy.Height = height;
  CUresult copied = cuMemcpy2D(&copy);
  if (copied == CUDA_SUCCESS) {
    copy.srcDevice = mapped + static_cast<CUdeviceptr>(mapped_pitch) * height;
    copy.dstDevice = buffer.ptr + luma_bytes;
    copy.WidthInBytes = chroma_row_bytes;
    copy.Height = layout->chroma_height;
    copied = cuMemcpy2D(&copy);

    // The two copies above run on the legacy default stream, and a device-to-device copy does not
    // block the host. The caller reads this buffer from a non-blocking stream, which the legacy
    // stream does not order against, so without this wait it can read a frame that is only partly
    // written, or the previous one. It also keeps the mapped surface alive until the copy is done.
    //
    // The wait runs whenever luma was accepted, including when the chroma submission just failed.
    // A submitted luma copy is already reading the mapped surface; unmapping on the error path
    // below hands that surface back to NVDEC for reuse, and nothing else orders the read against
    // it. Draining first is what makes the unmap safe. The chroma error is the one reported, so
    // the drain result only matters when both copies were accepted.
    const CUresult drained = cuStreamSynchronize(CU_STREAM_LEGACY);
    if (copied == CUDA_SUCCESS) {
      copied = drained;
    }
  }
  if (copied != CUDA_SUCCESS) {
    cuvid_->cuvidUnmapVideoFrame(decoder_, mapped);
    callback_error_ = "NVDEC: failed to copy the decoded surface (" + describe(copied) + ")";
    return 0;
  }
  cuvid_->cuvidUnmapVideoFrame(decoder_, mapped);

  DecodedSurface surface{};
  surface.device_ptr = reinterpret_cast<const void*>(buffer.ptr);
  surface.width = width;
  surface.height = height;
  surface.format = to_surface_format(surface_format_);
  surface.color_space = stream_info_.color_space;
  surface.significant_bits = significant_bits_for(surface_format_);
  surface.size_bytes = total_bytes;
  surface.timestamp = current_timestamp_;
  surface.planes.push_back(
      PlaneDescriptor{.offset_bytes = 0U,
                      .row_stride_bytes = static_cast<std::uint32_t>(layout->row_stride_bytes),
                      .size_bytes = luma_bytes});
  surface.planes.push_back(
      PlaneDescriptor{.offset_bytes = luma_bytes,
                      .row_stride_bytes = static_cast<std::uint32_t>(layout->row_stride_bytes),
                      .size_bytes = chroma_bytes});
  pending_.push_back(std::move(surface));
  return 1;
}

holoscan::expected<std::vector<DecodedSurface>, holoscan::Error> NvdecBackend::decode(
    const std::uint8_t* data, std::size_t size, std::int64_t timestamp) {
  if (parser_ == nullptr) {
    return failure(holoscan::ErrorCode::kNotReady, "NVDEC: decode() called before initialize()");
  }

  // Covers this function and the three parser callbacks, which run synchronously inside
  // cuvidParseVideoData() on this same thread and allocate and copy device memory.
  ScopedContext scope{context_};
  if (!scope.ok()) {
    return failure(holoscan::ErrorCode::kFailure,
                   "NVDEC: failed to bind the CUDA context on the decoding thread");
  }

  pending_.clear();
  callback_error_.clear();
  callback_error_code_ = holoscan::ErrorCode::kFailure;
  current_timestamp_ = timestamp;

  CUVIDSOURCEDATAPACKET packet{};
  packet.payload = data;
  packet.payload_size = static_cast<unsigned long>(size);  // NOLINT(runtime/int)
  packet.timestamp = timestamp;
  packet.flags = CUVID_PKT_TIMESTAMP;
  if (size == 0U) {
    // A zero-length packet is the end-of-stream signal; it flushes the frames the decoder is
    // still holding for reordering.
    packet.flags |= CUVID_PKT_ENDOFSTREAM;
  }

  const CUresult result = cuvid_->cuvidParseVideoData(parser_, &packet);
  if (!callback_error_.empty()) {
    return failure(callback_error_code_, callback_error_);
  }
  if (result != CUDA_SUCCESS) {
    return failure(holoscan::ErrorCode::kFailure,
                   "NVDEC: cuvidParseVideoData failed (" + describe(result) + ")");
  }
  return std::move(pending_);
}

namespace {

std::mutex& factory_override_mutex() {
  static std::mutex mutex;
  return mutex;
}

VideoDecoderBackendFactory& factory_override() {
  static VideoDecoderBackendFactory factory;
  return factory;
}

}  // namespace

VideoDecoderBackendFactory exchange_video_decoder_backend_factory(
    VideoDecoderBackendFactory factory) {
  const std::lock_guard<std::mutex> lock(factory_override_mutex());
  std::swap(factory_override(), factory);
  return factory;
}

holoscan::expected<std::unique_ptr<VideoDecoderBackend>, holoscan::Error>
make_platform_video_decoder_backend() {
  return std::unique_ptr<VideoDecoderBackend>{std::make_unique<NvdecBackend>()};
}

holoscan::expected<std::unique_ptr<VideoDecoderBackend>, holoscan::Error>
make_video_decoder_backend() {
  VideoDecoderBackendFactory override_factory;
  {
    const std::lock_guard<std::mutex> lock(factory_override_mutex());
    override_factory = factory_override();
  }
  if (override_factory) {
    return override_factory();
  }
  return make_platform_video_decoder_backend();
}

}  // namespace holoscan::multimedia::detail
