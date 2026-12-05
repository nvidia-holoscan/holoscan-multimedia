// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// @file
/// Hardware encode coverage for the NVENC backend.
///
/// These drive the backend directly rather than through the operator, so a failure is
/// attributable to the codec layer rather than to port wiring. They need an encode engine and
/// are labelled `codec` so that CPU-only and GPU-less runners skip them while still building
/// everything.

// clang-format off: IncludeBlocks: Regroup would sort <holoscan/...> in among the standard
// library headers, which is the order cpplint's build/include_order check rejects.
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "video_encoder_op/detail/encoder_backend.hpp"
// clang-format on

namespace {

namespace mm = holoscan::multimedia::detail;

constexpr std::uint32_t kWidth = 640U;
constexpr std::uint32_t kHeight = 480U;

/// Skips only when the backend reports that this machine has no usable encode engine. Any other
/// initialization failure, such as a session that could not be created, is a defect and must fail
/// the test: turning it into a skip is how a broken backend reports green.
#define SKIP_IF_NO_ENCODE_ENGINE(result, what)                                   \
  do {                                                                           \
    if (!(result)) {                                                             \
      if ((result).error().code != holoscan::ErrorCode::kNotSupported) {         \
        FAIL() << "backend initialization failed: " << (result).error().message; \
      }                                                                          \
      GTEST_SKIP() << what << ": " << (result).error().message;                  \
    }                                                                            \
  } while (false)

[[nodiscard]] bool cuda_device_available() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

/// One NV12 surface in device memory, filled with a flat mid-grey so the encoder has real but
/// trivially compressible content.
class DeviceSurface {
 public:
  DeviceSurface() {
    luma_bytes_ = static_cast<std::size_t>(kWidth) * kHeight;
    total_bytes_ = luma_bytes_ + luma_bytes_ / 2U;
    if (cudaMalloc(&data_, total_bytes_) != cudaSuccess) {
      data_ = nullptr;
      return;
    }
    // Y = 128 and UV = 128 is a neutral grey frame.
    static_cast<void>(cudaMemset(data_, 128, total_bytes_));
  }

  ~DeviceSurface() {
    if (data_ != nullptr) {
      static_cast<void>(cudaFree(data_));
    }
  }

  DeviceSurface(const DeviceSurface&) = delete;
  DeviceSurface& operator=(const DeviceSurface&) = delete;
  DeviceSurface(DeviceSurface&&) = delete;
  DeviceSurface& operator=(DeviceSurface&&) = delete;

  [[nodiscard]] bool valid() const noexcept { return data_ != nullptr; }

  [[nodiscard]] mm::SourceFrame frame(std::int64_t timestamp) const {
    mm::SourceFrame result{};
    result.device_ptr = data_;
    result.width = kWidth;
    result.height = kHeight;
    result.format = mm::EncoderInputFormat::kNV12;
    result.timestamp = timestamp;
    result.planes.push_back(mm::EncoderPlaneDescriptor{
        .offset_bytes = 0U, .row_stride_bytes = kWidth, .size_bytes = luma_bytes_});
    result.planes.push_back(mm::EncoderPlaneDescriptor{
        .offset_bytes = luma_bytes_, .row_stride_bytes = kWidth, .size_bytes = luma_bytes_ / 2U});
    return result;
  }

 private:
  void* data_ = nullptr;
  std::size_t luma_bytes_ = 0;
  std::size_t total_bytes_ = 0;
};

/// An NV12 surface laid out as the test asks: luma starting at `luma_offset`, a gap of
/// `chroma_gap` bytes before the chroma plane, and a chroma stride that may differ from the luma
/// stride. Everything outside the two planes is zero, so a backend that reads from the wrong place
/// encodes visibly different pixels than one that does not.
class LayoutSurface {
 public:
  LayoutSurface(std::uint64_t luma_offset, std::uint64_t chroma_gap, std::uint32_t chroma_stride)
      : luma_offset_(luma_offset),
        chroma_gap_(chroma_gap),
        chroma_stride_(chroma_stride),
        luma_bytes_(static_cast<std::uint64_t>(kWidth) * kHeight),
        chroma_bytes_(static_cast<std::uint64_t>(chroma_stride) * (kHeight / 2U)) {
    total_bytes_ = luma_offset_ + luma_bytes_ + chroma_gap_ + chroma_bytes_;
    if (cudaMalloc(&data_, total_bytes_) != cudaSuccess) {
      data_ = nullptr;
      return;
    }
    static_cast<void>(cudaMemset(data_, 0, total_bytes_));
    auto* bytes = static_cast<std::uint8_t*>(data_);
    static_cast<void>(cudaMemset(bytes + luma_offset_, 128, luma_bytes_));
    static_cast<void>(cudaMemset(bytes + luma_offset_ + luma_bytes_ + chroma_gap_, 128,
                                 chroma_bytes_));
  }

  ~LayoutSurface() {
    if (data_ != nullptr) {
      static_cast<void>(cudaFree(data_));
    }
  }

  LayoutSurface(const LayoutSurface&) = delete;
  LayoutSurface& operator=(const LayoutSurface&) = delete;
  LayoutSurface(LayoutSurface&&) = delete;
  LayoutSurface& operator=(LayoutSurface&&) = delete;

  [[nodiscard]] bool valid() const noexcept { return data_ != nullptr; }

  [[nodiscard]] mm::SourceFrame frame(std::int64_t timestamp) const {
    mm::SourceFrame result{};
    result.device_ptr = data_;
    result.width = kWidth;
    result.height = kHeight;
    result.format = mm::EncoderInputFormat::kNV12;
    result.timestamp = timestamp;
    result.planes.push_back(mm::EncoderPlaneDescriptor{
        .offset_bytes = luma_offset_, .row_stride_bytes = kWidth, .size_bytes = luma_bytes_});
    result.planes.push_back(mm::EncoderPlaneDescriptor{
        .offset_bytes = luma_offset_ + luma_bytes_ + chroma_gap_,
        .row_stride_bytes = chroma_stride_,
        .size_bytes = chroma_bytes_});
    return result;
  }

 private:
  void* data_ = nullptr;
  std::uint64_t luma_offset_;
  std::uint64_t chroma_gap_;
  std::uint32_t chroma_stride_;
  std::uint64_t luma_bytes_;
  std::uint64_t chroma_bytes_;
  std::uint64_t total_bytes_ = 0;
};

/// One NV12 surface allocated on a chosen CUDA device rather than on the current one. The
/// encoder session always runs on device 0, so a surface built on device 1 is the multi-GPU
/// case: a producer placed on one GPU feeding an encoder placed on another.
class ForeignDeviceSurface {
 public:
  explicit ForeignDeviceSurface(int device) {
    int previous = 0;
    if (cudaGetDevice(&previous) != cudaSuccess) {
      return;
    }
    if (cudaSetDevice(device) != cudaSuccess) {
      return;
    }
    device_ = device;
    luma_bytes_ = static_cast<std::size_t>(kWidth) * kHeight;
    total_bytes_ = luma_bytes_ + luma_bytes_ / 2U;
    if (cudaMalloc(&data_, total_bytes_) == cudaSuccess) {
      // A flat grey frame, the same content the single-device surface carries, so a difference
      // in the output cannot be blamed on the pixels.
      static_cast<void>(cudaMemset(data_, 128, total_bytes_));
    } else {
      data_ = nullptr;
    }
    static_cast<void>(cudaSetDevice(previous));
  }

  ~ForeignDeviceSurface() {
    if (data_ != nullptr) {
      int previous = 0;
      if (cudaGetDevice(&previous) == cudaSuccess && cudaSetDevice(device_) == cudaSuccess) {
        static_cast<void>(cudaFree(data_));
        static_cast<void>(cudaSetDevice(previous));
      }
    }
  }

  ForeignDeviceSurface(const ForeignDeviceSurface&) = delete;
  ForeignDeviceSurface& operator=(const ForeignDeviceSurface&) = delete;
  ForeignDeviceSurface(ForeignDeviceSurface&&) = delete;
  ForeignDeviceSurface& operator=(ForeignDeviceSurface&&) = delete;

  [[nodiscard]] bool valid() const noexcept { return data_ != nullptr; }

  [[nodiscard]] mm::SourceFrame frame(std::int64_t timestamp) const {
    mm::SourceFrame result{};
    result.device_ptr = data_;
    result.width = kWidth;
    result.height = kHeight;
    result.format = mm::EncoderInputFormat::kNV12;
    result.timestamp = timestamp;
    result.planes.push_back(mm::EncoderPlaneDescriptor{
        .offset_bytes = 0U, .row_stride_bytes = kWidth, .size_bytes = luma_bytes_});
    result.planes.push_back(mm::EncoderPlaneDescriptor{
        .offset_bytes = luma_bytes_, .row_stride_bytes = kWidth, .size_bytes = luma_bytes_ / 2U});
    return result;
  }

 private:
  void* data_ = nullptr;
  int device_ = 0;
  std::size_t luma_bytes_ = 0;
  std::size_t total_bytes_ = 0;
};

[[nodiscard]] int cuda_device_count() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) {
    return 0;
  }
  return count;
}

class NvencBackendTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!cuda_device_available()) {
      GTEST_SKIP() << "no CUDA device available";
    }
  }

  [[nodiscard]] static mm::EncoderConfig config() {
    return mm::EncoderConfig{
        .codec = mm::EncoderCodec::kH264,
        .input_format = mm::EncoderInputFormat::kNV12,
        .width = kWidth,
        .height = kHeight,
        .gop_length = 15U,
    };
  }
};

TEST_F(NvencBackendTest, ReportsItsName) {
  auto backend = mm::make_video_encoder_backend();
  ASSERT_TRUE(backend.has_value());
  EXPECT_EQ((*backend)->name(), "NVENC");
}

TEST_F(NvencBackendTest, EncodingBeforeInitializeIsAnError) {
  auto backend = mm::make_video_encoder_backend();
  ASSERT_TRUE(backend.has_value());
  const DeviceSurface surface;
  if (!surface.valid()) {
    GTEST_SKIP() << "device allocation failed";
  }
  const auto encoded = (*backend)->encode(surface.frame(0));
  EXPECT_FALSE(encoded.has_value());
}

TEST_F(NvencBackendTest, ProducesAccessUnitsAndASequenceHeader) {
  auto backend = mm::make_video_encoder_backend();
  ASSERT_TRUE(backend.has_value());

  auto initialized = (*backend)->initialize(config());
  SKIP_IF_NO_ENCODE_ENGINE(initialized, "no encode engine");

  // SPS/PPS must be available before any frame is submitted, so a container writer can place
  // them in the header rather than scraping them out of the first access unit.
  EXPECT_FALSE((*backend)->sequence_header().empty());

  const DeviceSurface surface;
  ASSERT_TRUE(surface.valid()) << "device allocation failed";

  std::size_t packet_count = 0;
  std::size_t total_bytes = 0;
  bool saw_keyframe = false;
  for (std::int64_t i = 0; i < 10; ++i) {
    auto encoded = (*backend)->encode(surface.frame(i));
    ASSERT_TRUE(encoded.has_value()) << encoded.error().message;
    for (const auto& packet : *encoded) {
      EXPECT_NE(packet.data, nullptr);
      EXPECT_GT(packet.size_bytes, 0U);
      saw_keyframe = saw_keyframe || packet.is_keyframe;
      ++packet_count;
      total_bytes += packet.size_bytes;
    }
  }

  auto flushed = (*backend)->flush();
  ASSERT_TRUE(flushed.has_value()) << flushed.error().message;
  packet_count += flushed->size();

  EXPECT_GT(packet_count, 0U) << "the encoder produced no access units";
  EXPECT_GT(total_bytes, 0U);
  EXPECT_TRUE(saw_keyframe) << "no IDR was produced; a decoder could never start on this stream";
}

TEST_F(NvencBackendTest, EncodesAndFlushesHevc) {
  // HEVC was advertised by the operator and never exercised on hardware. flush() deadlocked on
  // it, and because stop() drives flush() that hung any HEVC pipeline on shutdown. A timeout is
  // not expressible here, so the value of this test is that a regression hangs the suite visibly
  // rather than passing quietly.
  auto backend = mm::make_video_encoder_backend();
  ASSERT_TRUE(backend.has_value());

  auto config_hevc = config();
  config_hevc.codec = mm::EncoderCodec::kHEVC;
  auto initialized = (*backend)->initialize(config_hevc);
  SKIP_IF_NO_ENCODE_ENGINE(initialized, "no HEVC encode engine");
  // VPS, SPS and PPS for HEVC, so a larger header than H.264's.
  EXPECT_FALSE((*backend)->sequence_header().empty());

  const DeviceSurface surface;
  ASSERT_TRUE(surface.valid()) << "device allocation failed";

  std::size_t packets = 0;
  for (std::int64_t i = 0; i < 5; ++i) {
    auto encoded = (*backend)->encode(surface.frame(i));
    ASSERT_TRUE(encoded.has_value()) << encoded.error().message;
    packets += encoded->size();
  }
  auto flushed = (*backend)->flush();
  ASSERT_TRUE(flushed.has_value()) << flushed.error().message;
  EXPECT_GT(packets, 0U) << "HEVC produced no access units";
}

TEST_F(NvencBackendTest, RejectsAFrameThatDoesNotMatchTheSessionGeometry) {
  auto backend = mm::make_video_encoder_backend();
  ASSERT_TRUE(backend.has_value());

  auto initialized = (*backend)->initialize(config());
  SKIP_IF_NO_ENCODE_ENGINE(initialized, "no encode engine");

  const DeviceSurface surface;
  ASSERT_TRUE(surface.valid()) << "device allocation failed";

  // NVENC fixes the geometry when the session opens, so a differently sized frame has to be
  // refused rather than silently scaled or cropped.
  auto mismatched = surface.frame(0);
  mismatched.width = kWidth / 2U;
  const auto encoded = (*backend)->encode(mismatched);
  EXPECT_FALSE(encoded.has_value());
}

TEST_F(NvencBackendTest, RefusesAChromaPlaneThatDoesNotFollowTheLuma) {
  auto backend = mm::make_video_encoder_backend();
  ASSERT_TRUE(backend.has_value());
  auto initialized = (*backend)->initialize(config());
  SKIP_IF_NO_ENCODE_ENGINE(initialized, "no encode engine");

  // A gap between the planes is valid storage for the descriptor to describe, but NVENC finds the
  // chroma plane directly after the luma, so registering this frame would encode the gap as
  // chroma. It has to be an error, not a wrong picture.
  const LayoutSurface surface{0U, 1024U, kWidth};
  ASSERT_TRUE(surface.valid()) << "device allocation failed";
  const auto encoded = (*backend)->encode(surface.frame(0));
  ASSERT_FALSE(encoded.has_value()) << "a frame with a gap before its chroma plane was accepted";
  EXPECT_EQ(encoded.error().code, holoscan::ErrorCode::kInvalidArgument);
}

TEST_F(NvencBackendTest, RefusesAChromaStrideThatDiffersFromTheLumaStride) {
  auto backend = mm::make_video_encoder_backend();
  ASSERT_TRUE(backend.has_value());
  auto initialized = (*backend)->initialize(config());
  SKIP_IF_NO_ENCODE_ENGINE(initialized, "no encode engine");

  const LayoutSurface surface{0U, 0U, kWidth + 64U};
  ASSERT_TRUE(surface.valid()) << "device allocation failed";
  const auto encoded = (*backend)->encode(surface.frame(0));
  ASSERT_FALSE(encoded.has_value()) << "a frame with a different chroma stride was accepted";
  EXPECT_EQ(encoded.error().code, holoscan::ErrorCode::kInvalidArgument);
}

/// Encodes one frame in a fresh session and returns the bytes of every access unit it produced.
std::vector<std::uint8_t> encode_one(const LayoutSurface& surface) {
  auto backend = mm::make_video_encoder_backend();
  std::vector<std::uint8_t> bytes;
  const mm::EncoderConfig session{
      .codec = mm::EncoderCodec::kH264,
      .input_format = mm::EncoderInputFormat::kNV12,
      .width = kWidth,
      .height = kHeight,
      .gop_length = 15U,
  };
  if (!backend.has_value() || !(*backend)->initialize(session)) {
    return bytes;
  }
  auto append = [&bytes](const auto& result) {
    if (result.has_value()) {
      for (const auto& packet : *result) {
        bytes.insert(bytes.end(), packet.data, packet.data + packet.size_bytes);
      }
    }
  };
  append((*backend)->encode(surface.frame(0)));
  append((*backend)->flush());
  return bytes;
}

TEST_F(NvencBackendTest, EncodesALumaPlaneThatStartsAtAnOffsetAsThePlainLayoutDoes) {
  auto probe = mm::make_video_encoder_backend();
  ASSERT_TRUE(probe.has_value());
  auto initialized = (*probe)->initialize(config());
  SKIP_IF_NO_ENCODE_ENGINE(initialized, "no encode engine");
  probe->reset();

  // The same grey picture, once at the start of the allocation and once behind 256 zero bytes.
  // The descriptor says where the luma is, so both have to produce the same bitstream. If the
  // offset were ignored, the encoder would read the zero prefix as the top of the picture and
  // every plane after it would be shifted.
  const LayoutSurface plain{0U, 0U, kWidth};
  const LayoutSurface offset{256U, 0U, kWidth};
  ASSERT_TRUE(plain.valid() && offset.valid()) << "device allocation failed";

  const std::vector<std::uint8_t> expected = encode_one(plain);
  ASSERT_FALSE(expected.empty()) << "the reference frame produced no bitstream";
  EXPECT_EQ(encode_one(offset), expected);
}

/// The backend opens its session on CUDA device 0 unconditionally and does not look at which
/// device the frame came from. Handing it a surface allocated on device 1 must be refused with a
/// clear error, not encoded from the wrong context.
///
/// This needs a host with at least two CUDA devices and skips everywhere else, so a green run on
/// a single-GPU machine says nothing about this case.
TEST_F(NvencBackendTest, RefusesAFrameFromAnotherCudaDevice) {
  const int devices = cuda_device_count();
  if (devices < 2) {
    GTEST_SKIP() << "needs two CUDA devices, this host has " << devices;
  }

  auto backend = mm::make_video_encoder_backend();
  ASSERT_TRUE(backend.has_value());

  auto initialized = (*backend)->initialize(config());
  SKIP_IF_NO_ENCODE_ENGINE(initialized, "no encode engine");

  const ForeignDeviceSurface surface{1};
  ASSERT_TRUE(surface.valid()) << "allocation on CUDA device 1 failed";

  const auto encoded = (*backend)->encode(surface.frame(0));
  ASSERT_FALSE(encoded.has_value())
      << "the backend accepted a frame allocated on CUDA device 1 while its encode session "
         "runs on device 0; the bytes it encoded came from the wrong context";
  EXPECT_EQ(encoded.error().code, holoscan::ErrorCode::kInvalidArgument)
      << "refused, but not with the error a caller can act on: " << encoded.error().message;
}

}  // namespace
