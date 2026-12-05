// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// @file
/// Hardware decode coverage for the NVDEC backend.
///
/// These tests drive the backend directly rather than through the operator, so a decode failure
/// is attributable to the codec layer rather than to port wiring. They need a decode engine and
/// are labelled `codec` so that CPU-only and GPU-less runners can skip them while still building
/// everything.

// clang-format off: IncludeBlocks: Regroup would sort <holoscan/...> in among the standard
// library headers, which is the order cpplint's build/include_order check rejects.
#include <cuda.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "video_decoder_op/detail/codec_backend.hpp"
#include "video_decoder_op/detail/frame_layout.hpp"
// clang-format on

namespace {

namespace mm = holoscan::multimedia::detail;

constexpr int kFirstDevice = 0;

/// Path to the H.264 elementary stream, supplied by CTest.
[[nodiscard]] std::string bitstream_path() {
  const char* path = std::getenv("MULTIMEDIA_TEST_H264_FILE");
  return path != nullptr ? std::string(path) : std::string();
}

[[nodiscard]] std::vector<std::uint8_t> read_file(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    return {};
  }
  return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(file),
                                   std::istreambuf_iterator<char>());
}

/// Skip rather than fail where no decode engine is present, so the suite stays meaningful on a
/// machine without one instead of reporting a failure that says nothing about the code.
[[nodiscard]] bool decode_engine_available() {
  int device_count = 0;
  return cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0;
}

/// Skip only when the backend reports that this machine cannot decode (`kNotSupported`). Any other
/// initialization failure, such as a context that could not be created, is a defect and must fail
/// the test: turning it into a skip is how a broken backend reports green.
#define SKIP_IF_NO_DECODE_ENGINE(result)                                         \
  do {                                                                           \
    if (!(result)) {                                                             \
      if ((result).error().code != holoscan::ErrorCode::kNotSupported) {         \
        FAIL() << "backend initialization failed: " << (result).error().message; \
      }                                                                          \
      GTEST_SKIP() << "no decode engine: " << (result).error().message;          \
    }                                                                            \
  } while (false)

class NvdecBackendTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!decode_engine_available()) {
      GTEST_SKIP() << "no CUDA device available";
    }
    const std::string path = bitstream_path();
    if (path.empty()) {
      GTEST_SKIP() << "MULTIMEDIA_TEST_H264_FILE is not set";
    }
    bitstream_ = read_file(path);
    if (bitstream_.empty()) {
      GTEST_SKIP() << "test bitstream is missing or empty: " << path;
    }
  }

  std::vector<std::uint8_t> bitstream_;
};

TEST_F(NvdecBackendTest, ReportsItsName) {
  auto backend = mm::make_video_decoder_backend();
  ASSERT_TRUE(backend.has_value());
  EXPECT_EQ((*backend)->name(), "NVDEC");
}

TEST_F(NvdecBackendTest, DecodesAnElementaryStreamToNv12Surfaces) {
  auto backend = mm::make_video_decoder_backend();
  ASSERT_TRUE(backend.has_value());

  auto initialized = (*backend)->initialize(mm::VideoCodec::kH264, kFirstDevice);
  SKIP_IF_NO_DECODE_ENGINE(initialized);

  // Feed the stream as one packet, then flush. The parser handles Annex-B start codes itself, so
  // the caller does not have to split the stream into access units.
  auto decoded = (*backend)->decode(bitstream_.data(), bitstream_.size(), 0);
  ASSERT_TRUE(decoded.has_value()) << decoded.error().message;
  std::size_t frame_count = decoded->size();

  const mm::DecodedSurface* last = decoded->empty() ? nullptr : &decoded->back();

  // Zero-length packet flushes frames still held for reordering.
  auto flushed = (*backend)->decode(nullptr, 0, 0);
  ASSERT_TRUE(flushed.has_value()) << flushed.error().message;
  frame_count += flushed->size();
  if (!flushed->empty()) {
    last = &flushed->back();
  }

  EXPECT_GT(frame_count, 0U) << "the decoder produced no frames";
  ASSERT_NE(last, nullptr);

  // Geometry matches what the stream was generated at.
  EXPECT_EQ(last->width, 640U);
  EXPECT_EQ(last->height, 480U);
  EXPECT_EQ(last->format, mm::SurfaceFormat::kNV12);

  // NV12 is multi-planar: the schema requires one plane descriptor per plane, because a single
  // Tensor has one base address and cannot locate two planes on its own.
  ASSERT_EQ(last->planes.size(), 2U);
  const mm::PlaneDescriptor& luma = last->planes[0];
  const mm::PlaneDescriptor& chroma = last->planes[1];

  EXPECT_EQ(luma.offset_bytes, 0U);
  EXPECT_GE(luma.row_stride_bytes, last->width) << "luma stride is narrower than the frame";
  EXPECT_EQ(luma.size_bytes, static_cast<std::uint64_t>(luma.row_stride_bytes) * last->height);

  // The chroma plane starts where luma ends and is half height, rounded up.
  EXPECT_EQ(chroma.offset_bytes, luma.size_bytes);
  EXPECT_EQ(chroma.row_stride_bytes, luma.row_stride_bytes);
  EXPECT_EQ(chroma.size_bytes,
            static_cast<std::uint64_t>(chroma.row_stride_bytes) * ((last->height + 1U) / 2U));

  // Every plane must lie inside the reported extent; that bound is what lets a consumer check
  // its reads instead of trusting the producer's arithmetic.
  EXPECT_LE(chroma.offset_bytes + chroma.size_bytes, last->size_bytes);

  // The surface is device memory, and it holds a real picture rather than zeroes.
  ASSERT_NE(last->device_ptr, nullptr);
  cudaPointerAttributes attributes{};
  ASSERT_EQ(cudaPointerGetAttributes(&attributes, last->device_ptr), cudaSuccess);
  EXPECT_EQ(attributes.type, cudaMemoryTypeDevice);

  std::vector<std::uint8_t> luma_rows(luma.size_bytes, 0U);
  ASSERT_EQ(cudaMemcpy(luma_rows.data(), last->device_ptr, luma.size_bytes, cudaMemcpyDeviceToHost),
            cudaSuccess);
  const bool any_nonzero =
      std::any_of(luma_rows.begin(), luma_rows.end(), [](std::uint8_t v) { return v != 0U; });
  EXPECT_TRUE(any_nonzero) << "decoded luma plane is entirely zero";
}

TEST_F(NvdecBackendTest, ReportsStreamGeometryAfterDecoding) {
  auto backend = mm::make_video_decoder_backend();
  ASSERT_TRUE(backend.has_value());
  auto initialized = (*backend)->initialize(mm::VideoCodec::kH264, kFirstDevice);
  SKIP_IF_NO_DECODE_ENGINE(initialized);
  auto decoded = (*backend)->decode(bitstream_.data(), bitstream_.size(), 0);
  ASSERT_TRUE(decoded.has_value()) << decoded.error().message;

  const mm::StreamInfo& info = (*backend)->stream_info();
  EXPECT_EQ(info.width, 640U);
  EXPECT_EQ(info.height, 480U);
  EXPECT_EQ(info.format, mm::SurfaceFormat::kNV12);
  // An 8-bit stream carries its full precision in its container, which the schema spells as 0.
  EXPECT_EQ(info.significant_bits, 0U);
}

TEST_F(NvdecBackendTest, SurfacesInOneBatchAreDistinct) {
  // Regression guard. One cuvid parse call can complete many pictures. An implementation that
  // copies each mapped surface into a single shared scratch buffer returns N pointers to the
  // same memory, so the caller silently sees the last decoded frame repeated N times instead of
  // N distinct frames — and every frame but one is wrong while nothing reports an error.
  auto backend = mm::make_video_decoder_backend();
  ASSERT_TRUE(backend.has_value());
  auto initialized = (*backend)->initialize(mm::VideoCodec::kH264, kFirstDevice);
  SKIP_IF_NO_DECODE_ENGINE(initialized);

  auto decoded = (*backend)->decode(bitstream_.data(), bitstream_.size(), 0);
  ASSERT_TRUE(decoded.has_value()) << decoded.error().message;
  ASSERT_GE(decoded->size(), 2U) << "need at least two frames to check for aliasing";

  std::set<const void*> pointers;
  for (const mm::DecodedSurface& surface : *decoded) {
    EXPECT_TRUE(pointers.insert(surface.device_ptr).second)
        << "two surfaces in the same batch share a device buffer";
  }

  // Distinct pointers are necessary but not sufficient: verify the content differs too. The
  // test pattern animates, so the first and last frames of a 2-second clip cannot be identical.
  const mm::DecodedSurface& first = decoded->front();
  const mm::DecodedSurface& last = decoded->back();
  const std::size_t luma_bytes = first.planes[0].size_bytes;
  ASSERT_EQ(luma_bytes, last.planes[0].size_bytes);

  std::vector<std::uint8_t> a(luma_bytes);
  std::vector<std::uint8_t> b(luma_bytes);
  ASSERT_EQ(cudaMemcpy(a.data(), first.device_ptr, luma_bytes, cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(b.data(), last.device_ptr, luma_bytes, cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_NE(a, b) << "the first and last frames of the batch are identical";
}

TEST_F(NvdecBackendTest, DecodesFromAThreadOtherThanTheOneThatInitialized) {
  // CUDA driver contexts are thread-local, and the Runtime may schedule start() and compute() on
  // different threads. A backend that binds its context only in initialize() decodes correctly in
  // a single-threaded test and fails with CUDA_ERROR_INVALID_CONTEXT in a real pipeline, so bind
  // on one thread here and decode on another.
  auto backend = mm::make_video_decoder_backend();
  ASSERT_TRUE(backend.has_value());

  auto initialized = (*backend)->initialize(mm::VideoCodec::kH264, kFirstDevice);
  SKIP_IF_NO_DECODE_ENGINE(initialized);

  std::size_t frame_count = 0;
  std::string failure_message;
  std::thread worker([&] {
    auto decoded = (*backend)->decode(bitstream_.data(), bitstream_.size(), 0);
    if (!decoded) {
      failure_message = decoded.error().message;
      return;
    }
    frame_count = decoded->size();
  });
  worker.join();

  EXPECT_TRUE(failure_message.empty()) << failure_message;
  EXPECT_GT(frame_count, 0U);
}

TEST_F(NvdecBackendTest, ReleasesFromAThreadOtherThanTheOneThatInitialized) {
  // Same hazard on the teardown path: cuMemFree needs the context current, and a release() that
  // runs without it leaks every frame buffer without reporting anything.
  auto backend = mm::make_video_decoder_backend();
  ASSERT_TRUE(backend.has_value());

  auto initialized = (*backend)->initialize(mm::VideoCodec::kH264, kFirstDevice);
  SKIP_IF_NO_DECODE_ENGINE(initialized);
  auto decoded = (*backend)->decode(bitstream_.data(), bitstream_.size(), 0);
  ASSERT_TRUE(decoded.has_value()) << decoded.error().message;

  // Destroying the backend on a foreign thread runs release() there.
  std::thread worker([&] { backend->reset(); });
  worker.join();
  EXPECT_EQ(*backend, nullptr);
}

TEST_F(NvdecBackendTest, DecodingBeforeInitializeIsAnError) {
  auto backend = mm::make_video_decoder_backend();
  ASSERT_TRUE(backend.has_value());
  auto decoded = (*backend)->decode(bitstream_.data(), bitstream_.size(), 0);
  EXPECT_FALSE(decoded.has_value());
}

[[nodiscard]] CUcontext current_context() {
  CUcontext context = nullptr;
  EXPECT_EQ(cuCtxGetCurrent(&context), CUDA_SUCCESS);
  return context;
}

TEST_F(NvdecBackendTest, InitializeLeavesTheCallersContextCurrent) {
  // The Runtime's own context may already be current on the thread that calls initialize(). A
  // backend that switches contexts with cuCtxSetCurrent and does not switch back silently changes
  // which device every later driver call on that thread targets.
  //
  // The caller's context is a private one, not the primary context: the backend binds the primary
  // context, so a primary context here would make a leaked switch indistinguishable from none.
  ASSERT_EQ(cuInit(0), CUDA_SUCCESS);
  CUdevice device = 0;
  ASSERT_EQ(cuDeviceGet(&device, kFirstDevice), CUDA_SUCCESS);
  CUcontext caller = nullptr;
  ASSERT_EQ(cuCtxCreate(&caller, nullptr, 0, device), CUDA_SUCCESS);
  ASSERT_EQ(current_context(), caller);

  {
    auto backend = mm::make_video_decoder_backend();
    ASSERT_TRUE(backend.has_value());
    auto initialized = (*backend)->initialize(mm::VideoCodec::kH264, kFirstDevice);
    if (!initialized && initialized.error().code == holoscan::ErrorCode::kNotSupported) {
      static_cast<void>(cuCtxDestroy(caller));
      GTEST_SKIP() << "no decode engine: " << initialized.error().message;
    }
    ASSERT_TRUE(initialized.has_value()) << initialized.error().message;
    EXPECT_EQ(current_context(), caller);

    auto decoded = (*backend)->decode(bitstream_.data(), bitstream_.size(), 0);
    ASSERT_TRUE(decoded.has_value()) << decoded.error().message;
    EXPECT_EQ(current_context(), caller);
  }
  EXPECT_EQ(current_context(), caller);
  static_cast<void>(cuCtxDestroy(caller));
}

TEST_F(NvdecBackendTest, InitializeLeavesAThreadWithoutAContextWithoutOne) {
  // The mirror case: a thread that had no context must not be left holding one.
  CUcontext after = reinterpret_cast<CUcontext>(~std::uintptr_t{0});
  bool skipped = false;
  bool failed = false;
  std::thread worker([&] {
    auto backend = mm::make_video_decoder_backend();
    auto initialized = (*backend)->initialize(mm::VideoCodec::kH264, kFirstDevice);
    skipped =
        !initialized.has_value() && initialized.error().code == holoscan::ErrorCode::kNotSupported;
    failed = !initialized.has_value() && !skipped;
    after = current_context();
  });
  worker.join();
  ASSERT_FALSE(failed) << "backend initialization failed on a thread without a context";
  if (skipped) {
    GTEST_SKIP() << "no decode engine";
  }
  EXPECT_EQ(after, nullptr);
}

TEST_F(NvdecBackendTest, RejectedInitializeLeavesTheCallersContextCurrent) {
  ASSERT_EQ(cuInit(0), CUDA_SUCCESS);
  CUdevice device = 0;
  ASSERT_EQ(cuDeviceGet(&device, kFirstDevice), CUDA_SUCCESS);
  CUcontext caller = nullptr;
  ASSERT_EQ(cuCtxCreate(&caller, nullptr, 0, device), CUDA_SUCCESS);

  auto backend = mm::make_video_decoder_backend();
  ASSERT_TRUE(backend.has_value());
  auto initialized = (*backend)->initialize(mm::VideoCodec::kH264, 1 << 20);
  EXPECT_FALSE(initialized.has_value());
  EXPECT_EQ(current_context(), caller);
  static_cast<void>(cuCtxDestroy(caller));
}

TEST_F(NvdecBackendTest, RejectsADeviceOrdinalThatDoesNotExist) {
  int device_count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);

  for (const int ordinal : {-1, device_count, 1 << 20}) {
    auto backend = mm::make_video_decoder_backend();
    ASSERT_TRUE(backend.has_value());
    auto initialized = (*backend)->initialize(mm::VideoCodec::kH264, ordinal);
    ASSERT_FALSE(initialized.has_value()) << "ordinal " << ordinal << " was accepted";
    EXPECT_EQ(initialized.error().code, holoscan::ErrorCode::kInvalidArgument);
    // The message names the ordinal and the device count so the misconfiguration is findable.
    EXPECT_NE(initialized.error().message.find(std::to_string(ordinal)), std::string::npos)
        << initialized.error().message;
  }
}

TEST_F(NvdecBackendTest, SurfacesLiveOnTheRequestedDevice) {
  int device_count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);

  // A second device is exercised where one exists; on a single-GPU host that run is skipped, not
  // silently counted as passed.
  for (int device = 0; device < std::max(device_count, 2); ++device) {
    if (device >= device_count) {
      GTEST_SKIP() << "only " << device_count << " CUDA device(s); the nonzero-device path is "
                   << "not exercised on this host";
    }
    SCOPED_TRACE("device " + std::to_string(device));
    auto backend = mm::make_video_decoder_backend();
    ASSERT_TRUE(backend.has_value());
    auto initialized = (*backend)->initialize(mm::VideoCodec::kH264, device);
    SKIP_IF_NO_DECODE_ENGINE(initialized);
    auto decoded = (*backend)->decode(bitstream_.data(), bitstream_.size(), 0);
    ASSERT_TRUE(decoded.has_value()) << decoded.error().message;
    ASSERT_FALSE(decoded->empty());

    cudaPointerAttributes attributes{};
    ASSERT_EQ(cudaPointerGetAttributes(&attributes, decoded->front().device_ptr), cudaSuccess);
    EXPECT_EQ(attributes.device, device);
  }
}

TEST_F(NvdecBackendTest, RepacksSurfacesIntoTheModulesLayout) {
  // The decoder's mapped pitch is a driver detail with no documented bound, so the backend repacks
  // into the module's own stride. That is what lets the output pool be sized once from the declared
  // maximum dimensions.
  auto backend = mm::make_video_decoder_backend();
  ASSERT_TRUE(backend.has_value());
  auto initialized = (*backend)->initialize(mm::VideoCodec::kH264, kFirstDevice);
  SKIP_IF_NO_DECODE_ENGINE(initialized);

  auto decoded = (*backend)->decode(bitstream_.data(), bitstream_.size(), 0);
  ASSERT_TRUE(decoded.has_value()) << decoded.error().message;
  ASSERT_FALSE(decoded->empty());

  const auto expected = mm::frame_layout(640U, 480U, 1U);
  const auto bound = mm::frame_layout(640U, 480U, 2U);
  ASSERT_TRUE(expected.has_value());
  ASSERT_TRUE(bound.has_value());
  for (const mm::DecodedSurface& surface : *decoded) {
    ASSERT_EQ(surface.planes.size(), 2U);
    EXPECT_EQ(surface.planes[0].row_stride_bytes, expected->row_stride_bytes);
    EXPECT_EQ(surface.planes[1].row_stride_bytes, expected->row_stride_bytes);
    EXPECT_EQ(surface.planes[0].size_bytes, expected->luma_bytes);
    EXPECT_EQ(surface.planes[1].offset_bytes, expected->luma_bytes);
    EXPECT_EQ(surface.planes[1].size_bytes, expected->chroma_bytes);
    EXPECT_EQ(surface.size_bytes, expected->total_bytes);
    EXPECT_LE(surface.size_bytes, bound->total_bytes);
  }
}

}  // namespace
