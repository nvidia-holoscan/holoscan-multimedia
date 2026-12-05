// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// @file
/// Operator-level coverage for VideoDecoderOp::compute() on a decode-capable host.
///
/// The backend tests drive the codec directly. These run the operator through Graph compilation
/// and Runtime execution with holoscan::testing, so they cover what only the operator does: it
/// consumes packet tensors and emits `ImageT` frames whose tensor lives in device memory.
/// Frames are therefore read back through the snapshot capture, not as values.
///
/// Every stream ends with a zero-length packet, the documented end-of-stream signal. Without it
/// the decoder keeps the last pictures it is holding, which is the contract rather than a loss.

// clang-format off: IncludeBlocks: Regroup would sort <holoscan/...> in among the standard
// library headers, which is the order cpplint's build/include_order check rejects.
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <holoscan/cuda_execution/cuda_green_context.hpp>
#include <holoscan/testing/compile_options.hpp>
#include <holoscan/core/tensor_dtype.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>
#include <holoscan/testing/operator_test_harness.hpp>
#include <video_decoder_op/video_decoder_op.hpp>

#include "functional_test_support.hpp"  // NOLINT(build/include_subdir)
#include "video_decoder_op/detail/codec_backend.hpp"
#include "video_decoder_op/detail/frame_layout.hpp"
// clang-format on

namespace {

namespace mm = holoscan::multimedia;
namespace mmt = holoscan::multimedia::test;
using Image = holoscan::schema::ImageT;
using Snapshot = holoscan::testing::Snapshot<Image>;

constexpr int kFirstDevice = 0;
constexpr int kSecondDevice = 1;
constexpr std::size_t kCaptureCapacity = 128U;

[[nodiscard]] int cuda_device_count() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess ? count : 0;
}

/// What a decode run produced: the captured frames, or why the run failed.
/// Replace every run of whitespace with a single space.
///
/// Diagnostic text is wrapped by the SDK, and the wrap point moves between releases. Matching a
/// phrase against the wrapped form fails for a message the operator emitted correctly, so the
/// capture is normalised once rather than every assertion being written around the line breaks.
/// Collapsed with an explicit loop rather than std::unique. std::unique requires an equivalence
/// relation, and "both characters are whitespace" is not reflexive for a non-whitespace
/// character, so it does not satisfy that contract even where it happens to produce the wanted
/// result.
[[nodiscard]] inline std::string collapse_whitespace(const std::string& text) {
  const auto is_space = [](char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; };
  std::string collapsed;
  collapsed.reserve(text.size());
  bool in_run = false;
  for (const char c : text) {
    if (is_space(c)) {
      if (!in_run) {
        collapsed.push_back(' ');
        in_run = true;
      }
      continue;
    }
    collapsed.push_back(c);
    in_run = false;
  }
  return collapsed;
}

struct DecodeRun {
  std::vector<Snapshot> frames;
  std::string failure;  // Empty when the run succeeded. Whitespace-collapsed; see decode().
  std::string cause;  // Unformatted diagnostic cause text for assertions.
  std::vector<holoscan::DiagnosticMismatch> mismatches;
};

struct DecodeOptions {
  mm::VideoCodec codec = mm::VideoCodec::kH264;
  std::uint32_t max_width = 640U;
  std::uint32_t max_height = 480U;
  int output_device = kFirstDevice;
  /// Append the zero-length end-of-stream packet.
  bool flush = true;
  /// Applied to the fixture before it runs, for tests that place or deploy the operator.
  std::function<void(holoscan::testing::OperatorTestHarness<mm::VideoDecoderOp>&)> configure;
};

[[nodiscard]] DecodeRun decode(const std::vector<mmt::Bytes>& units, const DecodeOptions& options) {
  // The operator takes its configuration as constructor arguments, which create_operator_test
  // forwards. When VideoDecoderOp moves to a parameters struct this becomes a default
  // construction followed by set_params.
  auto test = holoscan::testing::create_operator_test<mm::VideoDecoderOp>(
      options.codec, options.max_width, options.max_height);
  test.set_compile_options(holoscan::testing::strict_compile_options());
  auto packets = mmt::make_packets(units);
  if (options.flush) {
    packets.push_back(mmt::make_packet({}));
  }
  if (packets.empty()) {
    // No samples exist to infer this source's evidence; declare its known host-byte contract.
    test.input_source_tensor_spec(
        "packets", holoscan::TensorOutputSpec{
                       .representation = {.memory_kind = holoscan::MemoryKind::kHost,
                                          .dtype = holoscan::dtype::kUInt8,
                                          .rank = 1U,
                                          .strides = holoscan::TensorStridePolicy::kContiguousOnly},
                       .bounds = holoscan::tensor_bounds(1U),
                       .storage = holoscan::TensorOutputStorage::kPassThrough});
  }
  test.push_many<holoscan::Tensor>("packets", std::move(packets));
  test.output_device("frame", holoscan::DeviceId{options.output_device});
  test.capture_snapshot<Image>("frame", kCaptureCapacity);
  if (options.configure) {
    options.configure(test);
  }

  const auto result = test.run();
  DecodeRun run;
  if (!result.ok()) {
    // Fall through rather than returning: the harness resolves captured snapshots without
    // gating on ok(), so a failed run still has to show that nothing was emitted. Returning
    // here handed the no-output assertion an empty vector this helper had manufactured.
    // Collapse whitespace. SDK 5.1 wraps long diagnostic text across lines, which would otherwise
    // break a contiguous substring match on a message the operator produced correctly.
    run.failure = collapse_whitespace(result.describe_failure());
  }
  for (const auto& diagnostic : result.diagnostics()) {
    if (diagnostic.detail) {
      run.cause += diagnostic.detail->error.message + "\n";
      run.mismatches.insert(run.mismatches.end(), diagnostic.detail->mismatches.begin(),
                            diagnostic.detail->mismatches.end());
    }
  }
  run.frames = result.snapshots<Image>("frame");
  return run;
}

/// Decode `units` with the backend directly and copy every surface to the host, in presentation
/// order. This is the reference the operator's output is compared against: it shares the codec
/// layer, so a difference is attributable to the operator's copy and framing.
[[nodiscard]] std::vector<std::vector<std::byte>> reference_frames(
    const std::vector<mmt::Bytes>& units, mm::detail::VideoCodec codec, int device) {
  std::vector<std::vector<std::byte>> frames;
  auto backend = mm::detail::make_video_decoder_backend();
  if (!backend || !(*backend)->initialize(codec, device)) {
    ADD_FAILURE() << "reference backend could not be initialized";
    return frames;
  }
  const auto collect = [&](const std::uint8_t* data, std::size_t size) {
    auto decoded = (*backend)->decode(data, size, 0);
    if (!decoded) {
      ADD_FAILURE() << "reference decode failed: " << decoded.error().message;
      return;
    }
    for (const mm::detail::DecodedSurface& surface : *decoded) {
      std::vector<std::byte> bytes(surface.size_bytes);
      EXPECT_EQ(cudaMemcpy(bytes.data(), surface.device_ptr, bytes.size(), cudaMemcpyDeviceToHost),
                cudaSuccess);
      frames.push_back(std::move(bytes));
    }
  };
  for (const mmt::Bytes& unit : units) {
    collect(unit.data(), unit.size());
  }
  collect(nullptr, 0U);
  return frames;
}

class VideoDecoderOpFunctionalTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (cuda_device_count() == 0) {
      if (mmt::codec_tests_required()) {
        FAIL() << "codec tests are required but no CUDA device is available";
      }
      GTEST_SKIP() << "no CUDA device available";
    }
  }

  /// Load a bundled bitstream, failing rather than skipping when CTest did not supply the data
  /// directory: a missing path is a wiring defect in this repository, not a property of the
  /// machine.
  [[nodiscard]] static mmt::Bytes load(const std::string& file_name) {
    const std::string path = mmt::bitstream_path(file_name);
    EXPECT_FALSE(path.empty()) << "MULTIMEDIA_TEST_DATA_DIR is not set";
    mmt::Bytes bytes = mmt::read_file(path);
    EXPECT_FALSE(bytes.empty()) << "bitstream is missing or empty: " << path;
    return bytes;
  }
};

/// Check one emitted frame against the layout the module promises for `bytes_per_sample`.
void expect_layout(const Snapshot& frame, std::uint32_t width, std::uint32_t height,
                   holoscan::schema::ImageEncoding encoding, std::uint8_t significant_bits,
                   std::uint32_t bytes_per_sample, int device) {
  const auto layout = mm::detail::frame_layout(width, height, bytes_per_sample);
  ASSERT_TRUE(layout.has_value());

  const Image metadata = frame.metadata();
  EXPECT_EQ(metadata.width, static_cast<std::int32_t>(width));
  EXPECT_EQ(metadata.height, static_cast<std::int32_t>(height));
  EXPECT_EQ(metadata.encoding, encoding);
  EXPECT_EQ(metadata.significant_bits, significant_bits);
  // The bundled streams carry no colour description, so the operator must not invent one. The
  // mapping from signalled primaries and transfer is covered by ColorSpaceTest.
  EXPECT_EQ(metadata.color_space, holoscan::schema::ColorSpace_UNSPECIFIED);

  // The row stride is the module's own 256-byte alignment, not the width in bytes: for both
  // bundled sizes the picture is narrower than the pitch, so a consumer that read rows at the
  // visible width would shear the image.
  EXPECT_GT(layout->row_stride_bytes, width * bytes_per_sample);
  ASSERT_EQ(metadata.plane_layouts.size(), 2U);
  const auto& luma = metadata.plane_layouts[0];
  const auto& chroma = metadata.plane_layouts[1];
  EXPECT_EQ(luma.offset_bytes(), 0U);
  EXPECT_EQ(luma.row_stride_bytes(), layout->row_stride_bytes);
  EXPECT_EQ(luma.size_bytes(), layout->luma_bytes);
  EXPECT_EQ(chroma.offset_bytes(), layout->luma_bytes);
  EXPECT_EQ(chroma.row_stride_bytes(), layout->row_stride_bytes);
  EXPECT_EQ(chroma.size_bytes(), layout->chroma_bytes);

  const auto& pixels = frame.tensor(holoscan::schema::ImageTensorFields::data);
  EXPECT_EQ(pixels.shape(),
            std::vector<std::int64_t>{static_cast<std::int64_t>(layout->total_bytes)});
  EXPECT_EQ(pixels.source_device().device_type, kDLCUDA);
  EXPECT_EQ(pixels.source_device().device_id, device);
}

/// Every emitted frame carries exactly the pixels the backend decoded.
///
/// Check that an emitted frame's plane descriptor is the layout the backend contract defines for
/// these dimensions, and return that layout for addressing the bytes.
///
/// The descriptor cannot be taken on trust for this. A reader that indexes with whatever stride
/// the operator advertises walks the same wrong rows in the frame and in the reference, so a
/// mis-advertised stride compares equal to itself and the test passes. The layout is derived from
/// the fixture's dimensions instead, and the descriptor is asserted against it.
[[nodiscard]] std::optional<mm::detail::FrameLayout> checked_layout(const Snapshot& frame,
                                                                    std::uint32_t width,
                                                                    std::uint32_t height,
                                                                    std::uint32_t bytes_per_sample) {
  const auto expected_layout = mm::detail::frame_layout(width, height, bytes_per_sample);
  EXPECT_TRUE(expected_layout.has_value());
  if (!expected_layout) {
    return std::nullopt;
  }
  const Image metadata = frame.metadata();
  EXPECT_EQ(metadata.plane_layouts.size(), 2U);
  if (metadata.plane_layouts.size() != 2U) {
    return std::nullopt;
  }
  EXPECT_EQ(metadata.plane_layouts[0].offset_bytes(), 0U);
  EXPECT_EQ(metadata.plane_layouts[0].row_stride_bytes(), expected_layout->row_stride_bytes);
  EXPECT_EQ(metadata.plane_layouts[1].offset_bytes(), expected_layout->luma_bytes);
  EXPECT_EQ(metadata.plane_layouts[1].row_stride_bytes(), expected_layout->row_stride_bytes);
  // The extent is checked here and failure is returned rather than recorded, because every caller
  // turns this layout into offsets. A short tensor with a nonfatal mismatch would be read anyway.
  const std::size_t extent = frame.tensor(holoscan::schema::ImageTensorFields::data).bytes().size();
  EXPECT_EQ(extent, expected_layout->total_bytes);
  if (extent != expected_layout->total_bytes) {
    return std::nullopt;
  }
  return expected_layout;
}

/// The visible bytes of a frame, row by row, with the alignment padding dropped.
///
/// Nothing defines what the bytes between the end of a row and the next one hold, and no consumer
/// reads them, so they must not take part in any comparison. Including them lets a repeated
/// picture pass a freshness check on a one-byte difference in memory nobody looks at.
/// Returns nothing when `frame` is shorter than the layout implies. The offsets come from the
/// fixture's dimensions, not from the buffer, so a decoder that emits a short frame would
/// otherwise have its regression diagnosed by a test reading past the allocation. A caller that
/// checked only that two buffers are the same size does not catch it either: both can be short.
[[nodiscard]] std::optional<std::vector<std::byte>> visible_bytes(
    const std::vector<std::byte>& frame, const mm::detail::FrameLayout& layout,
    std::uint32_t width, std::uint32_t height, std::uint32_t bytes_per_sample) {
  const std::size_t row_bytes = std::size_t{width} * bytes_per_sample;
  const std::array<std::uint32_t, 2> plane_rows{height, layout.chroma_height};
  const std::array<std::uint64_t, 2> plane_offsets{0U, layout.luma_bytes};
  if (frame.size() < layout.total_bytes) {
    ADD_FAILURE() << "frame holds " << frame.size() << " bytes, the layout for " << width << "x"
                  << height << " needs " << layout.total_bytes;
    return std::nullopt;
  }
  std::vector<std::byte> visible;
  visible.reserve(row_bytes * (plane_rows[0] + plane_rows[1]));
  for (std::size_t plane = 0; plane < plane_rows.size(); ++plane) {
    for (std::uint32_t row = 0; row < plane_rows[plane]; ++row) {
      const std::size_t start =
          static_cast<std::size_t>(plane_offsets[plane]) + std::size_t{row} * layout.row_stride_bytes;
      if (start + row_bytes > frame.size()) {
        ADD_FAILURE() << "plane " << plane << " row " << row << " ends at " << (start + row_bytes)
                      << ", past the " << frame.size() << " bytes the frame holds";
        return std::nullopt;
      }
      visible.insert(visible.end(), frame.begin() + static_cast<std::ptrdiff_t>(start),
                     frame.begin() + static_cast<std::ptrdiff_t>(start + row_bytes));
    }
  }
  return visible;
}

/// Only the visible bytes of each row are compared, and the layout used to find them comes from
/// the backend's contract rather than from the descriptor under test.
void expect_pixels_match(const std::vector<Snapshot>& frames,
                         const std::vector<std::vector<std::byte>>& reference, std::uint32_t width,
                         std::uint32_t height, std::uint32_t bytes_per_sample) {
  ASSERT_EQ(frames.size(), reference.size());
  for (std::size_t i = 0; i < frames.size(); ++i) {
    const auto& actual = frames[i].tensor(holoscan::schema::ImageTensorFields::data).bytes();
    const auto& expected = reference[i];
    ASSERT_EQ(actual.size(), expected.size()) << "frame " << i;
    const auto layout = checked_layout(frames[i], width, height, bytes_per_sample);
    ASSERT_TRUE(layout.has_value()) << "frame " << i << " has an unexpected plane layout";
    const auto actual_visible = visible_bytes(actual, *layout, width, height, bytes_per_sample);
    const auto expected_visible = visible_bytes(expected, *layout, width, height, bytes_per_sample);
    ASSERT_TRUE(actual_visible.has_value()) << "frame " << i;
    ASSERT_TRUE(expected_visible.has_value()) << "reference frame " << i;
    ASSERT_EQ(*actual_visible, *expected_visible)
        << "frame " << i << " differs from the backend's decode";
  }
}

TEST(AccessUnitSplitterTest, SplitsTheBundledStreamsIntoOneUnitPerPicture) {
  // The drain tests count frames against this, so the splitter is checked on its own first.
  const auto units = [](const std::string& name, bool hevc) {
    const std::string path = mmt::bitstream_path(name);
    EXPECT_FALSE(path.empty()) << "MULTIMEDIA_TEST_DATA_DIR is not set";
    const mmt::Bytes bytes = mmt::read_file(path);
    EXPECT_FALSE(bytes.empty()) << "bitstream is missing or empty: " << path;
    return mmt::split_access_units(bytes, hevc).size();
  };
  EXPECT_EQ(units("test_640x480.h264", false), 60U);
  EXPECT_EQ(units("test_320x240_bframes.h264", false), 30U);
  EXPECT_EQ(units("test_320x240_main10.h265", true), 30U);
}

TEST_F(VideoDecoderOpFunctionalTest, EmitsNv12FramesWithTheDeclaredLayout) {
  REQUIRE_DECODE_ENGINE_OR_SKIP(mm::detail::VideoCodec::kH264, kFirstDevice, "test_640x480.h264");
  const auto units = mmt::split_access_units(load("test_640x480.h264"), false);
  ASSERT_EQ(units.size(), 60U);

  const DecodeRun run = decode(units, {});
  ASSERT_TRUE(run.failure.empty()) << run.failure;
  ASSERT_EQ(run.frames.size(), 60U);
  for (const Snapshot& frame : run.frames) {
    expect_layout(frame, 640U, 480U, holoscan::schema::ImageEncoding_NV12, 0U, 1U, kFirstDevice);
  }
  expect_pixels_match(run.frames,
                      reference_frames(units, mm::detail::VideoCodec::kH264, kFirstDevice), 640U,
                      480U, 1U);
}

TEST_F(VideoDecoderOpFunctionalTest, DrainsEveryFrameOfTheBundledStream) {
  REQUIRE_DECODE_ENGINE_OR_SKIP(mm::detail::VideoCodec::kH264, kFirstDevice, "test_640x480.h264");
  const auto units = mmt::split_access_units(load("test_640x480.h264"), false);
  ASSERT_EQ(units.size(), 60U);

  const DecodeRun run = decode(units, {});
  ASSERT_TRUE(run.failure.empty()) << run.failure;
  ASSERT_EQ(run.frames.size(), 60U);

  // The pattern animates, so a repeated or stale surface shows up as two identical neighbours.
  // Compare the visible bytes only: the row padding is undefined memory, and a one-byte change
  // there would otherwise satisfy this check while every pixel a consumer reads repeated.
  const auto& pixels = holoscan::schema::ImageTensorFields::data;
  // Every frame's descriptor is checked, not just the first: one short frame among sixty is
  // exactly the regression this test exists to catch, and it must not be diagnosed by reading
  // past that frame's allocation.
  std::vector<std::vector<std::byte>> visible;
  visible.reserve(run.frames.size());
  for (std::size_t i = 0; i < run.frames.size(); ++i) {
    const auto layout = checked_layout(run.frames[i], 640U, 480U, 1U);
    ASSERT_TRUE(layout.has_value()) << "frame " << i << " has an unexpected plane layout";
    auto bytes = visible_bytes(run.frames[i].tensor(pixels).bytes(), *layout, 640U, 480U, 1U);
    ASSERT_TRUE(bytes.has_value()) << "frame " << i;
    visible.push_back(*std::move(bytes));
  }
  for (std::size_t i = 1; i < visible.size(); ++i) {
    EXPECT_NE(visible[i], visible[i - 1]) << "frame " << i << " repeats frame " << (i - 1);
  }
}

TEST_F(VideoDecoderOpFunctionalTest, DrainsTheReorderedStreamIncludingItsTail) {
  // B-frames make the decoder hold pictures back, so one packet can complete several frames and
  // the last pictures are only released by the flush. All 30 pictures have to come out, in the
  // order the backend presents them.
  REQUIRE_DECODE_ENGINE_OR_SKIP(mm::detail::VideoCodec::kH264, kFirstDevice, "test_320x240_bframes.h264");
  const auto units = mmt::split_access_units(load("test_320x240_bframes.h264"), false);
  ASSERT_EQ(units.size(), 30U);

  DecodeOptions options;
  options.max_width = 320U;
  options.max_height = 240U;
  const DecodeRun run = decode(units, options);
  ASSERT_TRUE(run.failure.empty()) << run.failure;
  expect_pixels_match(run.frames,
                      reference_frames(units, mm::detail::VideoCodec::kH264, kFirstDevice), 320U,
                      240U, 1U);
  EXPECT_EQ(run.frames.size(), 30U);
}

TEST_F(VideoDecoderOpFunctionalTest, WithoutTheFlushTheDecoderKeepsItsLastPictures) {
  // Documents the end-of-stream contract from the other side: the pictures a decoder still holds
  // are released by the zero-length packet and by nothing else, so a source that forgets it loses
  // them without any error. The reordered stream is used because holding pictures back is what
  // reordering means, so the shortfall does not depend on a driver's latency.
  REQUIRE_DECODE_ENGINE_OR_SKIP(mm::detail::VideoCodec::kH264, kFirstDevice, "test_320x240_bframes.h264");
  const auto units = mmt::split_access_units(load("test_320x240_bframes.h264"), false);

  DecodeOptions options;
  options.max_width = 320U;
  options.max_height = 240U;
  options.flush = false;
  const DecodeRun run = decode(units, options);
  ASSERT_TRUE(run.failure.empty()) << run.failure;
  EXPECT_LT(run.frames.size(), units.size());
  EXPECT_GT(run.frames.size(), 0U);
}

TEST_F(VideoDecoderOpFunctionalTest, EmitsP010FramesForATenBitStream) {
  const auto units = mmt::split_access_units(load("test_320x240_main10.h265"), true);
  ASSERT_EQ(units.size(), 30U);
  REQUIRE_DECODE_ENGINE_OR_SKIP(mm::detail::VideoCodec::kHEVC, kFirstDevice, "test_320x240_main10.h265");

  DecodeOptions options;
  options.codec = mm::VideoCodec::kHEVC;
  options.max_width = 320U;
  options.max_height = 240U;
  const DecodeRun run = decode(units, options);
  ASSERT_TRUE(run.failure.empty()) << run.failure;
  ASSERT_EQ(run.frames.size(), 30U);
  for (const Snapshot& frame : run.frames) {
    // Two bytes per sample, ten of them significant: the container is wider than the precision.
    expect_layout(frame, 320U, 240U, holoscan::schema::ImageEncoding_P010, 10U, 2U, kFirstDevice);
  }
  expect_pixels_match(run.frames,
                      reference_frames(units, mm::detail::VideoCodec::kHEVC, kFirstDevice), 320U,
                      240U, 2U);
}

TEST_F(VideoDecoderOpFunctionalTest, RejectsP010WhenApplicationNarrowsToNv12) {
  REQUIRE_DECODE_ENGINE_OR_SKIP(mm::detail::VideoCodec::kHEVC, kFirstDevice,
                                "test_320x240_main10.h265");
  const auto units = mmt::split_access_units(load("test_320x240_main10.h265"), true);
  DecodeOptions options;
  options.codec = mm::VideoCodec::kHEVC;
  options.max_width = 320U;
  options.max_height = 240U;
  // Key setup: an application promises NV12, but the compressed stream actually decodes as P010.
  options.configure = [](auto& test) {
    test.configure_graph([](auto& view) {
      auto decoder = view.tested_operator();
      view.graph()
          .configure(decoder->frame())
          .produces_field(holoscan::schema::ImageFields::encoding,
                          {holoscan::schema::ImageEncoding_NV12});
    });
  };
  const DecodeRun run = decode(units, options);
  // Key assertion: narrowing is a checked runtime promise, not an unchecked relabeling.
  EXPECT_FALSE(run.failure.empty());
  EXPECT_TRUE(std::any_of(run.mismatches.begin(), run.mismatches.end(), [](const auto& mismatch) {
    return mismatch.field == "encoding" && mismatch.provided == "P010" &&
           mismatch.required == "NV12";
  })) << run.failure;
  EXPECT_TRUE(run.frames.empty());
}

TEST_F(VideoDecoderOpFunctionalTest, RefusesAStreamLargerThanTheDeclaredMaximum) {
  // The output pool is sized once from the declared maxima, so a larger stream is a terminal error
  // and not a silently truncated frame.
  REQUIRE_DECODE_ENGINE_OR_SKIP(mm::detail::VideoCodec::kH264, kFirstDevice, "test_640x480.h264");
  const auto units = mmt::split_access_units(load("test_640x480.h264"), false);

  DecodeOptions options;
  options.max_width = 320U;
  options.max_height = 240U;
  const DecodeRun run = decode(units, options);
  EXPECT_NE(run.cause.find("exceeds the declared maximum"), std::string::npos) << run.failure;
}

// ---------------------------------------------------------------------------------------------
// Multiple devices. CI flows request one GPU, so on those nodes these report as skipped, and the
// skipped count says so; they execute only on a host with a second GPU.
// ---------------------------------------------------------------------------------------------

TEST_F(VideoDecoderOpFunctionalTest, DecodesOnANonDefaultDevice) {
  if (cuda_device_count() < 2) {
    GTEST_SKIP() << "only " << cuda_device_count()
                 << " CUDA device(s); the nondefault-device path is not exercised on this host";
  }
  REQUIRE_DECODE_ENGINE_OR_SKIP(mm::detail::VideoCodec::kH264, kSecondDevice, "test_640x480.h264");
  const auto capability =
      holoscan::query_cuda_green_context_capability(holoscan::DeviceId{kSecondDevice});
  if (!capability) {
    GTEST_SKIP() << "cannot place the operator on device " << kSecondDevice << ": "
                 << capability.error().message;
  }
  const auto units = mmt::split_access_units(load("test_640x480.h264"), false);

  // The decode device is read from where the Runtime places the operator's stream, so the operator
  // is placed on the second device explicitly rather than only its output.
  DecodeOptions options;
  options.output_device = kSecondDevice;
  options.configure = [&](auto& test) {
    auto compile = holoscan::testing::strict_compile_options();
    compile.deployment.bind_cuda_green_context("fixture",
                                               {.device = holoscan::DeviceId{kSecondDevice},
                                                .sm_count = capability->structured_sm_quantum});
    test.set_compile_options(compile);
  };
  const DecodeRun run = decode(units, options);
  ASSERT_TRUE(run.failure.empty()) << run.failure;
  ASSERT_EQ(run.frames.size(), 60U);
  for (const Snapshot& frame : run.frames) {
    expect_layout(frame, 640U, 480U, holoscan::schema::ImageEncoding_NV12, 0U, 1U, kSecondDevice);
  }
}

TEST_F(VideoDecoderOpFunctionalTest, RejectsAnOutputPlacedOnADifferentDevice) {
  if (cuda_device_count() < 2) {
    GTEST_SKIP() << "only " << cuda_device_count()
                 << " CUDA device(s); the device-mismatch path is not exercised on this host";
  }
  REQUIRE_DECODE_ENGINE_OR_SKIP(mm::detail::VideoCodec::kH264, kFirstDevice, "test_640x480.h264");
  const auto units = mmt::split_access_units(load("test_640x480.h264"), false);

  // Left at its default, the operator's stream is on the first device while the output pool is on
  // the second. Bridging that with a cross-device copy would hide the misconfiguration.
  DecodeOptions options;
  options.output_device = kSecondDevice;
  const DecodeRun run = decode(units, options);
  EXPECT_NE(run.cause.find("place the decoder and its output on the same device"),
            std::string::npos)
      << run.failure;
}

// ---------------------------------------------------------------------------------------------
// Session lifecycle. These observe the backend the operator creates through the factory seam.
// ---------------------------------------------------------------------------------------------

/// What the operator did to the backends it created.
struct SessionProbe {
  std::atomic<int> initialize_calls{0};
  std::mutex mutex;
  std::vector<int> devices;
  /// Initialization attempts that fail before one is allowed to succeed.
  int failures_remaining = 0;
};

/// Forwards to a real backend and records, and optionally fails, session opens.
class RecordingBackend final : public mm::detail::VideoDecoderBackend {
 public:
  RecordingBackend(std::unique_ptr<mm::detail::VideoDecoderBackend> inner,
                   std::shared_ptr<SessionProbe> probe)
      : inner_(std::move(inner)), probe_(std::move(probe)) {}

  holoscan::expected<void, holoscan::Error> initialize(mm::detail::VideoCodec codec,
                                                       int device_ordinal) override {
    probe_->initialize_calls.fetch_add(1);
    {
      const std::lock_guard<std::mutex> lock(probe_->mutex);
      probe_->devices.push_back(device_ordinal);
      if (probe_->failures_remaining > 0) {
        --probe_->failures_remaining;
        return holoscan::make_unexpected(
            holoscan::Error{holoscan::ErrorCode::kNotSupported, "injected session open failure"});
      }
    }
    return inner_->initialize(codec, device_ordinal);
  }

  holoscan::expected<std::vector<mm::detail::DecodedSurface>, holoscan::Error> decode(
      const std::uint8_t* data, std::size_t size, std::int64_t timestamp) override {
    return inner_->decode(data, size, timestamp);
  }

  const mm::detail::StreamInfo& stream_info() const noexcept override {
    return inner_->stream_info();
  }

  std::string name() const override { return inner_->name(); }

 private:
  std::unique_ptr<mm::detail::VideoDecoderBackend> inner_;
  std::shared_ptr<SessionProbe> probe_;
};

/// Routes the operator's backends through a RecordingBackend for the guard's lifetime.
class ScopedRecordingFactory {
 public:
  explicit ScopedRecordingFactory(std::shared_ptr<SessionProbe> probe) {
    previous_ = mm::detail::exchange_video_decoder_backend_factory(
        [probe = std::move(
             probe)]() -> holoscan::expected<std::unique_ptr<mm::detail::VideoDecoderBackend>,
                                             holoscan::Error> {
          auto real = mm::detail::make_platform_video_decoder_backend();
          if (!real) {
            return holoscan::make_unexpected(std::move(real).error());
          }
          return std::unique_ptr<mm::detail::VideoDecoderBackend>{
              std::make_unique<RecordingBackend>(std::move(*real), probe)};
        });
  }
  ~ScopedRecordingFactory() {
    static_cast<void>(mm::detail::exchange_video_decoder_backend_factory(std::move(previous_)));
  }
  ScopedRecordingFactory(const ScopedRecordingFactory&) = delete;
  ScopedRecordingFactory& operator=(const ScopedRecordingFactory&) = delete;

 private:
  mm::detail::VideoDecoderBackendFactory previous_;
};

/// Returns a valid surface followed by an invalid one. Used by
/// RejectsAnInvalidLaterSurfaceBeforeEmission.
class InvalidBurstBackend final : public mm::detail::VideoDecoderBackend {
 public:
  explicit InvalidBurstBackend(bool oversized) : oversized_(oversized) {}
  ~InvalidBurstBackend() override {
    if (storage_) static_cast<void>(cudaFree(storage_));
  }
  holoscan::expected<void, holoscan::Error> initialize(mm::detail::VideoCodec, int) override {
    const auto layout = mm::detail::frame_layout(640U, 480U, 1U);
    if (cudaMalloc(&storage_, layout->total_bytes) != cudaSuccess ||
        cudaMemset(storage_, 0, layout->total_bytes) != cudaSuccess) {
      return holoscan::make_unexpected(
          holoscan::Error{holoscan::ErrorCode::kFailure, "synthetic burst allocation failed"});
    }
    return {};
  }
  holoscan::expected<std::vector<mm::detail::DecodedSurface>, holoscan::Error> decode(
      const std::uint8_t*, std::size_t, std::int64_t) override {
    auto make_surface = [&](std::uint32_t width, std::uint32_t height) {
      const auto layout = mm::detail::frame_layout(width, height, 1U);
      mm::detail::DecodedSurface surface;
      surface.device_ptr = storage_;
      surface.width = width;
      surface.height = height;
      surface.size_bytes = layout->total_bytes;
      surface.planes = {
          {0U, static_cast<std::uint32_t>(layout->row_stride_bytes), layout->luma_bytes},
          {layout->luma_bytes, static_cast<std::uint32_t>(layout->row_stride_bytes),
           layout->chroma_bytes}};
      return surface;
    };
    auto first = make_surface(320U, 240U);
    auto second = oversized_ ? make_surface(640U, 480U) : make_surface(320U, 240U);
    if (!oversized_) second.planes[1].offset_bytes = 0U;
    return std::vector<mm::detail::DecodedSurface>{std::move(first), std::move(second)};
  }
  const mm::detail::StreamInfo& stream_info() const noexcept override { return info_; }
  std::string name() const override { return "invalid-burst-test"; }

 private:
  bool oversized_;
  void* storage_ = nullptr;
  mm::detail::StreamInfo info_;
};

/// Installs one synthetic burst backend. Representative test:
/// RejectsAnInvalidLaterSurfaceBeforeEmission.
class ScopedInvalidBurstFactory {
 public:
  explicit ScopedInvalidBurstFactory(bool oversized)
      : previous_(mm::detail::exchange_video_decoder_backend_factory(
            [oversized]() -> holoscan::expected<std::unique_ptr<mm::detail::VideoDecoderBackend>,
                                                holoscan::Error> {
              return std::unique_ptr<mm::detail::VideoDecoderBackend>{
                  std::make_unique<InvalidBurstBackend>(oversized)};
            })) {}
  ~ScopedInvalidBurstFactory() {
    static_cast<void>(mm::detail::exchange_video_decoder_backend_factory(std::move(previous_)));
  }
  ScopedInvalidBurstFactory(const ScopedInvalidBurstFactory&) = delete;
  ScopedInvalidBurstFactory& operator=(const ScopedInvalidBurstFactory&) = delete;

 private:
  mm::detail::VideoDecoderBackendFactory previous_;
};

TEST_F(VideoDecoderOpFunctionalTest, RejectsAnInvalidLaterSurfaceBeforeEmission) {
  // Key setup: the first surface is valid; only the second has overlapping chroma storage.
  const ScopedInvalidBurstFactory backend(false);
  DecodeOptions options;
  options.max_width = 320U;
  options.max_height = 240U;
  options.flush = false;
  const DecodeRun run = decode({{1U}}, options);
  // Key assertions: backend geometry is rejected before any output from this batch is captured.
  EXPECT_NE(run.cause.find("planes disagree"), std::string::npos) << run.failure;
  EXPECT_TRUE(run.frames.empty());
}

TEST_F(VideoDecoderOpFunctionalTest, RejectsAnOversizedLaterSurfaceBeforeEmission) {
  // Key setup: an in-bounds surface precedes a larger sequence's surface in one decode result.
  const ScopedInvalidBurstFactory backend(true);
  DecodeOptions options;
  options.max_width = 320U;
  options.max_height = 240U;
  options.flush = false;
  const DecodeRun run = decode({{1U}}, options);
  EXPECT_NE(run.cause.find("exceeds the declared maximum"), std::string::npos) << run.failure;
  EXPECT_TRUE(run.frames.empty());
}

TEST_F(VideoDecoderOpFunctionalTest, OpensNoSessionUntilAPacketArrives) {
  REQUIRE_DECODE_ENGINE_OR_SKIP(mm::detail::VideoCodec::kH264, kFirstDevice, "test_640x480.h264");
  auto probe = std::make_shared<SessionProbe>();
  const ScopedRecordingFactory recording(probe);

  DecodeOptions options;
  options.flush = false;
  const DecodeRun run = decode({}, options);
  ASSERT_TRUE(run.failure.empty()) << run.failure;
  EXPECT_TRUE(run.frames.empty());
  // The session is acquired by the first compute(), not by construction, setup or start, so an
  // operator that never receives a packet never claims a decode engine.
  EXPECT_EQ(probe->initialize_calls.load(), 0);
}

TEST_F(VideoDecoderOpFunctionalTest, OpensOneSessionOnTheDeviceItsOutputIsPlacedOn) {
  REQUIRE_DECODE_ENGINE_OR_SKIP(mm::detail::VideoCodec::kH264, kFirstDevice, "test_640x480.h264");
  auto probe = std::make_shared<SessionProbe>();
  const ScopedRecordingFactory recording(probe);
  const auto units = mmt::split_access_units(load("test_640x480.h264"), false);

  const DecodeRun run = decode(units, {});
  ASSERT_TRUE(run.failure.empty()) << run.failure;
  EXPECT_EQ(run.frames.size(), 60U);
  // One session serves the whole stream, and it is opened on the device placement chose.
  EXPECT_EQ(probe->initialize_calls.load(), 1);
  const std::lock_guard<std::mutex> lock(probe->mutex);
  EXPECT_EQ(probe->devices, std::vector<int>{kFirstDevice});
}

TEST_F(VideoDecoderOpFunctionalTest, ReportsAFailedSessionOpenAndEmitsNothing) {
  // A decode engine that cannot be opened has to end the run with the backend's own reason, not
  // a silent run that decodes nothing. Whether a later compute() on the same instance would retry
  // is not observable here: the Runtime treats a failed compute() as terminal for the run, and a
  // fresh run constructs a fresh operator.
  REQUIRE_DECODE_ENGINE_OR_SKIP(mm::detail::VideoCodec::kH264, kFirstDevice, "test_640x480.h264");
  auto probe = std::make_shared<SessionProbe>();
  probe->failures_remaining = 1;
  const ScopedRecordingFactory recording(probe);
  const auto units = mmt::split_access_units(load("test_640x480.h264"), false);

  const DecodeRun run = decode(units, {});
  EXPECT_NE(run.cause.find("injected session open failure"), std::string::npos) << run.failure;
  EXPECT_TRUE(run.frames.empty());
  EXPECT_EQ(probe->initialize_calls.load(), 1);
}

}  // namespace
