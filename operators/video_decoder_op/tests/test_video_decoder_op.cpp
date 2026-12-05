// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// @file
/// Construction and declaration coverage for VideoDecoderOp.
///
/// These assertions need no GPU and no bitstream: they check the operator's declared shape,
/// which is the part a consumer wires against. Hardware decode is covered separately in
/// test_nvdec_backend.cpp under the "codec" label.

// clang-format off: IncludeBlocks: Regroup would sort <holoscan/...> in among the standard
// library headers, which is the order cpplint's build/include_order check rejects.
#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <exception>
#include <string>
#include <utility>

#include <holoscan/testing/compile_options.hpp>
#include <holoscan/core/compile.hpp>
#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/execution_plan.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/port.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/core/tensor_contract.hpp>
#include <holoscan/time/realtime_clock.hpp>
#include <video_decoder_op/detail/bit_depth.hpp>
#include <video_decoder_op/detail/codec_backend.hpp>
#include <video_decoder_op/detail/color_space.hpp>
#include <video_decoder_op/detail/frame_layout.hpp>
#include <video_decoder_op/detail/sequence_format.hpp>
#include <video_decoder_op/video_decoder_op.hpp>
// clang-format on

namespace {

namespace mm = holoscan::multimedia;

TEST(VideoDecoderOpTest, RetainsItsConstructionArguments) {
  mm::VideoDecoderOp decoder{mm::VideoCodec::kH264, 1920U, 1080U};
  EXPECT_EQ(decoder.codec(), mm::VideoCodec::kH264);
  EXPECT_EQ(decoder.max_width(), 1920U);
  EXPECT_EQ(decoder.max_height(), 1080U);
}

TEST(VideoDecoderOpTest, SupportsHevc) {
  mm::VideoDecoderOp decoder{mm::VideoCodec::kHEVC, 3840U, 2160U};
  EXPECT_EQ(decoder.codec(), mm::VideoCodec::kHEVC);
  EXPECT_EQ(decoder.max_width(), 3840U);
  EXPECT_EQ(decoder.max_height(), 2160U);
}

TEST(VideoDecoderOpTest, ExposesBothPorts) {
  mm::VideoDecoderOp decoder{mm::VideoCodec::kH264, 640U, 480U};
  // The accessors are what a graph wires against, so they must be reachable on both a mutable
  // and a const operator and must name the same port objects in each case.
  const mm::VideoDecoderOp& const_decoder = decoder;
  EXPECT_EQ(&decoder.packets(), &const_decoder.packets());
  EXPECT_EQ(&decoder.frame(), &const_decoder.frame());
}

/// Emits nothing; exists to declare the layout of the packets a decoder would be connected to.
class PacketSourceOp final : public holoscan::Operator<> {
 public:
  explicit PacketSourceOp(bool strided) : strided_(strided) {}

  holoscan::Output<holoscan::Tensor> packets;

  void setup(holoscan::OperatorSpec& spec) override {
    holoscan::TensorOutputSpec output{
        .representation = {.memory_kind = holoscan::MemoryKind::kHost,
                           .dtype = DLDataType{kDLUInt, 8U, 1U},
                           .rank = 1U,
                           .strides = holoscan::TensorStridePolicy::kContiguousOnly},
        .storage = holoscan::TensorOutputStorage::kRuntimePool,
    };
    if (strided_) {
      // A bounded view over interleaved storage: every other byte belongs to someone else.
      const std::array<std::int64_t, 1> max_shape{4096};
      const std::array<std::uint64_t, 1> max_strides{2};
      output.representation.strides = holoscan::TensorStridePolicy::kBoundedStrided;
      // The byte span is stated outright: shape times stride is 8192 bytes. Newer SDK revisions
      // require it for a runtime-pool output instead of deriving it, and that check would
      // otherwise refuse this producer before the layout comparison this test is about.
      output.bounds = holoscan::tensor_bounds(
          max_shape, holoscan::TensorBoundsOptions{.max_byte_span = 8192U,
                                                   .max_abs_byte_strides = max_strides});
    } else {
      output.bounds = holoscan::tensor_bounds(4096U);
    }
    spec.output(packets, "packets").produces_tensor(output);
  }

  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnClock{.period = std::chrono::milliseconds{1}});
    return result;
  }

  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext&) override {
    return {};
  }

 private:
  bool strided_;
};

/// Build and compile `source -> decoder`. Throws if the graph refuses the connection; returns
/// whether the compiled plan was admitted otherwise.
[[nodiscard]] bool compiles_with_packet_layout(bool strided) {
  holoscan::Graph graph{"packet-layout"};
  const auto source = graph.op<PacketSourceOp>("source", strided);
  const auto decoder = graph.op<mm::VideoDecoderOp>("decoder", mm::VideoCodec::kH264, 640U, 480U);
  graph.add_flow(source->packets, decoder->packets());
  graph.partition("pipeline").include_all();
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));

  auto options = holoscan::testing::strict_compile_options();
  options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
      .operator_path = "decoder", .output_port = "frame", .device = holoscan::DeviceId{0}});
  return holoscan::compile(graph, std::move(options)).ok();
}

TEST(VideoDecoderOpTest, AdmitsContiguousPackets) {
  // The control for the next test: without it a refusal could come from anything else in the
  // graph, and the test would pass for the wrong reason.
  EXPECT_TRUE(compiles_with_packet_layout(false));
}

TEST(VideoDecoderOpTest, RefusesStridedPackets) {
  // The parser reads data() and nbytes() as one packed byte range. A strided view would send
  // alternating payload and padding bytes, so the input contract has to refuse it when the graph
  // is built, before the decoder is ever entered.
  try {
    static_cast<void>(compiles_with_packet_layout(true));
    FAIL() << "a strided packet producer was connected to the decoder";
  } catch (const std::exception& error) {
    EXPECT_NE(std::string(error.what()).find("GRAPH_TENSOR_LAYOUT_EDGE_CONFLICT"),
              std::string::npos)
        << error.what();
  }
}

TEST(BitDepthTest, AcceptsTheDepthsTheOutputFormatsCanCarry) {
  // NV12 holds 8-bit samples and P010 holds 10-bit ones. Those are the only two the decoder emits.
  EXPECT_FALSE(mm::detail::unsupported_bit_depth(0U, 0U).has_value());
  EXPECT_FALSE(mm::detail::unsupported_bit_depth(2U, 2U).has_value());
}

TEST(BitDepthTest, RejectsDepthsTheOutputFormatsCannotCarry) {
  // Anything above 8 bits used to be relabelled as 10-bit P010, so a 12-bit stream came out
  // described as having less precision than it was decoded with.
  for (const unsigned int minus8 : {1U, 3U, 4U, 8U}) {
    const auto reason = mm::detail::unsupported_bit_depth(minus8, minus8);
    ASSERT_TRUE(reason.has_value()) << (minus8 + 8U) << "-bit was accepted";
    EXPECT_NE(reason->find(std::to_string(minus8 + 8U) + "-bit"), std::string::npos) << *reason;
  }
}

TEST(BitDepthTest, RejectsLumaAndChromaOfDifferentDepths) {
  // The surface formats assume one depth for every plane.
  const auto reason = mm::detail::unsupported_bit_depth(0U, 2U);
  ASSERT_TRUE(reason.has_value());
  EXPECT_NE(reason->find("8-bit"), std::string::npos) << *reason;
  EXPECT_NE(reason->find("10-bit"), std::string::npos) << *reason;
}

// H.273 codes used below: primaries 1 = BT.709, 6 = BT.601, 9 = BT.2020; transfer 1 = BT.709,
// 2 = unspecified, 14 and 15 = BT.2020 10- and 12-bit, 16 = SMPTE ST 2084 (PQ), 18 = ARIB STD-B67
// (HLG).
using mm::detail::SurfaceColorSpace;
using mm::detail::to_color_space;

TEST(ColorSpaceTest, KeepsHdrTransferWithBt2020Primaries) {
  // Primaries alone cannot tell SDR from HDR. Labelling PQ or HLG as plain REC2020 gives a
  // consumer the wrong transfer function for unchanged pixel values.
  EXPECT_EQ(to_color_space(9U, 16U, true), SurfaceColorSpace::kRec2020Pq);
  EXPECT_EQ(to_color_space(9U, 18U, true), SurfaceColorSpace::kRec2020Hlg);
}

TEST(ColorSpaceTest, MapsSdrBt2020ToTheBt2020Transfer) {
  for (const unsigned char transfer : {1U, 14U, 15U}) {
    EXPECT_EQ(to_color_space(9U, transfer, true), SurfaceColorSpace::kRec2020)
        << "transfer " << static_cast<int>(transfer);
  }
}

TEST(ColorSpaceTest, DoesNotGuessWhenTheTransferIsNotStated) {
  // The schema's REC2020 asserts the BT.2020 transfer function. A stream that does not say which
  // transfer it uses has not told us that, so it stays unspecified.
  EXPECT_EQ(to_color_space(9U, 2U, true), SurfaceColorSpace::kUnspecified);
  EXPECT_EQ(to_color_space(9U, 8U, true), SurfaceColorSpace::kUnspecified);
}

TEST(ColorSpaceTest, DoesNotLabelHdrTransferOnOtherPrimaries) {
  // The schema has no value for PQ or HLG with BT.709 or BT.601 primaries.
  EXPECT_EQ(to_color_space(1U, 16U, true), SurfaceColorSpace::kUnspecified);
  EXPECT_EQ(to_color_space(6U, 18U, true), SurfaceColorSpace::kUnspecified);
}

TEST(ColorSpaceTest, KeepsTheExistingSdrMappings) {
  EXPECT_EQ(to_color_space(1U, 1U, true), SurfaceColorSpace::kRec709);
  EXPECT_EQ(to_color_space(6U, 6U, true), SurfaceColorSpace::kRec601);
  EXPECT_EQ(to_color_space(5U, 2U, true), SurfaceColorSpace::kRec601);
  EXPECT_EQ(to_color_space(7U, 7U, true), SurfaceColorSpace::kRec601);
}

TEST(ColorSpaceTest, IsUnspecifiedWithoutASignal) {
  EXPECT_EQ(to_color_space(9U, 16U, false), SurfaceColorSpace::kUnspecified);
  EXPECT_EQ(to_color_space(1U, 1U, false), SurfaceColorSpace::kUnspecified);
}

using mm::detail::frame_layout;
using mm::detail::kRowAlignmentBytes;

TEST(FrameLayoutTest, AlignsRowsAndPlacesChromaAfterLuma) {
  const auto layout = frame_layout(640U, 480U, 1U);
  ASSERT_TRUE(layout.has_value());
  EXPECT_EQ(layout->row_stride_bytes, 768U);  // 640 bytes rounded up to the 256-byte alignment.
  EXPECT_EQ(layout->row_stride_bytes % kRowAlignmentBytes, 0U);
  EXPECT_EQ(layout->luma_bytes, 768U * 480U);
  EXPECT_EQ(layout->chroma_bytes, 768U * 240U);
  EXPECT_EQ(layout->total_bytes, layout->luma_bytes + layout->chroma_bytes);
}

TEST(FrameLayoutTest, TenBitSamplesTakeTwoBytes) {
  const auto layout = frame_layout(1920U, 1080U, 2U);
  ASSERT_TRUE(layout.has_value());
  EXPECT_EQ(layout->row_stride_bytes, 3840U);  // 1920 * 2 is already a multiple of 256.
  EXPECT_EQ(layout->luma_bytes, 3840U * 1080U);
  EXPECT_EQ(layout->chroma_bytes, 3840U * 540U);
}

TEST(FrameLayoutTest, OddDimensionsRoundTheChromaPlaneUp) {
  // 4:2:0 chroma covers every luma row and column: an odd height keeps its last chroma row, and
  // an odd width keeps the chroma pair that spans its last column.
  const auto layout = frame_layout(641U, 479U, 1U);
  ASSERT_TRUE(layout.has_value());
  EXPECT_EQ(layout->chroma_height, 240U);
  EXPECT_GE(layout->row_stride_bytes, 642U);
  EXPECT_EQ(layout->chroma_bytes, layout->row_stride_bytes * 240U);
}

TEST(FrameLayoutTest, EveryFrameWithinTheMaximaFitsTheMaximumBound) {
  // The output pool is sized once from the declared maxima, so no frame at or below them, at
  // either sample size, may need more bytes than that bound.
  const std::uint32_t max_width = 1920U;
  const std::uint32_t max_height = 1080U;
  const auto bound = frame_layout(max_width, max_height, 2U);
  ASSERT_TRUE(bound.has_value());
  for (std::uint32_t width = 2U; width <= max_width; width += 37U) {
    for (std::uint32_t height = 2U; height <= max_height; height += 41U) {
      for (const std::uint32_t bytes_per_sample : {1U, 2U}) {
        const auto layout = frame_layout(width, height, bytes_per_sample);
        ASSERT_TRUE(layout.has_value());
        EXPECT_LE(layout->total_bytes, bound->total_bytes)
            << width << "x" << height << " at " << bytes_per_sample << " byte(s)";
      }
    }
  }
}

TEST(FrameLayoutTest, RefusesDimensionsWhoseByteCountOverflows) {
  EXPECT_FALSE(frame_layout(0xFFFFFFFFU, 0xFFFFFFFFU, 2U).has_value());
  EXPECT_FALSE(frame_layout(0xFFFFFFFFU, 0xFFFFFFFFU, 1U).has_value());
  EXPECT_TRUE(frame_layout(7680U, 4320U, 2U).has_value());
}

using mm::detail::sequence_format;

/// A 1080p progressive H.264 sequence: coded height 1088, displayed height 1080.
CUVIDEOFORMAT baseline_sequence() {
  CUVIDEOFORMAT format{};
  format.codec = cudaVideoCodec_H264;
  format.chroma_format = cudaVideoChromaFormat_420;
  format.bit_depth_luma_minus8 = 0;
  format.coded_width = 1920U;
  format.coded_height = 1088U;
  format.display_area = {0, 0, 1920, 1080};
  format.progressive_sequence = 1U;
  format.min_num_decode_surfaces = 4U;
  return format;
}

TEST(SequenceFormatTest, TreatsARepeatedHeaderAsUnchanged) {
  // Encoders repeat SPS/PPS at every IDR, so this is the common case, and it must stay cheap.
  EXPECT_EQ(sequence_format(baseline_sequence()), sequence_format(baseline_sequence()));
}

TEST(SequenceFormatTest, NoticesACropOnlyChange) {
  // The coded height stays 1088 while the displayed height goes from 1080 to 1088. The decoder
  // was created with the old display rectangle, so keeping it would produce the wrong surface.
  CUVIDEOFORMAT changed = baseline_sequence();
  changed.display_area.bottom = 1088;
  EXPECT_NE(sequence_format(changed), sequence_format(baseline_sequence()));

  changed = baseline_sequence();
  changed.display_area.left = 8;
  EXPECT_NE(sequence_format(changed), sequence_format(baseline_sequence()));
}

TEST(SequenceFormatTest, NoticesASurfaceCountOnlyChange) {
  // A larger reference requirement leaves the old decoder's pool too small.
  CUVIDEOFORMAT changed = baseline_sequence();
  changed.min_num_decode_surfaces = 8U;
  EXPECT_NE(sequence_format(changed), sequence_format(baseline_sequence()));
}

TEST(SequenceFormatTest, NoticesAScanModeOnlyChange) {
  // Progressive and interlaced sequences are created with different deinterlacing modes.
  CUVIDEOFORMAT changed = baseline_sequence();
  changed.progressive_sequence = 0U;
  EXPECT_NE(sequence_format(changed), sequence_format(baseline_sequence()));
}

TEST(SequenceFormatTest, NoticesEveryOtherCreationField) {
  CUVIDEOFORMAT changed = baseline_sequence();
  changed.coded_width = 1280U;
  EXPECT_NE(sequence_format(changed), sequence_format(baseline_sequence()));
  changed = baseline_sequence();
  changed.coded_height = 720U;
  EXPECT_NE(sequence_format(changed), sequence_format(baseline_sequence()));
  changed = baseline_sequence();
  changed.chroma_format = cudaVideoChromaFormat_444;
  EXPECT_NE(sequence_format(changed), sequence_format(baseline_sequence()));
  changed = baseline_sequence();
  changed.bit_depth_luma_minus8 = 2U;
  EXPECT_NE(sequence_format(changed), sequence_format(baseline_sequence()));
  changed = baseline_sequence();
  changed.codec = cudaVideoCodec_HEVC;
  EXPECT_NE(sequence_format(changed), sequence_format(baseline_sequence()));
}

}  // namespace
