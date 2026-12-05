// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// clang-format off: keep third-party headers outside the standard include group.
#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <ostream>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/time/realtime_clock.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/tensor_dtype.hpp>
#include <holoscan/testing/compile_options.hpp>
#include <video_decoder_op/video_decoder_op.hpp>
#include <video_encoder_op/video_encoder_op.hpp>
// clang-format on

namespace {
namespace mm = holoscan::multimedia;
namespace schema = holoscan::schema;

constexpr std::uint32_t kWidth = 320U;
constexpr std::uint32_t kHeight = 240U;

/// Declaration-only packet producer. Representative test: RejectsDevicePackets.
class PacketDeclaration final : public holoscan::Operator<> {
 public:
  PacketDeclaration(holoscan::MemoryKind memory, DLDataType dtype, std::uint32_t rank)
      : memory_(memory), dtype_(dtype), rank_(rank) {}
  holoscan::Output<holoscan::Tensor> packets;
  void setup(holoscan::OperatorSpec& spec) override {
    spec.output(packets, "packets")
        .produces_tensor(holoscan::TensorOutputSpec{
            .representation = {.memory_kind = memory_,
                               .dtype = dtype_,
                               .rank = rank_,
                               .strides = holoscan::TensorStridePolicy::kContiguousOnly},
            .bounds = holoscan::tensor_bounds(4096U),
            .storage = holoscan::TensorOutputStorage::kRuntimePool});
  }
  holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnClock{.period = std::chrono::milliseconds{1}});
    return result;
  }
  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext&) override {
    return {};
  }

 private:
  holoscan::MemoryKind memory_;
  DLDataType dtype_;
  std::uint32_t rank_;
};

/// Decoded-Image consumer that accepts every decoder field value except, optionally, P010.
/// Representative tests: AcceptsBothDecoderEncodingsUnderStrictEvidence and
/// RejectsBroadDecoderPromiseForNv12ConsumerEvenUnderWarn.
class ImageConsumer final : public holoscan::Operator<> {
 public:
  explicit ImageConsumer(bool nv12_only) : nv12_only_(nv12_only) {}
  holoscan::Input<schema::ImageT> frame;
  void setup(holoscan::OperatorSpec& spec) override {
    auto& input = spec.input(frame, "frame");
    input.tensor_field(schema::ImageTensorFields::data)
        .expects_tensor(holoscan::TensorInputSpec{
            .representation = {.memory_kind = holoscan::MemoryKind::kCudaDevice,
                               .dtype = holoscan::dtype::kUInt8,
                               .rank = 1U}});
    if (nv12_only_) {
      input.expects_field(schema::ImageFields::encoding, {schema::ImageEncoding_NV12});
    } else {
      input.expects_field(schema::ImageFields::encoding,
                          {schema::ImageEncoding_NV12, schema::ImageEncoding_P010});
    }
    input
        .expects_field(schema::ImageFields::color_space,
                       {schema::ColorSpace_UNSPECIFIED, schema::ColorSpace_REC601,
                        schema::ColorSpace_REC709, schema::ColorSpace_REC2020,
                        schema::ColorSpace_REC2020_PQ, schema::ColorSpace_REC2020_HLG})
        .expects_field(schema::ImageFields::color_range, {schema::ColorRange_UNSPECIFIED})
        .expects_field(schema::ImageFields::chroma_location, {schema::ChromaLocation_UNSPECIFIED});
  }
  holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnEach{frame});
    return result;
  }
  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext&) override {
    return {};
  }

 private:
  bool nv12_only_;
};

/// How an ImageDeclaration lays out its rank-one or pitched two-dimensional carrier.
enum class CarrierShape : std::uint8_t {
  kFlat,     ///< Rank-one contiguous bytes, as VideoDecoderOp emits.
  kPitched,  ///< Rank-two rows padded to a 512-byte pitch.
};

/// Image carrier producer with optional encoding evidence. Representative tests:
/// MissingEncodingEvidenceRejectsUnderStrictPolicy and EncoderAcceptsPitchedRankTwoStorage.
class ImageDeclaration final : public holoscan::Operator<> {
 public:
  ImageDeclaration(holoscan::MemoryKind memory, DLDataType dtype,
                   std::optional<schema::ImageEncoding> encoding,
                   CarrierShape shape = CarrierShape::kFlat)
      : memory_(memory), dtype_(dtype), encoding_(encoding), shape_(shape) {}
  holoscan::Output<schema::ImageT> frame;
  void setup(holoscan::OperatorSpec& spec) override {
    auto output = spec.output(frame, "frame").tensor_field(schema::ImageTensorFields::data);
    if (shape_ == CarrierShape::kPitched) {
      output.produces_tensor(holoscan::TensorOutputSpec{
          .representation = {.memory_kind = memory_,
                             .dtype = dtype_,
                             .rank = 2U,
                             .strides = holoscan::TensorStridePolicy::kBoundedStrided},
          .bounds =
              holoscan::tensor_bounds(kPitchedShape, {.max_abs_byte_strides = kPitchedStrides}),
          .storage = holoscan::TensorOutputStorage::kRuntimePool});
    } else {
      output.produces_tensor(holoscan::TensorOutputSpec{
          .representation = {.memory_kind = memory_, .dtype = dtype_, .rank = 1U},
          .bounds = holoscan::tensor_bounds(1048576U),
          .storage = holoscan::TensorOutputStorage::kRuntimePool});
    }
    if (encoding_) {
      output.produces_field(schema::ImageFields::encoding, {*encoding_});
    }
  }
  holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnClock{.period = std::chrono::milliseconds{1}});
    return result;
  }
  holoscan::expected<void, holoscan::Error> compute(holoscan::ExecutionContext&) override {
    return {};
  }

 private:
  // NV12 rows: luma height plus half-height chroma, padded to a 512-byte row pitch.
  static constexpr std::array<std::int64_t, 2> kPitchedShape{kHeight * 3U / 2U, kWidth};
  static constexpr std::array<std::uint64_t, 2> kPitchedStrides{512U, 1U};

  holoscan::MemoryKind memory_;
  DLDataType dtype_;
  std::optional<schema::ImageEncoding> encoding_;
  CarrierShape shape_;
};

/// Where and why a declaration-only graph was refused, or that it was admitted.
///
/// Composition refuses a known conflict from add_flow() with a thrown, token-prefixed message.
/// Compilation reports missing evidence and other plan errors as structured diagnostics. Each
/// rejection test names the token, the connection, and the field it expects, so an unrelated
/// failure (a placement, clock, or port-name regression) cannot pass as the intended one.
struct ContractOutcome {
  bool admitted = false;
  std::vector<std::string> tokens;                       ///< Error tokens, from either stage.
  std::vector<std::string> warnings;                     ///< Compile warning tokens.
  std::vector<holoscan::DiagnosticMismatch> mismatches;  ///< Structured compile evidence.
  std::string report;  ///< Rendered composition message or compile report.

  [[nodiscard]] bool has_token(std::string_view token) const { return contains(tokens, token); }
  [[nodiscard]] bool has_warning(std::string_view token) const { return contains(warnings, token); }

  /// True when the rejection names this field with these provided and required values.
  [[nodiscard]] bool has_mismatch(std::string_view field, std::string_view provided,
                                  std::string_view required) const {
    for (const auto& mismatch : mismatches) {
      if (mismatch.field == field && mismatch.provided == provided &&
          mismatch.required == required) {
        return true;
      }
    }
    // Composition errors carry the same evidence in their message, one "; field: ..." each.
    const std::string rendered = "; " + std::string(field) + ": provided=" + std::string(provided) +
                                 ", required=" + std::string(required);
    return report.find(rendered) != std::string::npos;
  }

  [[nodiscard]] bool mentions(std::string_view text) const {
    return report.find(text) != std::string::npos;
  }

 private:
  [[nodiscard]] static bool contains(const std::vector<std::string>& values,
                                     std::string_view value) {
    for (const auto& entry : values) {
      if (entry == value) return true;
    }
    return false;
  }
};

std::ostream& operator<<(std::ostream& stream, const ContractOutcome& outcome) {
  return stream << (outcome.admitted ? "admitted" : "rejected") << "\n" << outcome.report;
}

/// Tokens a composition-time connection refusal can carry. Any other exception propagates.
constexpr std::array<std::string_view, 3> kCompositionTokens{
    "GRAPH_TENSOR_LAYOUT_EDGE_CONFLICT", "GRAPH_TENSOR_FIELD_LAYOUT_EDGE_CONFLICT",
    "GRAPH_FIELD_EDGE_CONFLICT"};

/// Compose with `build`, which returns the compile options, then compile without running CUDA.
template <typename Build>
ContractOutcome compile_outcome(std::string_view name, Build&& build) {
  ContractOutcome outcome;
  holoscan::Graph graph{std::string(name)};
  holoscan::CompileOptions options;
  try {
    options = std::forward<Build>(build)(graph);
  } catch (const holoscan::RuntimeError& error) {
    outcome.report = error.what();
    for (const std::string_view token : kCompositionTokens) {
      if (outcome.report.find(std::string(token) + ":") != std::string::npos) {
        outcome.tokens.emplace_back(token);
      }
    }
    if (outcome.tokens.empty()) throw;
    return outcome;
  }
  graph.partition("pipeline").include_all();
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));
  const auto plan = holoscan::compile(graph, std::move(options));
  outcome.admitted = plan.ok();
  for (const holoscan::Diagnostic& diagnostic : plan.diagnostics()) {
    if (diagnostic.severity != holoscan::DiagnosticSeverity::kError) {
      outcome.warnings.push_back(diagnostic.token);
      continue;
    }
    outcome.tokens.push_back(diagnostic.token);
    if (diagnostic.detail) {
      outcome.mismatches.insert(outcome.mismatches.end(), diagnostic.detail->mismatches.begin(),
                                diagnostic.detail->mismatches.end());
    }
  }
  outcome.report = holoscan::format_diagnostics(plan.diagnostics(), plan.graph());
  return outcome;
}

/// Options for decoder_graph(). The defaults describe a valid host packet source and a
/// consumer that accepts the decoder's full encoding family under strict evidence.
struct DecoderGraphOptions {
  bool narrow_to_nv12 = false;  ///< Application narrowing of decoder.frame's encoding.
  bool nv12_only_sink = false;  ///< Sink accepts NV12 alone rather than {NV12, P010}.
  bool warn_missing_fields = false;
  holoscan::MemoryKind packet_memory = holoscan::MemoryKind::kHost;
  DLDataType packet_dtype = holoscan::dtype::kUInt8;
  std::uint32_t packet_rank = 1U;
};

// Graph topology:
//   source.packets --[host uint8 rank-1]--> decoder.packets
//   decoder.frame --[CUDA uint8 rank-1 Image, {NV12, P010} or narrowed NV12]--> sink.frame
// Variants: packet memory/dtype/rank, an application NV12 narrowing on decoder.frame, and a
// sink that accepts either the whole family or NV12 alone.
ContractOutcome decoder_graph(const DecoderGraphOptions& config = {}) {
  return compile_outcome("decoder-contract", [&](holoscan::Graph& graph) {
    auto source = graph.op<PacketDeclaration>("source", config.packet_memory, config.packet_dtype,
                                              config.packet_rank);
    auto decoder = graph.op<mm::VideoDecoderOp>("decoder", mm::VideoCodec::kH264, kWidth, kHeight);
    auto sink = graph.op<ImageConsumer>("sink", config.nv12_only_sink);
    graph.add_flow(source->packets, decoder->packets());
    if (config.narrow_to_nv12) {
      graph.configure(decoder->frame())
          .produces_field(schema::ImageFields::encoding, {schema::ImageEncoding_NV12});
    }
    graph.add_flow(decoder->frame(), sink->frame);
    auto options = holoscan::testing::strict_compile_options();
    if (config.warn_missing_fields) {
      options.missing_field_evidence = holoscan::MissingEvidencePolicy::kWarn;
    }
    options.deployment.bind_tensor_output_device(
        {.operator_path = "decoder", .output_port = "frame", .device = holoscan::DeviceId{0}});
    if (config.packet_memory == holoscan::MemoryKind::kCudaDevice) {
      options.deployment.bind_tensor_output_device(
          {.operator_path = "source", .output_port = "packets", .device = holoscan::DeviceId{0}});
    }
    return options;
  });
}

/// Options for encoder_graph(). The defaults describe a valid CUDA NV12 producer.
struct EncoderGraphOptions {
  holoscan::MemoryKind memory = holoscan::MemoryKind::kCudaDevice;
  DLDataType dtype = holoscan::dtype::kUInt8;
  std::optional<schema::ImageEncoding> encoding = schema::ImageEncoding_NV12;
  CarrierShape shape = CarrierShape::kFlat;
  bool warn_missing_fields = false;
};

// Graph topology: source.frame --[Image carrier and optional encoding evidence]--> encoder.frame
ContractOutcome encoder_graph(const EncoderGraphOptions& config = {}) {
  return compile_outcome("encoder-contract", [&](holoscan::Graph& graph) {
    auto source = graph.op<ImageDeclaration>("source", config.memory, config.dtype, config.encoding,
                                             config.shape);
    auto encoder =
        graph.op<mm::VideoEncoderOp>("encoder", mm::EncoderCodec::kH264, kWidth, kHeight);
    graph.add_flow(source->frame, encoder->frame());
    auto options = holoscan::testing::strict_compile_options();
    if (config.warn_missing_fields) {
      options.missing_field_evidence = holoscan::MissingEvidencePolicy::kWarn;
    }
    if (config.memory == holoscan::MemoryKind::kCudaDevice) {
      options.deployment.bind_tensor_output_device(
          {.operator_path = "source", .output_port = "frame", .device = holoscan::DeviceId{0}});
    }
    return options;
  });
}

// Graph topology:
//   source.packets --[host uint8]--> decoder.packets
//   decoder.frame --[CUDA Image, {NV12, P010} or narrowed NV12]--> encoder.frame
ContractOutcome transcode_graph(bool narrow_to_nv12) {
  return compile_outcome("transcode-contract", [&](holoscan::Graph& graph) {
    auto source = graph.op<PacketDeclaration>("source", holoscan::MemoryKind::kHost,
                                              holoscan::dtype::kUInt8, 1U);
    auto decoder = graph.op<mm::VideoDecoderOp>("decoder", mm::VideoCodec::kH264, kWidth, kHeight);
    auto encoder =
        graph.op<mm::VideoEncoderOp>("encoder", mm::EncoderCodec::kH264, kWidth, kHeight);
    graph.add_flow(source->packets, decoder->packets());
    if (narrow_to_nv12) {
      graph.configure(decoder->frame())
          .produces_field(schema::ImageFields::encoding, {schema::ImageEncoding_NV12});
    }
    graph.add_flow(decoder->frame(), encoder->frame());
    auto options = holoscan::testing::strict_compile_options();
    options.deployment.bind_tensor_output_device(
        {.operator_path = "decoder", .output_port = "frame", .device = holoscan::DeviceId{0}});
    return options;
  });
}

// The decoder promises encoding {NV12, P010} because
// the codec parameter cannot tell an 8-bit stream from a 10-bit one before decoding.

TEST(PortContractTest, AcceptsBothDecoderEncodingsUnderStrictEvidence) {
  const ContractOutcome outcome = decoder_graph();
  // Key assertion: a family-aware consumer can prove every declared decoder field and carrier,
  // so strict missing-evidence policy admits the graph without a relaxed connection.
  EXPECT_TRUE(outcome.admitted) << outcome;
}

TEST(PortContractTest, RejectsBroadDecoderPromiseForNv12Consumer) {
  const ContractOutcome outcome = decoder_graph({.nv12_only_sink = true});
  // Key assertion: the P010 member of the promise is a known conflict, refused at add_flow().
  EXPECT_TRUE(outcome.has_token("GRAPH_FIELD_EDGE_CONFLICT")) << outcome;
  EXPECT_TRUE(outcome.mentions("decoder.frame -> sink.frame")) << outcome;
  EXPECT_TRUE(outcome.has_mismatch("encoding", "P010", "NV12")) << outcome;
}

TEST(PortContractTest, WarnPolicyDoesNotRelaxAKnownEncodingConflict) {
  // Key setup: Warn relaxes only missing field evidence.
  const ContractOutcome outcome =
      decoder_graph({.nv12_only_sink = true, .warn_missing_fields = true});
  // Key assertion: a declared incompatible encoding is still refused, not downgraded.
  EXPECT_TRUE(outcome.has_token("GRAPH_FIELD_EDGE_CONFLICT")) << outcome;
  EXPECT_TRUE(outcome.has_mismatch("encoding", "P010", "NV12")) << outcome;
}

TEST(PortContractTest, ApplicationCanNarrowDecoderEncoding) {
  // Key setup: the application narrows decoder.frame to NV12; the SDK checks each emitted Image
  // against that promise (see RejectsP010WhenApplicationNarrowsToNv12 for the runtime side).
  const ContractOutcome outcome = decoder_graph({.narrow_to_nv12 = true, .nv12_only_sink = true});
  EXPECT_TRUE(outcome.admitted) << outcome;
}

TEST(PortContractTest, RejectsBroadDecoderPromiseForEncoder) {
  const ContractOutcome broad = transcode_graph(false);
  // Key assertion: decoder -> encoder is refused for P010, and the diagnostic offers narrowing.
  EXPECT_TRUE(broad.has_token("GRAPH_FIELD_EDGE_CONFLICT")) << broad;
  EXPECT_TRUE(broad.mentions("decoder.frame -> encoder.frame")) << broad;
  EXPECT_TRUE(broad.has_mismatch("encoding", "P010", "NV12")) << broad;
  EXPECT_TRUE(broad.mentions("graph.configure(decoder.frame).produces_field()")) << broad;
}

TEST(PortContractTest, ApplicationCanNarrowDecoderEncodingForEncoder) {
  // Key assertion: the documented narrowing is sufficient for the whole transcode graph.
  const ContractOutcome narrowed = transcode_graph(true);
  EXPECT_TRUE(narrowed.admitted) << narrowed;
}

TEST(PortContractTest, RejectsDevicePackets) {
  const ContractOutcome outcome =
      decoder_graph({.packet_memory = holoscan::MemoryKind::kCudaDevice});
  // Key assertion: the parser reads packets on the host, so device packets fail at add_flow().
  EXPECT_TRUE(outcome.has_token("GRAPH_TENSOR_LAYOUT_EDGE_CONFLICT")) << outcome;
  EXPECT_TRUE(outcome.mentions("source.packets -> decoder.packets")) << outcome;
  EXPECT_TRUE(outcome.has_mismatch("memory_kind", "cuda_device", "host")) << outcome;
}

TEST(PortContractTest, RejectsWidePacketDtype) {
  const ContractOutcome outcome = decoder_graph({.packet_dtype = holoscan::dtype::kUInt16});
  EXPECT_TRUE(outcome.has_token("GRAPH_TENSOR_LAYOUT_EDGE_CONFLICT")) << outcome;
  EXPECT_TRUE(outcome.has_mismatch("dtype", "uint16", "uint8")) << outcome;
}

TEST(PortContractTest, RejectsRankTwoPackets) {
  const ContractOutcome outcome = decoder_graph({.packet_rank = 2U});
  EXPECT_TRUE(outcome.has_token("GRAPH_TENSOR_LAYOUT_EDGE_CONFLICT")) << outcome;
  EXPECT_TRUE(outcome.has_mismatch("rank", "2", "1")) << outcome;
}

TEST(PortContractTest, EncoderAcceptsDeviceNv12) {
  const ContractOutcome outcome = encoder_graph();
  EXPECT_TRUE(outcome.admitted) << outcome;
}

TEST(PortContractTest, EncoderAcceptsPitchedRankTwoStorage) {
  // Key setup: a rank-two carrier whose rows are padded to a 512-byte pitch.
  const ContractOutcome outcome = encoder_graph({.shape = CarrierShape::kPitched});
  // Key assertion: the encoder locates planes from plane_layouts, so it imposes neither a rank
  // nor contiguity and must not exclude valid pitched storage.
  EXPECT_TRUE(outcome.admitted) << outcome;
}

TEST(PortContractTest, EncoderRejectsP010) {
  const ContractOutcome outcome = encoder_graph({.encoding = schema::ImageEncoding_P010});
  EXPECT_TRUE(outcome.has_token("GRAPH_FIELD_EDGE_CONFLICT")) << outcome;
  EXPECT_TRUE(outcome.mentions("source.frame -> encoder.frame")) << outcome;
  EXPECT_TRUE(outcome.has_mismatch("encoding", "P010", "NV12")) << outcome;
}

TEST(PortContractTest, EncoderRejectsHostFrames) {
  const ContractOutcome outcome = encoder_graph({.memory = holoscan::MemoryKind::kHost});
  // Key assertion: NVENC registers a CUDA device pointer, so host storage fails at add_flow().
  EXPECT_TRUE(outcome.has_token("GRAPH_TENSOR_LAYOUT_EDGE_CONFLICT")) << outcome;
  EXPECT_TRUE(outcome.has_mismatch("memory_kind", "host", "cuda_device")) << outcome;
}

TEST(PortContractTest, EncoderRejectsWideFrameDtype) {
  const ContractOutcome outcome = encoder_graph({.dtype = holoscan::dtype::kUInt16});
  EXPECT_TRUE(outcome.has_token("GRAPH_TENSOR_LAYOUT_EDGE_CONFLICT")) << outcome;
  EXPECT_TRUE(outcome.has_mismatch("dtype", "uint16", "uint8")) << outcome;
}

TEST(PortContractTest, MissingEncodingEvidenceRejectsUnderStrictPolicy) {
  // Key setup: the producer declares its carrier but makes no encoding promise.
  const ContractOutcome outcome = encoder_graph({.encoding = std::nullopt});
  // Key assertion: compile, not composition, reports the unproved field on the encoder input.
  EXPECT_FALSE(outcome.admitted) << outcome;
  EXPECT_TRUE(outcome.has_token("PORT_CONTRACT_UNRESOLVED")) << outcome;
  EXPECT_TRUE(outcome.has_mismatch("encoding", "unspecified", "NV12")) << outcome;
}

TEST(PortContractTest, MissingEncodingEvidenceIsRelaxedUnderWarnPolicy) {
  const ContractOutcome outcome =
      encoder_graph({.encoding = std::nullopt, .warn_missing_fields = true});
  // Key assertion: Warn admits the unproved field, but records it as a relaxed connection.
  EXPECT_TRUE(outcome.admitted) << outcome;
  EXPECT_TRUE(outcome.has_warning("PORT_CONTRACT_RELAXED")) << outcome;
}

TEST(PortContractTest, WarnPolicyStillRejectsADeclaredP010Producer) {
  const ContractOutcome outcome =
      encoder_graph({.encoding = schema::ImageEncoding_P010, .warn_missing_fields = true});
  EXPECT_TRUE(outcome.has_token("GRAPH_FIELD_EDGE_CONFLICT")) << outcome;
  EXPECT_TRUE(outcome.has_mismatch("encoding", "P010", "NV12")) << outcome;
}
}  // namespace
