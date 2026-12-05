// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// h264_encode_example — transcode an H.264 elementary stream on the GPU.
//
//   ElementaryStreamSourceOp --> VideoDecoderOp --(ImageT NV12, CUDA)--> VideoEncoderOp --> file
//
// The decoder's NV12 frames go straight into the encoder with nothing in between: the encoder
// registers the decoder's device allocation with NVENC instead of copying it. The sink appends
// each encoded access unit to an Annex-B file that `ffplay` and `ffprobe` read.
//
// Usage: h264_encode_example <in.h264> <out.h264> [--width N] [--height N] [--device N]

// clang-format off: IncludeBlocks: Regroup would sort <holoscan/...> in among the standard
// library headers, which is the order cpplint's build/include_order check rejects.
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <utility>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/connection_options.hpp>
#include <holoscan/core/execution_plan.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>
#include <holoscan/time/realtime_clock.hpp>
#include <video_decoder_op/video_decoder_op.hpp>
#include <video_encoder_op/video_encoder_op.hpp>

#include "decode_progress.hpp"  // NOLINT(build/include_subdir)
#include "elementary_stream_source.hpp"  // NOLINT(build/include_subdir)
#include "packet_file_sink.hpp"  // NOLINT(build/include_subdir)
// clang-format on

namespace {

namespace mm = holoscan::multimedia;
namespace example = holoscan::multimedia::example;
using namespace std::chrono_literals;  // NOLINT(build/namespaces)

// Upper bound the decoder sizes its output pool from; the encoder's dimensions are exact and come
// from --width/--height, which must equal the input stream's size.
constexpr std::uint32_t kMaxWidth = 3840;
constexpr std::uint32_t kMaxHeight = 2160;

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: " << argv[0]
              << " <in.h264> <out.h264> [--width N] [--height N] [--device N]\n"
              << "\n--width and --height must equal the input stream's size (default 640x480).\n"
              << "Play the result with: ffplay out.h264\n";
    return 2;
  }
  const std::string in_path = argv[1];
  const std::string out_path = argv[2];
  if (in_path == out_path) {
    std::cerr << "h264_encode_example: input and output paths must differ\n";
    return 2;
  }

  std::uint32_t width = 640;
  std::uint32_t height = 480;
  int device = 0;
  for (int i = 3; i + 1 < argc; i += 2) {
    const std::string flag = argv[i];
    const auto value = std::strtoul(argv[i + 1], nullptr, 10);
    if (flag == "--width") {
      width = static_cast<std::uint32_t>(value);
    } else if (flag == "--height") {
      height = static_cast<std::uint32_t>(value);
    } else if (flag == "--device") {
      device = static_cast<int>(value);
    }
  }

  holoscan::Graph graph{"multimedia-encode-pipeline"};

  auto progress = std::make_shared<example::DecodeProgress>();
  const auto source = graph.op<example::ElementaryStreamSourceOp>("source", in_path, progress);
  const auto decoder =
      graph.op<mm::VideoDecoderOp>("decoder", mm::VideoCodec::kH264, kMaxWidth, kMaxHeight);
  const auto encoder =
      graph.op<mm::VideoEncoderOp>("encoder", mm::EncoderCodec::kH264, width, height);
  const auto sink = graph.op<example::PacketFileSinkOp>("sink", out_path, progress);

  // Neither stage may drop: a lost packet breaks the decoder's references, and a lost frame is a
  // hole in the recording.
  const holoscan::ConnectionOptions lossless{.queue_policy = holoscan::QueuePolicy::kBlocking,
                                             .queue_depth = 8U};
  graph.add_flow(source->packets, decoder->packets(), lossless);
  // This example accepts eight-bit streams. Narrow before connecting the NV12-only encoder;
  // the SDK checks this promise on every frame and rejects P010 rather than converting it.
  graph.configure(decoder->frame())
      .produces_field(holoscan::schema::ImageFields::encoding,
                      {holoscan::schema::ImageEncoding_NV12});
  graph.add_flow(decoder->frame(), encoder->frame(), lossless);
  graph.add_flow(encoder->packets(), sink->packets, lossless);

  graph.partition("pipeline").include_all();
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));

  // CUDA tensor pools are placed explicitly; compile rejects an implicit device 0.
  holoscan::CompileOptions options;
  options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
      .operator_path = "decoder", .output_port = "frame", .device = holoscan::DeviceId{device}});

  const holoscan::ExecutionPlan plan = holoscan::compile(graph, std::move(options));
  if (!plan.ok()) {
    std::cerr << plan.json() << '\n';
    return 1;
  }

  holoscan::RunSession session = holoscan::run_async(plan);
  const auto deadline = std::chrono::steady_clock::now() + 60s;
  bool completed = false;
  while (session.termination() == holoscan::RunTermination::kRunning) {
    // The encoder emits one access unit per frame (IPPP, no lookahead), so the run is done when
    // the sink has written as many packets as the source says the stream has pictures.
    const std::uint64_t expected = progress->expected_frames.load();
    if (expected != 0U && progress->frames.load() >= expected) {
      completed = true;
      break;
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      std::cerr << "h264_encode_example: timed out\n";
      break;
    }
    std::this_thread::sleep_for(20ms);
  }
  session.request_stop();
  session.wait();

  for (const auto& diagnostic : session.diagnostics()) {
    std::cerr << "diagnostic: " << diagnostic.token << " vertex=" << diagnostic.source.vertex.value
              << '\n';
  }

  const std::uint64_t encoded = progress->frames.load();
  std::cout << "encoded " << encoded << " frames to " << out_path << '\n';
  return completed ? 0 : 1;
}
