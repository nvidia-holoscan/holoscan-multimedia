// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// h264_decode_example — decode an H.264 elementary stream on the GPU.
//
//   ElementaryStreamSourceOp --(uint8 host packets)--> VideoDecoderOp --(ImageT NV12, CUDA)--> sink
//
// The decoder emits NV12 frames that never leave the GPU, with encoding, color space, and plane
// layouts stamped on each schema::ImageT. The sink here just reports what it received; a display
// pipeline would bind the same port to a HolovizOp NV12 image layer instead, which consumes the
// frames without any format conversion.
//
// Usage: h264_decode_example <stream.h264> [--device N] [--frames N] [--sink-delay-ms N]

// clang-format off: IncludeBlocks: Regroup would sort <holoscan/...> in among the standard
// library headers, which is the order cpplint's build/include_order check rejects.
#include <atomic>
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
#include <holoscan/time/realtime_clock.hpp>
#include <video_decoder_op/video_decoder_op.hpp>

#include "elementary_stream_source.hpp"  // NOLINT(build/include_subdir)
#include "decode_progress.hpp"  // NOLINT(build/include_subdir)
#include "frame_report_sink.hpp"  // NOLINT(build/include_subdir)
// clang-format on

namespace {

namespace mm = holoscan::multimedia;
namespace example = holoscan::multimedia::example;
using namespace std::chrono_literals;  // NOLINT(build/namespaces)

// Frame dimensions in pixels -- the upper bound the decoder sizes its output pool from. A
// stream that resolves larger than this is rejected rather than silently truncated; raise these
// for larger inputs. There is no channel bound to set: the plane count and their layout follow
// from the surface format the stream resolves to (two planes for NV12 and P010), which the
// decoder reports per frame rather than taking as configuration.
constexpr std::uint32_t kMaxWidth = 3840;
constexpr std::uint32_t kMaxHeight = 2160;

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: " << argv[0]
              << " <stream.h264> [--device N] [--frames N] [--sink-delay-ms N]\n"
              << "\nThe input must be an Annex-B elementary stream. Convert a container with:\n"
              << "  ffmpeg -i input.mp4 -c:v copy -bsf:v h264_mp4toannexb -f h264 out.h264\n";
    return 2;
  }
  const std::string stream_path = argv[1];
  int device = 0;
  std::uint64_t stop_after = 0;
  std::uint32_t sink_delay_ms = 0;
  for (int i = 2; i + 1 < argc; i += 2) {
    const std::string flag = argv[i];
    if (flag == "--device") {
      device = std::atoi(argv[i + 1]);
    } else if (flag == "--frames") {
      stop_after = std::strtoull(argv[i + 1], nullptr, 10);
    } else if (flag == "--sink-delay-ms") {
      sink_delay_ms = static_cast<std::uint32_t>(std::strtoul(argv[i + 1], nullptr, 10));
    }
  }

  holoscan::Graph graph{"multimedia-pipeline"};

  auto progress = std::make_shared<holoscan::multimedia::example::DecodeProgress>();
  const auto source = graph.op<holoscan::multimedia::example::ElementaryStreamSourceOp>(
      "source", stream_path, progress);
  const auto decoder =
      graph.op<mm::VideoDecoderOp>("decoder", mm::VideoCodec::kH264, kMaxWidth, kMaxHeight);
  const auto sink = graph.op<holoscan::multimedia::example::FrameReportSinkOp>(
      "sink", progress, stop_after, sink_delay_ms);

  // The decoder must see every packet: a dropped packet loses the reference frames that later
  // pictures depend on, so this connection backpressures rather than dropping.
  const holoscan::ConnectionOptions lossless{.queue_policy = holoscan::QueuePolicy::kBlocking,
                                             .queue_depth = 8U};
  graph.add_flow(source->packets, decoder->packets(), lossless);
  graph.add_flow(decoder->frame(), sink->frame, lossless);

  graph.partition("pipeline").include_all();
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));

  // CUDA tensor pools are placed explicitly; compile rejects an implicit device 0.
  holoscan::CompileOptions options{
      .missing_tensor_evidence = holoscan::MissingEvidencePolicy::kReject,
      .missing_field_evidence = holoscan::MissingEvidencePolicy::kReject};
  options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
      .operator_path = "decoder", .output_port = "frame", .device = holoscan::DeviceId{device}});

  const holoscan::ExecutionPlan plan = holoscan::compile(graph, std::move(options));
  if (!plan.ok()) {
    std::cerr << plan.json() << '\n';
    return 1;
  }

  holoscan::RunSession session = holoscan::run_async(plan);
  const auto deadline = std::chrono::steady_clock::now() + 60s;
  while (session.termination() == holoscan::RunTermination::kRunning) {
    // Done when the sink asked to stop, or when it has received every frame the source said the
    // stream holds. The source publishes that count before it ends the stream, so reading it here
    // cannot race with the last frame arriving: whichever comes second, the check is made again.
    const std::uint64_t expected = progress->expected_frames.load();
    if (progress->complete.load() || (expected != 0U && progress->frames.load() >= expected)) {
      break;
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      std::cerr << "h264_decode_example: timed out\n";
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

  const std::uint64_t decoded = progress->frames.load();
  std::cout << "decoded " << decoded << " frames\n";
  return decoded > 0 ? 0 : 1;
}
