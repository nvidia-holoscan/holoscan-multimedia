// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// @file
/// Runs VideoEncoderOp inside a graph, which the backend tests cannot do.
///
/// The operator reads its input frame from a host callback, so it waits for the frame's Tensor to
/// be ready before NVENC reads it. These tests need an encode engine and are labelled `codec`.
///
/// Note what the readiness test can and cannot show. On the drivers it was written against NVENC
/// itself blocks while work is pending on the producer's stream, so the test also passes with the
/// operator's explicit wait removed. It checks the behaviour a pipeline depends on (nothing is
/// emitted for a frame that is not ready, and a packet follows once it is), not that the wait is
/// what produces it.

// clang-format off: IncludeBlocks: Regroup would sort <holoscan/...> in among the standard
// library headers, which is the order cpplint's build/include_order check rejects.
#include <cuda.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <thread>
#include <utility>

#include <holoscan/testing/compile_options.hpp>
#include <holoscan/core/compile.hpp>
#include <holoscan/core/connection_options.hpp>
#include <holoscan/core/execution_plan.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/time/realtime_clock.hpp>
#include <video_encoder_op/video_encoder_op.hpp>

#include "video_encoder_op/detail/encoder_backend.hpp"
// clang-format on

namespace {

namespace mm = holoscan::multimedia;
using namespace std::chrono_literals;  // NOLINT(build/namespaces)

constexpr std::uint32_t kWidth = 640U;
constexpr std::uint32_t kHeight = 480U;
constexpr std::uint64_t kLumaBytes = static_cast<std::uint64_t>(kWidth) * kHeight;
constexpr std::uint64_t kFrameBytes = kLumaBytes + kLumaBytes / 2U;
constexpr DLDataType kByteDtype = holoscan::dtype::kUInt8;

/// A closed gate holds a CUDA stream until the test opens it.
///
/// The stream waits on a value in pinned host memory (a stream memory operation), so nothing on
/// the host blocks and the GPU stays free for everyone else. A blocking host function would stall
/// the driver's callback thread and, with it, work the encoder itself submits, which would hide
/// the very race this gate exists to expose.
class Gate {
 public:
  Gate() {
    void* host = nullptr;
    if (cudaHostAlloc(&host, sizeof(std::uint32_t), cudaHostAllocMapped) != cudaSuccess) {
      return;
    }
    flag_ = static_cast<volatile std::uint32_t*>(host);
    *flag_ = 0U;
    void* device = nullptr;
    if (cudaHostGetDevicePointer(&device, host, 0) != cudaSuccess) {
      return;
    }
    device_flag_ = reinterpret_cast<CUdeviceptr>(device);
  }

  ~Gate() {
    if (flag_ != nullptr) {
      static_cast<void>(cudaFreeHost(const_cast<std::uint32_t*>(flag_)));
    }
  }

  Gate(const Gate&) = delete;
  Gate& operator=(const Gate&) = delete;
  Gate(Gate&&) = delete;
  Gate& operator=(Gate&&) = delete;

  [[nodiscard]] bool usable() const noexcept { return device_flag_ != 0U; }

  /// Makes `stream` wait until the gate opens.
  [[nodiscard]] bool hold(cudaStream_t stream) const {
    return cuStreamWaitValue32(stream, device_flag_, 1U, CU_STREAM_WAIT_VALUE_GEQ) == CUDA_SUCCESS;
  }

  void open() {
    if (flag_ != nullptr) {
      std::atomic_thread_fence(std::memory_order_release);
      *flag_ = 1U;
    }
  }

 private:
  volatile std::uint32_t* flag_ = nullptr;
  CUdeviceptr device_flag_ = 0U;
};

/// Publishes one NV12 frame whose pixels are written on the activation stream behind a gate, so
/// the Tensor is not ready until the test opens it.
class GatedFrameSourceOp final : public holoscan::Operator<> {
 public:
  explicit GatedFrameSourceOp(std::shared_ptr<Gate> gate) : gate_(std::move(gate)) {}

  holoscan::Output<holoscan::schema::ImageT> frame;

  void setup(holoscan::OperatorSpec& spec) override {
    spec.output(frame, "frame")
        .tensor_field(holoscan::schema::ImageTensorFields::data)
        .produces_tensor(holoscan::TensorOutputSpec{
            .representation = {.memory_kind = holoscan::MemoryKind::kCudaDevice,
                               .dtype = kByteDtype,
                               .rank = 1U},
            .bounds = holoscan::tensor_bounds(kFrameBytes),
            .storage = holoscan::TensorOutputStorage::kRuntimePool,
        })
        .produces_field(holoscan::schema::ImageFields::encoding,
                        {holoscan::schema::ImageEncoding_NV12});
  }

  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnClock{.period = 1ms});
    return result;
  }

  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override {
    if (sent_) {
      return {};
    }
    sent_ = true;

    const std::array<std::int64_t, 1> shape{static_cast<std::int64_t>(kFrameBytes)};
    auto loan =
        frame.allocate_tensor(holoscan::TensorLoanRequest{.shape = shape, .dtype = kByteDtype});
    if (!loan) {
      return holoscan::make_unexpected(std::move(loan).error());
    }
    auto writer = loan->write(context.cuda_stream());
    if (!writer) {
      return holoscan::make_unexpected(std::move(writer).error());
    }

    // The gate is queued ahead of the write, so the pixels do not exist until it opens. Until
    // then an encoder that reads this allocation is reading memory nobody has filled.
    const cudaStream_t stream = context.cuda_stream().get();
    if (!gate_->hold(stream) ||
        cudaMemsetAsync(writer->data(), 128, kFrameBytes, stream) != cudaSuccess) {
      return holoscan::make_unexpected(
          holoscan::Error{holoscan::ErrorCode::kFailure, "could not enqueue the gated write"});
    }
    auto committed = std::move(*writer).commit();
    if (!committed) {
      return holoscan::make_unexpected(std::move(committed).error());
    }

    holoscan::schema::ImageT descriptor{};
    descriptor.height = static_cast<std::int32_t>(kHeight);
    descriptor.width = static_cast<std::int32_t>(kWidth);
    descriptor.encoding = holoscan::schema::ImageEncoding_NV12;
    descriptor.plane_layouts.emplace_back(0U, kWidth, kLumaBytes);
    descriptor.plane_layouts.emplace_back(kLumaBytes, kWidth, kLumaBytes / 2U);
    return frame.emit_tensor(std::move(*loan), descriptor, holoscan::EmitOptions{});
  }

 private:
  std::shared_ptr<Gate> gate_;
  bool sent_ = false;
};

/// Counts the access units it receives.
class PacketCounterOp final : public holoscan::Operator<> {
 public:
  explicit PacketCounterOp(std::shared_ptr<std::atomic<int>> count) : count_(std::move(count)) {}

  holoscan::Input<holoscan::Tensor> packets;

  void setup(holoscan::OperatorSpec& spec) override {
    spec.input(packets, "packets").queue_depth(1U);
  }

  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnEach{packets});
    return result;
  }

  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& /*context*/) override {
    auto received = packets.receive();
    if (!received) {
      return holoscan::make_unexpected(std::move(received).error());
    }
    count_->fetch_add(1);
    return {};
  }

 private:
  std::shared_ptr<std::atomic<int>> count_;
};

/// True if this machine has an encode engine that can open the session the test uses. Any other
/// initialization failure is a defect and fails the test instead of skipping it.
[[nodiscard]] bool has_encode_engine() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    return false;
  }
  auto backend = mm::detail::make_video_encoder_backend();
  if (!backend.has_value()) {
    return false;
  }
  const mm::detail::EncoderConfig config{
      .codec = mm::detail::EncoderCodec::kH264,
      .input_format = mm::detail::EncoderInputFormat::kNV12,
      .width = kWidth,
      .height = kHeight,
      .gop_length = 15U,
  };
  const auto initialized = (*backend)->initialize(config);
  if (!initialized) {
    EXPECT_EQ(initialized.error().code, holoscan::ErrorCode::kNotSupported)
        << "backend initialization failed: " << initialized.error().message;
    return false;
  }
  return true;
}

TEST(VideoEncoderPipelineTest, EmitsNothingUntilTheFrameIsReady) {
  if (!has_encode_engine()) {
    GTEST_SKIP() << "no encode engine";
  }

  auto gate = std::make_shared<Gate>();
  if (!gate->usable()) {
    GTEST_SKIP() << "pinned mapped host memory is unavailable";
  }
  auto count = std::make_shared<std::atomic<int>>(0);
  // Never leave the stream blocked, whatever happens below: a closed gate would hang teardown.
  struct OpenOnExit {
    std::shared_ptr<Gate> gate;
    ~OpenOnExit() { gate->open(); }
  } open_on_exit{gate};

  holoscan::Graph graph{"gated-encode"};
  const auto source = graph.op<GatedFrameSourceOp>("source", gate);
  const auto encoder =
      graph.op<mm::VideoEncoderOp>("encoder", mm::EncoderCodec::kH264, kWidth, kHeight);
  const auto sink = graph.op<PacketCounterOp>("sink", count);
  const holoscan::ConnectionOptions lossless{.queue_policy = holoscan::QueuePolicy::kBlocking,
                                             .queue_depth = 2U};
  graph.add_flow(source->frame, encoder->frame(), lossless);
  graph.add_flow(encoder->packets(), sink->packets, lossless);
  graph.partition("pipeline").include_all();
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));

  auto options = holoscan::testing::strict_compile_options();
  options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
      .operator_path = "source", .output_port = "frame", .device = holoscan::DeviceId{0}});
  const holoscan::ExecutionPlan plan = holoscan::compile(graph, std::move(options));
  ASSERT_TRUE(plan.ok()) << plan.json();

  holoscan::RunSession session = holoscan::run_async(plan);

  // With the gate closed the frame's pixels have not been written. The encoder must not have
  // produced anything from it yet.
  std::this_thread::sleep_for(1s);
  EXPECT_EQ(count->load(), 0) << "the encoder consumed a frame whose producer had not finished";

  gate->open();
  const auto deadline = std::chrono::steady_clock::now() + 20s;
  while (count->load() == 0 && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(20ms);
  }
  EXPECT_GE(count->load(), 1) << "no access unit was produced after the frame became ready";

  session.request_stop();
  session.wait();
}

}  // namespace
