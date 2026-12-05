// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "elementary_stream_source.hpp"  // NOLINT(build/include_subdir)

// clang-format off: IncludeBlocks: Regroup would sort <holoscan/...> in among the standard
// library headers, which is the order cpplint's build/include_order check rejects.
#include <array>
#include <cstddef>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <holoscan/core/tensor_contract.hpp>
#include <holoscan/core/tensor_dtype.hpp>
#include <holoscan/core/tensor_output_loan.hpp>
// clang-format on

namespace holoscan::multimedia::example {
namespace {

constexpr DLDataType kByteDtype = holoscan::dtype::kUInt8;

/// Largest packet the output pool is sized for. An access unit of a 1080p stream is far smaller
/// than this in practice; the bound exists so the pool can be sized once at setup().
constexpr std::uint64_t kMaxPacketBytes = 4U * 1024U * 1024U;

/// True when the three-byte Annex-B prefix (00 00 01) begins at `i`. A four-byte start code
/// (00 00 00 01) contains it, so this finds both forms.
[[nodiscard]] bool is_start_prefix(const std::vector<std::uint8_t>& data, std::size_t i) {
  return i + 2U < data.size() && data[i] == 0U && data[i + 1U] == 0U && data[i + 2U] == 1U;
}

/// Index of the NAL header byte of the packet that begins at `offset`: the packet starts with
/// zero or one extra zero byte, then 00 00 01.
[[nodiscard]] std::size_t nal_header_index(const std::vector<std::uint8_t>& data,
                                           std::size_t offset) {
  return offset +
         (data[offset] == 0U && data[offset + 1U] == 0U && data[offset + 2U] == 0U ? 4U : 3U);
}

}  // namespace

ElementaryStreamSourceOp::ElementaryStreamSourceOp(std::string path,
                                                   std::shared_ptr<DecodeProgress> progress)
    : path_(std::move(path)), progress_(std::move(progress)) {}

void ElementaryStreamSourceOp::setup(holoscan::OperatorSpec& spec) {
  spec.output(packets, "packets")
      .produces_tensor(holoscan::TensorOutputSpec{
          .representation = {.memory_kind = holoscan::MemoryKind::kHost,
                             .dtype = kByteDtype,
                             .rank = 1U,
                             .strides = holoscan::TensorStridePolicy::kContiguousOnly},
          .bounds = holoscan::tensor_bounds(kMaxPacketBytes),
          .storage = holoscan::TensorOutputStorage::kRuntimePool,
      });
}

holoscan::Contract ElementaryStreamSourceOp::contract() const {
  holoscan::Contract result;
  // Free-running: emit the next packet as fast as the decoder accepts it. A real source would
  // pace on the stream's frame rate or on arrival from the network.
  result.trigger(holoscan::OnClock{.period = std::chrono::milliseconds{1}});
  return result;
}

void ElementaryStreamSourceOp::start() {
  std::ifstream file(path_, std::ios::binary);
  if (!file) {
    throw holoscan::RuntimeError(holoscan::ErrorCode::kInvalidArgument,
                                 "ElementaryStreamSourceOp cannot open " + path_);
  }
  bitstream_.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
  if (bitstream_.empty()) {
    throw holoscan::RuntimeError(holoscan::ErrorCode::kInvalidArgument,
                                 "ElementaryStreamSourceOp read an empty file: " + path_);
  }

  offsets_.clear();
  for (std::size_t i = 0; i + 2U < bitstream_.size(); ++i) {
    if (is_start_prefix(bitstream_, i)) {
      // A packet keeps the extra leading zero of a four-byte start code.
      offsets_.push_back(i > 0U && bitstream_[i - 1U] == 0U ? i - 1U : i);
      i += 2U;
    }
  }
  if (offsets_.empty()) {
    throw holoscan::RuntimeError(
        holoscan::ErrorCode::kInvalidArgument,
        "ElementaryStreamSourceOp found no Annex-B start codes in " + path_ +
            " (an MP4 or MKV file must be converted to an elementary stream first)");
  }
  // Count the pictures, which is what the decoder delivers: every packet is one NAL unit, and
  // parameter sets and SEI are NAL units too, so the packet count is not the frame count. A
  // picture starts at the slice (type 1 or 5) whose first_mb_in_slice is zero, which is
  // Exp-Golomb coded as a single 1 bit right after the NAL header byte. This assumes H.264 with
  // one picture per frame, which holds for the streams this example is used with.
  expected_frames_ = 0;
  for (const std::size_t offset : offsets_) {
    const std::size_t header = nal_header_index(bitstream_, offset);
    if (header + 1U >= bitstream_.size()) {
      continue;
    }
    const std::uint8_t nal_type = bitstream_[header] & 0x1FU;
    if ((nal_type == 1U || nal_type == 5U) && (bitstream_[header + 1U] & 0x80U) != 0U) {
      ++expected_frames_;
    }
  }

  // Sentinel so the last packet's length is computed the same way as every other.
  offsets_.push_back(bitstream_.size());
  next_ = 0;
}

holoscan::expected<void, holoscan::Error> ElementaryStreamSourceOp::compute(
    holoscan::ExecutionContext& context) {
  // After the zero-length end-of-stream packet there is nothing left to send. Do not request a
  // stop from here: that would close admission to callbacks the decoder and sink still have
  // queued, so frames the flush produces could be lost. The application ends the run once the
  // sink has received every expected frame.
  if (flushed_) {
    return {};
  }

  // One past the last real packet: emit a zero-length packet, which the decoder reads as
  // end-of-stream and uses to flush the frames it is still holding for reordering.
  const bool end_of_stream = next_ + 1U >= offsets_.size();
  const std::size_t begin = end_of_stream ? 0U : offsets_[next_];
  const std::size_t size = end_of_stream ? 0U : offsets_[next_ + 1U] - begin;

  const std::array<std::int64_t, 1> shape{static_cast<std::int64_t>(size)};
  auto loan =
      packets.allocate_tensor(holoscan::TensorLoanRequest{.shape = shape, .dtype = kByteDtype});
  if (!loan) {
    return holoscan::make_unexpected(std::move(loan).error());
  }
  auto written = loan->write_host_and_commit([&](const holoscan::TensorOutputWriteGuard& guard)
                                                 -> holoscan::expected<void, holoscan::Error> {
    if (size == 0U) {
      return {};
    }
    if (guard.byte_size() < size) {
      return holoscan::make_unexpected(holoscan::Error{
          holoscan::ErrorCode::kFailure, "ElementaryStreamSourceOp packet loan is too small"});
    }
    std::memcpy(guard.data(), bitstream_.data() + begin, size);
    return {};
  });
  if (!written) {
    return holoscan::make_unexpected(std::move(written).error());
  }

  if (end_of_stream) {
    // Published before the end-of-stream packet is emitted, so any observer that sees the stream
    // end also sees how many frames to wait for.
    progress_->expected_frames.store(expected_frames_);
    flushed_ = true;
  } else {
    ++next_;
  }
  return packets.emit(std::move(*loan),
                      holoscan::EmitOptions{.capture_time = context.activation_time()});
}

}  // namespace holoscan::multimedia::example
