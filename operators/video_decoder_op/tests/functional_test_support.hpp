// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

/// @file
/// Shared helpers for the operator-level codec tests: loading a bitstream, cutting it into
/// access units, wrapping them as the host tensors VideoDecoderOp consumes, and deciding whether
/// a test may skip.

// clang-format off: IncludeBlocks: Regroup would sort <holoscan/...> in among the standard
// library headers, which is the order cpplint's build/include_order check rejects.
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/errors.hpp>
#include <video_decoder_op/detail/codec_backend.hpp>
// clang-format on

namespace holoscan::multimedia::test {

using Bytes = std::vector<std::uint8_t>;

/// Path of a bundled bitstream. CTest supplies the data directory through
/// `MULTIMEDIA_TEST_DATA_DIR`; empty when it is unset.
[[nodiscard]] inline std::string bitstream_path(const std::string& file_name) {
  const char* directory = std::getenv("MULTIMEDIA_TEST_DATA_DIR");
  return directory != nullptr ? std::string(directory) + "/" + file_name : std::string();
}

[[nodiscard]] inline Bytes read_file(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    return {};
  }
  return Bytes(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

/// Cut an Annex-B elementary stream into access units, one per decoded picture.
///
/// A packet handed to the operator must be small enough that one decode call completes no more
/// frames than the output is provisioned for, so the whole stream cannot be passed as one packet
/// the way the backend tests do. A new access unit begins at a parameter set, delimiter, or prefix
/// SEI that follows a slice, and at a slice that starts a picture. Both codecs mark the latter in
/// the first bit after the NAL header (`first_mb_in_slice == 0` in H.264, which codes as the single
/// bit `1`, and `first_slice_segment_in_pic_flag` in HEVC). The bundled streams carry one slice per
/// picture, which this relies on only through that first-slice marker.
[[nodiscard]] inline std::vector<Bytes> split_access_units(const Bytes& stream, bool hevc) {
  struct Nal {
    std::size_t start;   // Offset of the start code.
    std::size_t header;  // Offset of the first NAL header byte.
  };
  std::vector<Nal> nals;
  for (std::size_t i = 0; i + 3 < stream.size(); ++i) {
    if (stream[i] == 0U && stream[i + 1] == 0U && stream[i + 2] == 1U) {
      const bool four_byte = i > 0 && stream[i - 1] == 0U;
      nals.push_back({four_byte ? i - 1 : i, i + 3});
      i += 2;
    }
  }

  const std::size_t header_bytes = hevc ? 2U : 1U;
  std::vector<Bytes> units;
  std::size_t unit_start = 0;
  bool previous_was_slice = false;
  for (std::size_t n = 0; n < nals.size(); ++n) {
    const std::uint8_t first = stream[nals[n].header];
    const unsigned type = hevc ? (first >> 1U) & 0x3FU : first & 0x1FU;
    const bool is_slice = hevc ? type < 32U : (type == 1U || type == 5U);
    const bool prefix = hevc ? (type >= 32U && type <= 35U) || type == 39U
                             : (type == 6U || type == 7U || type == 8U || type == 9U);
    bool starts_unit = false;
    if (previous_was_slice) {
      if (is_slice) {
        const std::size_t payload = nals[n].header + header_bytes;
        starts_unit = payload < stream.size() && (stream[payload] & 0x80U) != 0U;
      } else {
        starts_unit = prefix;
      }
    }
    if (starts_unit) {
      units.emplace_back(stream.begin() + static_cast<std::ptrdiff_t>(unit_start),
                         stream.begin() + static_cast<std::ptrdiff_t>(nals[n].start));
      unit_start = nals[n].start;
    }
    if (is_slice) {
      previous_was_slice = true;
    } else if (prefix) {
      previous_was_slice = false;
    }
  }
  if (unit_start < stream.size()) {
    units.emplace_back(stream.begin() + static_cast<std::ptrdiff_t>(unit_start), stream.end());
  }
  return units;
}

/// Wrap `bytes` as a rank-1 `uint8` host tensor that owns a copy of them.
[[nodiscard]] inline holoscan::Tensor make_packet(const Bytes& bytes) {
  struct Storage {
    DLManagedTensor managed{};
    Bytes data;
    std::int64_t extent = 0;
  };
  auto storage = std::make_unique<Storage>();
  storage->data = bytes;
  storage->extent = static_cast<std::int64_t>(bytes.size());
  storage->managed.dl_tensor = {.data = storage->data.data(),
                                .device = {kDLCPU, 0},
                                .ndim = 1,
                                .dtype = {kDLUInt, 8, 1},
                                .shape = &storage->extent,
                                .strides = nullptr,
                                .byte_offset = 0};
  storage->managed.manager_ctx = storage.get();
  storage->managed.deleter = [](DLManagedTensor* value) {
    delete static_cast<Storage*>(value->manager_ctx);
  };
  return holoscan::Tensor(&storage.release()->managed);
}

[[nodiscard]] inline std::vector<holoscan::Tensor> make_packets(const std::vector<Bytes>& units) {
  std::vector<holoscan::Tensor> packets;
  packets.reserve(units.size());
  for (const Bytes& unit : units) {
    packets.push_back(make_packet(unit));
  }
  return packets;
}

/// True when the environment demands that codec tests execute rather than skip. A decode-capable
/// runner sets `MULTIMEDIA_REQUIRE_CODEC_TESTS=1`, so a node that silently lost its decode engine
/// fails the run instead of reporting a green one that decoded nothing.
[[nodiscard]] inline bool codec_tests_required() {
  const char* value = std::getenv("MULTIMEDIA_REQUIRE_CODEC_TESTS");
  return value != nullptr && std::string(value) == "1";
}

/// Reason this machine cannot decode `file_name` as `codec` on `device`, or empty when it can.
///
/// `initialize()` alone is not the answer. It only builds the software parser, which succeeds on
/// a device with no decode engine at all. The hardware is first consulted in the sequence
/// callback, with the stream's codec, chroma format and bit depth in hand — so a device can pass
/// initialization and still be unable to decode this particular fixture. A 10-bit HEVC stream is
/// the case that separates them, and a CUDA-visible MIG instance with zero NVDEC engines is the
/// case that separates both from "no GPU".
///
/// So the preflight requires a decoded picture from the stream's first access unit, flushing the
/// probe when the parser is still holding it, which is what forces the capability check to run
/// before the test commits. Only `kNotSupported` means "cannot decode this". Missing data, a
/// parser error, or any other failure is a defect reported through `defect`, because turning
/// those into a skip is how a broken backend reports green.
[[nodiscard]] inline std::optional<std::string> codec_unavailable_reason(detail::VideoCodec codec,
                                                                         int device,
                                                                         const std::string&
                                                                             file_name,
                                                                         std::string* defect) {
  auto backend = detail::make_video_decoder_backend();
  if (!backend) {
    *defect = "backend construction failed: " + backend.error().message;
    return std::string("backend unavailable");
  }
  auto initialized = (*backend)->initialize(codec, device);
  if (!initialized) {
    if (initialized.error().code != holoscan::ErrorCode::kNotSupported) {
      *defect = "backend initialization failed: " + initialized.error().message;
    }
    return initialized.error().message;
  }

  const std::string path = bitstream_path(file_name);
  if (path.empty()) {
    *defect = "MULTIMEDIA_TEST_DATA_DIR is not set";
    return std::string("test data directory unavailable");
  }
  const Bytes stream = read_file(path);
  if (stream.empty()) {
    *defect = "could not read the bundled bitstream " + path;
    return std::string("test data unavailable");
  }
  const std::vector<Bytes> units =
      split_access_units(stream, codec == detail::VideoCodec::kHEVC);
  if (units.empty()) {
    *defect = "no access units in " + path;
    return std::string("test data unavailable");
  }

  // Submitting the first access unit is not enough on its own. With NAL-based video the software
  // parser buffers the picture until it sees the next boundary, so the sequence callback — and
  // with it the hardware capability query — does not run yet. Measured on libnvcuvid 610.43.02,
  // all three bundled fixtures report zero sequence callbacks after the first packet and one
  // after an end-of-stream follows it. Flush the probe to get the picture out. This is a
  // disposable backend, so the flush costs nothing the production decoder has to pay.
  auto decoded = (*backend)->decode(units.front().data(), units.front().size(), 0);
  if (decoded && decoded->empty()) {
    decoded = (*backend)->decode(nullptr, 0U, 0);
  }
  if (decoded) {
    if (decoded->empty()) {
      *defect = "no picture after flushing the first access unit of " + path;
      return std::string("fixture produced no picture");
    }
    return std::nullopt;
  }
  if (decoded.error().code != holoscan::ErrorCode::kNotSupported) {
    *defect = "decoding the first access unit of " + path + " failed: " + decoded.error().message;
  }
  return decoded.error().message;
}

}  // namespace holoscan::multimedia::test

/// Skip the calling test, or fail it when codec tests are required, unless `codec` can decode the
/// bundled stream `file_name` on `device`. The fixture is named because capability depends on the
/// stream: a device that decodes 8-bit H.264 may still refuse 10-bit HEVC. A skip names its reason
/// so the skipped count in the test report is explainable.
#define REQUIRE_DECODE_ENGINE_OR_SKIP(codec, device, file_name)                                    \
  do {                                                                                             \
    std::string defect_;                                                                           \
    const auto unavailable_ = ::holoscan::multimedia::test::codec_unavailable_reason(              \
        (codec), (device), (file_name), &defect_);                                                 \
    if (unavailable_) {                                                                            \
      if (!defect_.empty()) {                                                                      \
        FAIL() << defect_;                                                                         \
      }                                                                                            \
      if (::holoscan::multimedia::test::codec_tests_required()) {                                  \
        FAIL() << "codec tests are required but no decode engine is available: " << *unavailable_; \
      }                                                                                            \
      GTEST_SKIP() << "no decode engine: " << *unavailable_;                                       \
    }                                                                                              \
  } while (false)
