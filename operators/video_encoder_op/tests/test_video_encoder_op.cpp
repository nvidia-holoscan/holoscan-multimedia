// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// @file
/// Construction and declaration coverage for VideoEncoderOp.
///
/// These assertions need no GPU and no encode engine: they check the operator's declared shape,
/// which is the part a consumer wires against. Hardware encode is covered in
/// test_nvenc_backend.cpp under the "codec" label.

// clang-format off: IncludeBlocks: Regroup would sort <holoscan/...> in among the standard
// library headers, which is the order cpplint's build/include_order check rejects.
#include <gtest/gtest.h>

#include <cstdint>

#include <video_encoder_op/video_encoder_op.hpp>
// clang-format on

namespace {

namespace mm = holoscan::multimedia;

TEST(VideoEncoderOpTest, RetainsItsConstructionArguments) {
  const mm::VideoEncoderOp encoder{mm::EncoderCodec::kH264, 1920U, 1080U};
  EXPECT_EQ(encoder.codec(), mm::EncoderCodec::kH264);
  EXPECT_EQ(encoder.width(), 1920U);
  EXPECT_EQ(encoder.height(), 1080U);
}

TEST(VideoEncoderOpTest, SupportsHevc) {
  const mm::VideoEncoderOp encoder{mm::EncoderCodec::kHEVC, 1280U, 720U};
  EXPECT_EQ(encoder.codec(), mm::EncoderCodec::kHEVC);
}

TEST(VideoEncoderOpTest, ExposesNamedPorts) {
  mm::VideoEncoderOp encoder{mm::EncoderCodec::kH264, 640U, 480U};
  // The const and non-const accessors must name the same port object; a copy would silently
  // disconnect anything wired through one of them.
  EXPECT_EQ(&encoder.frame(), &std::as_const(encoder).frame());
  EXPECT_EQ(&encoder.packets(), &std::as_const(encoder).packets());
}

}  // namespace
