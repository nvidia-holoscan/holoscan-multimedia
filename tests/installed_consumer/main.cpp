// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <video_decoder_op/video_decoder_op.hpp>
#include <video_encoder_op/video_encoder_op.hpp>

int main() {
  holoscan::multimedia::VideoDecoderOp decoder{holoscan::multimedia::VideoCodec::kH264, 640U, 480U};
  holoscan::multimedia::VideoEncoderOp encoder{holoscan::multimedia::EncoderCodec::kH264, 640U,
                                               480U};
  return decoder.max_width() == 640U && encoder.width() == 640U ? 0 : 1;
}
