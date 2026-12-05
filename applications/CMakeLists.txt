# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Each application is gated on its own APP_<name> option, defaulting to ${HOLOSCAN_MULTIMEDIA_BUILD_ALL}.
# Add one add_holohub_application() call per application; declare operator
# dependencies via DEPENDS OPERATORS so they auto-enable when the app is built.
add_holohub_application(h264_decode_example
    DEPENDS OPERATORS video_decoder_op
)

add_holohub_application(h264_encode_example
    DEPENDS OPERATORS video_decoder_op video_encoder_op
)
