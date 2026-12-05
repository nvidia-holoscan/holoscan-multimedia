# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Each operator is gated on its own OP_<name> option, defaulting to ${HOLOSCAN_MULTIMEDIA_BUILD_ALL}.
# Add one add_holohub_operator() call per operator.
add_holohub_operator(video_decoder_op)
add_holohub_operator(video_encoder_op)
