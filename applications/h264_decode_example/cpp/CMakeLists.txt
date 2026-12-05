# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(h264_decode_example
    h264_decode_example.cpp
    elementary_stream_source.cpp
    frame_report_sink.cpp
)

target_link_libraries(h264_decode_example
    PRIVATE
        holoscan::core
        holoscan::sensor_io
        holoscan::video_decoder_op)

target_include_directories(h264_decode_example PRIVATE
    ${PROJECT_SOURCE_DIR}/operators)

# Drain check: a consumer slower than the source must still receive every frame. The source emits a
# packet each millisecond and the sink spends 10 ms per frame, so the decoder's end-of-stream
# flush is queued behind a backlog when the source finishes. Registered with the other codec tests,
# since it needs a decode engine.
#
# PORT_CONTRACT_RELAXED cannot appear while the example compiles with both missing-evidence
# policies set to kReject. It is a deliberate tripwire: if those options are removed or relaxed,
# the SDK's relaxed-connection warning fails these tests instead of passing unnoticed.
if(HOLOSCAN_MULTIMEDIA_RUN_CODEC_TESTS AND HOLOSCAN_MULTIMEDIA_BUILD_TESTING)
    add_test(
        NAME h264_decode_example_drains_a_slow_sink
        COMMAND h264_decode_example
            ${PROJECT_SOURCE_DIR}/operators/video_decoder_op/tests/data/test_640x480.h264
            --sink-delay-ms 10)
    set_tests_properties(h264_decode_example_drains_a_slow_sink PROPERTIES
        PASS_REGULAR_EXPRESSION "decoded 60 frames"
        FAIL_REGULAR_EXPRESSION "timed out|PORT_CONTRACT_RELAXED"
        TIMEOUT 60
        LABELS "codec")

    # Reordering: a stream with B-frames makes one packet complete several frames, so the decoder
    # must be able to publish more than one frame per activation.
    add_test(
        NAME h264_decode_example_decodes_a_reordered_stream
        COMMAND h264_decode_example
            ${PROJECT_SOURCE_DIR}/operators/video_decoder_op/tests/data/test_320x240_bframes.h264)
    set_tests_properties(h264_decode_example_decodes_a_reordered_stream PROPERTIES
        PASS_REGULAR_EXPRESSION "decoded 30 frames"
        FAIL_REGULAR_EXPRESSION "timed out|CALLBACK_FAILED|PORT_CONTRACT_RELAXED"
        TIMEOUT 60
        LABELS "codec")
endif()
