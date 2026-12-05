# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The source operator and progress state are the decode example's: this application reads the same
# Annex-B streams, so it compiles that one file instead of keeping a second copy.
set(DECODE_EXAMPLE_DIR ${PROJECT_SOURCE_DIR}/applications/h264_decode_example/cpp)

add_executable(h264_encode_example
    h264_encode_example.cpp
    packet_file_sink.cpp
    ${DECODE_EXAMPLE_DIR}/elementary_stream_source.cpp
)

target_link_libraries(h264_encode_example
    PRIVATE
        holoscan::core
        holoscan::sensor_io
        holoscan::video_decoder_op
        holoscan::video_encoder_op)

target_include_directories(h264_encode_example PRIVATE
    ${DECODE_EXAMPLE_DIR}
    ${PROJECT_SOURCE_DIR}/operators)

# Round trip: transcode the bundled stream, then decode the result. Registered with the other codec
# tests, since both halves need an engine. The second test reads the first one's output, so a
# fixture orders them and a failed transcode skips the decode instead of reporting a second,
# misleading failure.
if(HOLOSCAN_MULTIMEDIA_RUN_CODEC_TESTS AND HOLOSCAN_MULTIMEDIA_BUILD_TESTING)
    set(ENCODE_EXAMPLE_OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/test_640x480_reencoded.h264)

    add_test(
        NAME h264_encode_example_transcodes_a_stream
        COMMAND h264_encode_example
            ${PROJECT_SOURCE_DIR}/operators/video_decoder_op/tests/data/test_640x480.h264
            ${ENCODE_EXAMPLE_OUTPUT})
    set_tests_properties(h264_encode_example_transcodes_a_stream PROPERTIES
        PASS_REGULAR_EXPRESSION "encoded 60 frames"
        FAIL_REGULAR_EXPRESSION "timed out"
        TIMEOUT 60
        LABELS "codec"
        FIXTURES_SETUP h264_encode_example_output)

    # Decode with the decode example, which this application is built next to. Skipped when that
    # example is not part of the build.
    if(TARGET h264_decode_example)
        add_test(
            NAME h264_encode_example_output_decodes
            COMMAND h264_decode_example ${ENCODE_EXAMPLE_OUTPUT})
        set_tests_properties(h264_encode_example_output_decodes PROPERTIES
            PASS_REGULAR_EXPRESSION "decoded 60 frames"
            FAIL_REGULAR_EXPRESSION "timed out|CALLBACK_FAILED"
            TIMEOUT 60
            LABELS "codec"
            FIXTURES_REQUIRED h264_encode_example_output)
    endif()
endif()
