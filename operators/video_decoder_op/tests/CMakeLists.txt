# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Prefer a system GoogleTest (the dev container and the CI images install libgtest-dev). Fall
# back to fetching it so that a bare host checkout can still configure and run the suite.
find_package(GTest QUIET)
if(NOT GTest_FOUND)
    # GTEST_VERSION is pinned in the top-level CMakeLists.txt, beside the other
    # dependency pins, so every fetched version is visible in one place.
    message(STATUS "GTest: not found on the system, fetching ${GTEST_VERSION}")
    include(FetchContent)
    FetchContent_Declare(googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG        ${GTEST_VERSION}
        GIT_SHALLOW    TRUE
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
endif()

include(GoogleTest)

# Declaration coverage: no GPU, no bitstream.
add_executable(test_video_decoder_op test_video_decoder_op.cpp)
target_link_libraries(test_video_decoder_op PRIVATE
    holoscan::video_decoder_op
    # sequence_format.hpp takes the parsed sequence header as its input, so the cuvid types it
    # names have to be on the include path. They are headers only; nothing is linked.
    holoscan::multimedia::video_codec_headers
    GTest::gtest_main)
# DISCOVERY_MODE PRE_TEST finds the test names when ctest starts, not as a step of the build. The
# default POST_BUILD mode executes the freshly linked binary to list its tests, so a binary that
# cannot start (a missing driver library, a runtime that failed to inject one) fails the build
# itself, even for these CPU-only tests. Deferred, the same problem is a failed test instead.
gtest_discover_tests(test_video_decoder_op DISCOVERY_MODE PRE_TEST PROPERTIES LABELS "unit")

# Hardware decode coverage. Labelled "codec" rather than "unit" because it needs a decode
# engine: a CPU-only or GPU-less runner still builds this target and runs the unit label, and
# the codec tests skip themselves rather than failing where no engine exists.
find_package(CUDAToolkit REQUIRED)

add_executable(test_nvdec_backend test_nvdec_backend.cpp)
target_link_libraries(test_nvdec_backend PRIVATE
    holoscan::video_decoder_op
    CUDA::cudart
    GTest::gtest_main)
# Operator-level coverage: runs VideoDecoderOp through the Runtime with holoscan::testing, which is
# installed with the SDK but is its own component, so it is requested here and not for every
# build of the module.
if(NOT TARGET holoscan::testing)
    find_package(holoscan 5.1 REQUIRED COMPONENTS testing)
endif()

add_executable(test_video_decoder_op_functional test_video_decoder_op_functional.cpp)
target_link_libraries(test_video_decoder_op_functional PRIVATE
    holoscan::video_decoder_op
    holoscan::testing
    holoscan::sensor_io
    CUDA::cudart
    GTest::gtest_main)

# AccessUnitSplitterTest counts access units on the host and opens no device. It shares a binary
# with the hardware cases, so discovering it separately is what keeps it reachable from
# `ctest -L unit` whether or not the codec tests are registered below.
gtest_discover_tests(test_video_decoder_op_functional
    DISCOVERY_MODE PRE_TEST
    TEST_PREFIX "operator."
    TEST_FILTER "AccessUnitSplitterTest.*"
    PROPERTIES
        LABELS "unit"
        ENVIRONMENT "MULTIMEDIA_TEST_DATA_DIR=${CMAKE_CURRENT_SOURCE_DIR}/data")

# Registration is gated, not the build: a runner without a codec engine still compiles these
# targets, so a change that breaks the backend fails there rather than only where hardware exists.
if(HOLOSCAN_MULTIMEDIA_RUN_CODEC_TESTS)
    gtest_discover_tests(test_nvdec_backend
        DISCOVERY_MODE PRE_TEST
        PROPERTIES
            LABELS "codec"
            ENVIRONMENT
                "MULTIMEDIA_TEST_H264_FILE=${CMAKE_CURRENT_SOURCE_DIR}/data/test_640x480.h264")
    gtest_discover_tests(test_video_decoder_op_functional
        DISCOVERY_MODE PRE_TEST
        TEST_PREFIX "operator."
        TEST_FILTER "-AccessUnitSplitterTest.*"
        PROPERTIES
            LABELS "codec"
            ENVIRONMENT "MULTIMEDIA_TEST_DATA_DIR=${CMAKE_CURRENT_SOURCE_DIR}/data")
else()
    message(STATUS "Codec tests not registered (HOLOSCAN_MULTIMEDIA_RUN_CODEC_TESTS=OFF)")
endif()

# Backend metadata relationships can be checked without allocating any CUDA storage.
add_executable(test_surface_validation test_surface_validation.cpp)
target_link_libraries(test_surface_validation PRIVATE holoscan::video_decoder_op GTest::gtest_main)
gtest_discover_tests(test_surface_validation DISCOVERY_MODE PRE_TEST PROPERTIES LABELS "unit")
