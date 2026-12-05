# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(NOT TARGET GTest::gtest_main)
    find_package(GTest QUIET)
endif()
if(NOT TARGET GTest::gtest_main)
    # GTEST_VERSION is pinned in the top-level CMakeLists.txt, beside the other dependency pins.
    message(STATUS "GTest: not found on the system, fetching ${GTEST_VERSION}")
    include(FetchContent)
    FetchContent_Declare(googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG        ${GTEST_VERSION}
        GIT_SHALLOW    TRUE
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
endif()

include(GoogleTest)

# Declaration coverage: no GPU, no encode engine.
add_executable(test_video_encoder_op test_video_encoder_op.cpp)
target_link_libraries(test_video_encoder_op PRIVATE
    holoscan::video_encoder_op
    GTest::gtest_main)
gtest_discover_tests(test_video_encoder_op DISCOVERY_MODE PRE_TEST PROPERTIES LABELS "unit")

# Hardware encode coverage, gated the same way the decoder's is: built everywhere so a change
# that breaks the backend fails on every runner, registered only where an engine may exist.
find_package(CUDAToolkit REQUIRED)

add_executable(test_nvenc_backend test_nvenc_backend.cpp)
target_link_libraries(test_nvenc_backend PRIVATE
    holoscan::video_encoder_op
    CUDA::cuda_driver
    CUDA::cudart
    GTest::gtest_main)
target_include_directories(test_nvenc_backend PRIVATE ${PROJECT_SOURCE_DIR}/operators)
# The same operator inside a running graph, which the backend tests cannot reach.
add_executable(test_video_encoder_pipeline test_video_encoder_pipeline.cpp)
target_link_libraries(test_video_encoder_pipeline PRIVATE
    holoscan::video_encoder_op
    CUDA::cuda_driver
    CUDA::cudart
    GTest::gtest_main)
target_include_directories(test_video_encoder_pipeline PRIVATE ${PROJECT_SOURCE_DIR}/operators)

if(HOLOSCAN_MULTIMEDIA_RUN_CODEC_TESTS)
    gtest_discover_tests(test_nvenc_backend DISCOVERY_MODE PRE_TEST PROPERTIES LABELS "codec")
    gtest_discover_tests(test_video_encoder_pipeline DISCOVERY_MODE PRE_TEST
                         PROPERTIES LABELS "codec" TIMEOUT 120)
else()
    message(STATUS "Encoder codec tests not registered (HOLOSCAN_MULTIMEDIA_RUN_CODEC_TESTS=OFF)")
endif()
