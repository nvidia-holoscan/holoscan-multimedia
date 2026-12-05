# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# A minimal external project that consumes the *installed* holoscan-multimedia package. It must
# configure and link using nothing but the install tree and the SDK: no producer source tree, no
# private build-only targets, no dependency workarounds of its own.

cmake_minimum_required(VERSION 4.0)
project(installed_consumer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(DEFINED HOLOSCAN_TEST_INSTALL_PREFIX)
    # Explicit package-directory hints take precedence even with NO_DEFAULT_PATH.
    unset(holoscan-multimedia_DIR)
    unset(holoscan-multimedia_DIR CACHE)
    find_package(holoscan-multimedia CONFIG REQUIRED
        PATHS "${HOLOSCAN_TEST_INSTALL_PREFIX}" NO_DEFAULT_PATH)
else()
    find_package(holoscan-multimedia CONFIG REQUIRED)
endif()
foreach(package_target IN ITEMS holoscan::core holoscan::video_decoder_op holoscan::video_encoder_op)
    if(NOT TARGET ${package_target})
        message(FATAL_ERROR "Installed package did not define ${package_target}")
    endif()
    get_target_property(package_target_imported ${package_target} IMPORTED)
    if(NOT package_target_imported)
        message(FATAL_ERROR "Consumer must use imported target ${package_target}")
    endif()
endforeach()

add_executable(installed_consumer main.cpp)
target_link_libraries(installed_consumer PRIVATE holoscan::video_decoder_op holoscan::video_encoder_op)
