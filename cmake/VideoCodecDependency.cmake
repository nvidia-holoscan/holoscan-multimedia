# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Video Codec SDK header dependency.
#
# Defines the INTERFACE target `holoscan::multimedia::video_codec_headers`,
# which carries the NVDEC (cuvid) and NVENC API declarations.
#
# Why the ffnvcodec headers rather than the Video Codec SDK download:
#
#   * License. The ffnvcodec headers carry an MIT notice ("This copyright
#     notice applies to this header file only", NVIDIA Corporation), so they
#     can sit in a build that produces redistributable artifacts. The Video
#     Codec SDK archive as a whole is governed by the NVIDIA Software
#     Developer License Agreement, which is a different question and one this
#     module deliberately does not need to answer.
#
#   * Linkage. ffnvcodec ships dynlink_loader.h, which resolves libnvcuvid and
#     libnvidia-encode at run time via dlopen. The module therefore has no
#     link-time dependency on a driver library and nothing driver-owned is
#     redistributed — the runtime comes from whatever driver is installed.
#
# The ffnvcodec version determines the minimum driver version. Keep
# FFNVCODEC_VERSION in sync with the driver floor documented in README.md:
# n13.0.19.1 corresponds to Video Codec SDK 13.0 and requires Linux driver
# 570.0 or newer, which is the floor this module declares.

include_guard(GLOBAL)

set(FFNVCODEC_VERSION "n13.0.19.1" CACHE STRING
    "ffnvcodec (nv-codec-headers) tag supplying the NVDEC/NVENC API headers")

set(FFNVCODEC_REPOSITORY "https://github.com/FFmpeg/nv-codec-headers.git" CACHE STRING
    "Repository supplying the ffnvcodec headers")

# INTERFACE IMPORTED rather than a real INTERFACE target: an imported target is never part of
# an export set, so CMake does not demand that it be installed. That does not stop an exported
# static library that links it from naming it in its installed interface, which the installed
# package cannot resolve, so such a link must be wrapped in $<BUILD_INTERFACE:...>. GLOBAL
# because the operator subdirectories consume it.
add_library(holoscan::multimedia::video_codec_headers INTERFACE IMPORTED GLOBAL)

# Prefer an ffnvcodec already present on the system (the dev container installs
# one, and distributions package it as nv-codec-headers / ffnvcodec-headers).
# Fall back to fetching the pinned tag so a bare checkout still configures.
# NOTE: the pkg_check_modules prefix must not be FFNVCODEC. That call defines
# <prefix>_VERSION unconditionally, which would overwrite the FFNVCODEC_VERSION
# tag set above — with an empty string when the module is absent — and the
# FetchContent fallback below would then clone no tag at all.
# The pinned tag is nX.Y.Z.W; the pkg-config module reports X.Y.Z.W. Require at least that,
# so a system package older than the Video Codec SDK release behind our driver floor is
# rejected rather than silently used.
string(REGEX REPLACE "^n" "" FFNVCODEC_PKGCONFIG_VERSION "${FFNVCODEC_VERSION}")
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(PC_FFNVCODEC QUIET "ffnvcodec>=${FFNVCODEC_PKGCONFIG_VERSION}")
endif()

if(PC_FFNVCODEC_FOUND)
    message(STATUS "ffnvcodec: using system headers (version ${PC_FFNVCODEC_VERSION})")
    target_include_directories(holoscan::multimedia::video_codec_headers
        INTERFACE ${PC_FFNVCODEC_INCLUDE_DIRS})
else()
    message(STATUS "ffnvcodec: system headers not found, fetching ${FFNVCODEC_VERSION}")
    include(FetchContent)
    FetchContent_Declare(ffnvcodec
        GIT_REPOSITORY ${FFNVCODEC_REPOSITORY}
        GIT_TAG        ${FFNVCODEC_VERSION}
        GIT_SHALLOW    TRUE
    )
    # Header-only: populate without configuring, there is no CMake project here.
    FetchContent_MakeAvailable(ffnvcodec)
    target_include_directories(holoscan::multimedia::video_codec_headers
        INTERFACE $<BUILD_INTERFACE:${ffnvcodec_SOURCE_DIR}/include>)
endif()

# dynlink_loader.h calls dlopen/dlsym.
find_package(Threads REQUIRED)
target_link_libraries(holoscan::multimedia::video_codec_headers
    INTERFACE ${CMAKE_DL_LIBS} Threads::Threads)
