# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 4.0)

project(holoscan_multimedia
    VERSION 1.0.0
    DESCRIPTION "Video encode, decode, and recording components for Holoscan pipelines."
    LANGUAGES CXX
)


set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------

if(NOT TARGET holoscan::core OR NOT TARGET holoscan::sensor_io)
    find_package(holoscan 5.1 REQUIRED COMPONENTS core sensor_io)
endif()

# ---------------------------------------------------------------------------
# Install layout
# ---------------------------------------------------------------------------
# Every install rule carries the component so a parent build can
# `cmake --install --component holoscan-multimedia`; destinations come from
# GNUInstallDirs, which is also what the SDK's own install rules use.
include(GNUInstallDirs)
set(HOLOSCAN_MULTIMEDIA_INSTALL_COMPONENT holoscan-multimedia)

# Keep the project license and third-party attributions with the native package.
install(FILES
    LICENSE
    NOTICE
    DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/holoscan-multimedia
    COMPONENT ${HOLOSCAN_MULTIMEDIA_INSTALL_COMPONENT})


# ---------------------------------------------------------------------------
# Build options
# ---------------------------------------------------------------------------
# Setting HOLOSCAN_MULTIMEDIA_BUILD_ALL=ON toggles every subcomponent on, as a simplified
# alternative to explicitly passing "-DOP_<*>=ON -DAPP_<*>=ON -DPKG_<*>=ON". It is used for
# building and packaging all supported components together in one default, common build
# environment, even if those components may not share a runtime environment.
#
# Module-namespaced rather than a bare BUILD_ALL, because a bare name collides when this module
# is nested in a parent build that has its own.
#
# Defaults to OFF so that a build environment which cannot supply every component's dependencies
# does not fail on components the caller never asked for.
option(HOLOSCAN_MULTIMEDIA_BUILD_ALL "Build all operators, applications, and packages." OFF)

# An explicit module setting wins over the CLI's language selection. Use normal
# variables for inherited defaults so reconfiguring with another language works.
if(NOT DEFINED HOLOSCAN_MULTIMEDIA_BUILD_PYTHON)
    if(DEFINED HOLOHUB_BUILD_PYTHON)
        set(HOLOSCAN_MULTIMEDIA_BUILD_PYTHON "${HOLOHUB_BUILD_PYTHON}")
    elseif(DEFINED HOLOSCAN_BUILD_PYTHON)
        set(HOLOSCAN_MULTIMEDIA_BUILD_PYTHON "${HOLOSCAN_BUILD_PYTHON}")
    else()
        set(HOLOSCAN_MULTIMEDIA_BUILD_PYTHON OFF)
    endif()
endif()

# Hardware decode tests need an NVDEC engine. A runner can have a GPU and still not expose one,
# and the tests would then attempt a decode session rather than skipping, so CI selects
# explicitly instead of inferring from device presence. This gates test *registration* only;
# HOLOSCAN_MULTIMEDIA_BUILD_TESTING still builds the executables, so compilation stays covered
# on runners that cannot run them.
option(HOLOSCAN_MULTIMEDIA_RUN_CODEC_TESTS
    "Register the hardware codec tests. Requires an NVDEC/NVENC engine." ON)

# Module tests live behind a module-namespaced flag rather than the standard
# CMake BUILD_TESTING variable. This lets a parent project (HoloHub, another
# module) keep its own BUILD_TESTING setting independent of whether *this*
# module's tests are built. Defaults ON when standalone, OFF when nested.
if(NOT DEFINED HOLOSCAN_MULTIMEDIA_BUILD_TESTING)
    if(PROJECT_IS_TOP_LEVEL)
        set(HOLOSCAN_MULTIMEDIA_BUILD_TESTING ON
            CACHE BOOL "Build the multimedia module's CTest and pytest suites")
    else()
        set(HOLOSCAN_MULTIMEDIA_BUILD_TESTING OFF
            CACHE BOOL "Build the multimedia module's CTest and pytest suites")
    endif()
endif()

# ---------------------------------------------------------------------------
# Python provider and SDK discovery metadata share the CLI's build-tree root.
# ---------------------------------------------------------------------------
if(NOT DEFINED HOLOSCAN_PYTHON_MODULE_ROOT)
    set(HOLOSCAN_PYTHON_MODULE_ROOT "${PROJECT_BINARY_DIR}/python/lib")
endif()
set(MULTIMEDIA_PYTHON_ROOT "${HOLOSCAN_PYTHON_MODULE_ROOT}")
set(MULTIMEDIA_PYTHON_PKG_DIR "${MULTIMEDIA_PYTHON_ROOT}/holoscan_multimedia")
if(HOLOSCAN_MULTIMEDIA_BUILD_PYTHON OR SKBUILD)
    add_subdirectory(python)
endif()

# ---------------------------------------------------------------------------
# CMake helpers
# ---------------------------------------------------------------------------
# HoloHubConfigHelpers.cmake provides add_holohub_application/operator/package
# which gate each subproject on its own option (APP_/OP_/PKG_<name>). The
# helpers ship with the HoloHub CLI and are copied into this module's cmake/
# directory by the cookiecutter post-gen hook so the project also builds
# without a HoloHub clone.
list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(HoloHubConfigHelpers)

# Codec backend dependency. Defines
# holoscan::multimedia::video_codec_headers — see cmake/VideoCodecDependency.cmake
# for why the headers come from ffnvcodec rather than the Video Codec SDK
# archive, and DEVELOPER.md for the backend architecture this feeds.
include(VideoCodecDependency)

# GoogleTest version used when the system does not provide one. Declared here
# rather than in tests/cpp so the pin is visible alongside the other
# dependency pins.
set(GTEST_VERSION "v1.15.2" CACHE STRING "GoogleTest tag used when no system GTest is found")

# ---------------------------------------------------------------------------
# Subprojects
# ---------------------------------------------------------------------------
# pkg/ must come *before* operators/ and applications/: add_holohub_package()
# inside pkg/ uses set(... CACHE BOOL "" FORCE) to flip OP_<x>=ON / APP_<x>=ON
# when its PKG_<name> option is ON, and the operator/application macros that
# read those values run their `option(OP_<x> ... ${HOLOSCAN_MULTIMEDIA_BUILD_ALL})` calls when
# their subdirectories are processed — those bind the cache value the FIRST
# time option() is encountered, so the FORCE has to happen before then.

# enable_testing() must precede the operator subdirectories: C++ tests live beside the operator
# they cover, and gtest_discover_tests() there registers nothing at all if CTest has not been
# enabled by the time that subdirectory is processed — silently, with a green build and an empty
# suite.
if(HOLOSCAN_MULTIMEDIA_BUILD_TESTING)
    enable_testing()
endif()

# Order matters here, and the reason is not obvious.
#
# pkg/ first: add_holohub_package() FORCEs OP_<x>=ON / APP_<x>=ON when its PKG_<name> is enabled,
# and option() binds its cache value the first time it is evaluated, so the FORCE has to happen
# before the subdirectory declaring those options is processed.
#
# applications/ before operators/: add_holohub_application(... DEPENDS OPERATORS <op>) FORCEs
# OP_<op>=ON while the application is processed. With HOLOSCAN_MULTIMEDIA_BUILD_ALL defaulting
# OFF, an operator whose only enabler is an application dependency is skipped entirely when
# operators/ runs first, and the application then fails to configure against a target that was
# never defined. The Holoscan CLI configures with -DAPP_<name>=ON alone, so this is the path CI
# actually takes.
add_subdirectory(pkg)
add_subdirectory(applications)
add_subdirectory(operators)

if(HOLOSCAN_MULTIMEDIA_BUILD_TESTING)
    add_subdirectory(tests)
endif()

# ---------------------------------------------------------------------------
# Packaging
# ---------------------------------------------------------------------------
# Debian / wheel packaging lives under pkg/. pkg/CMakeLists.txt calls
# add_holohub_package(holoscan-multimedia OPERATORS video_decoder_op video_encoder_op
# APPLICATIONS h264_decode_example), which defines the
# PKG_holoscan_multimedia option, FORCEs the OP_/APP_ deps to ON when the
# package is enabled, and enters pkg/holoscan-multimedia/CMakeLists.txt
# for the holohub_configure_deb() call.
