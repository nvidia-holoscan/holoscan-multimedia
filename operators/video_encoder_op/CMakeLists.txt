# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(CUDAToolkit REQUIRED)

add_library(video_encoder_op
    video_encoder_op.cpp
    detail/nvenc_backend.cpp
)
add_library(holoscan::video_encoder_op ALIAS video_encoder_op)

include(GNUInstallDirs)  # defines CMAKE_INSTALL_INCLUDEDIR, used just below
target_compile_features(video_encoder_op PUBLIC cxx_std_20)
target_include_directories(video_encoder_op PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/operators>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

# Codec API headers (ffnvcodec, MIT), a private implementation detail: a consumer linking
# holoscan::video_encoder_op has no business needing them. Linking a static library PRIVATE still
# writes the dependency into its exported interface as $<LINK_ONLY:...>, and the installed package
# has no such target, so the link is wrapped in BUILD_INTERFACE to keep it out of the export.
target_link_libraries(video_encoder_op
    PRIVATE "$<BUILD_INTERFACE:holoscan::multimedia::video_codec_headers>")

target_link_libraries(video_encoder_op
    # video_encoder_op.hpp exposes Input<Tensor> and Output<schema::ImageT>, so both the core
    # and sensor_io headers are part of this target's API surface, not just its build.
    PUBLIC
        holoscan::core
        holoscan::sensor_io
    PRIVATE
        # The backend uses the CUDA driver API (contexts, device allocations) directly; the
        # operator uses the runtime API for its stream-ordered copies.
        CUDA::cuda_driver
        CUDA::cudart
        # dynlink_loader.h resolves the nvenc entry points with dlopen/dlsym.
        ${CMAKE_DL_LIBS}
)

set_target_properties(video_encoder_op PROPERTIES
    EXPORT_NAME video_encoder_op
    POSITION_INDEPENDENT_CODE ON)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set_property(TARGET video_encoder_op PROPERTY INSTALL_RPATH "\$ORIGIN")
endif()

# detail/ is deliberately absent from the install: the encoder backend interface would otherwise
# pull the ffnvcodec and CUDA driver headers into the include path of every consumer, and adding
# a backend could then change this module's public API. See DEVELOPER.md for the boundary
# declaration.
install(FILES video_encoder_op.hpp
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/video_encoder_op
    COMPONENT ${HOLOSCAN_MULTIMEDIA_INSTALL_COMPONENT})

# Add the operator to an export set. The package layer installs the set and
# generates the CMake config — see holohub_configure_deb(... EXPORT_NAME ...) in
# pkg/holoscan-multimedia/CMakeLists.txt — so downstream projects
# can find_package(holoscan-multimedia) and link
# holoscan::video_encoder_op.
install(TARGETS video_encoder_op
    EXPORT holoscan_multimedia_targets
    COMPONENT ${HOLOSCAN_MULTIMEDIA_INSTALL_COMPONENT})

# Tests live with the operator they cover, so an operator added later brings its own without
# editing a shared test directory. Gated here rather than in a shared tests/CMakeLists.txt so
# that find_package(GTest) is not required by a build that only wants the operator.
if(HOLOSCAN_MULTIMEDIA_BUILD_TESTING)
    add_subdirectory(tests)
endif()
