# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# This file is entered via add_holohub_package(holoscan-multimedia ...) in
# pkg/CMakeLists.txt, which only fires when PKG_holoscan_multimedia is ON.
include(holohub_configure_deb)

holohub_configure_deb(
    NAME        "holoscan-multimedia"
    DESCRIPTION "${PROJECT_DESCRIPTION}"
    VERSION     "${PROJECT_VERSION}"
    VENDOR      "NVIDIA"
    CONTACT     "amukherjea@nvidia.com"
    DEPENDS     "holoscan-core (>= 5.1.0~), holoscan-core (<< 5.2.0~)"
    COMPONENTS  "${HOLOSCAN_MULTIMEDIA_INSTALL_COMPONENT}"
    EXPORT_NAME "holoscan_multimedia_targets"
    EXPORT_COMPONENT "${HOLOSCAN_MULTIMEDIA_INSTALL_COMPONENT}"
)
