# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Reuse the SDK/CLI interpreter selection for installation and tests.
if(Python3_EXECUTABLE)
    set(Python_EXECUTABLE "${Python3_EXECUTABLE}")
endif()
find_package(Python 3.12 REQUIRED COMPONENTS Interpreter)
set(Python_EXECUTABLE "${Python_EXECUTABLE}" PARENT_SCOPE)
if(NOT DEFINED HOLOSCAN_PYTHON_INSTALL_DIR)
    set(HOLOSCAN_PYTHON_INSTALL_DIR
        "${CMAKE_INSTALL_LIBDIR}/python${Python_VERSION_MAJOR}.${Python_VERSION_MINOR}/site-packages")
endif()

if(SKBUILD)
    # The backend owns dist-info. The SDK wheel helper requires an extension
    # target; this provider is pure Python until operator bindings are added.
    install(FILES "${MULTIMEDIA_PYTHON_PKG_DIR}/__init__.py"
        DESTINATION holoscan_multimedia
        COMPONENT holoscan-wheel-multimedia EXCLUDE_FROM_ALL)
else()
    if(NOT COMMAND holoscan_install_python_module_metadata)
        message(FATAL_ERROR "The Holoscan SDK must provide holoscan_install_python_module_metadata()")
    endif()
    holoscan_install_python_module_metadata(
        MODULE multimedia REQUIRES "holoscan-core-cu13==5.1.0")
    install(FILES "${MULTIMEDIA_PYTHON_PKG_DIR}/__init__.py"
        DESTINATION "${HOLOSCAN_PYTHON_INSTALL_DIR}/holoscan_multimedia"
        COMPONENT holoscan-multimedia-python_libs)
endif()

configure_file(holoscan_multimedia/__init__.py
    "${MULTIMEDIA_PYTHON_PKG_DIR}/__init__.py" COPYONLY)
