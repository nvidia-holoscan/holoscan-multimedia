# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Evaluates the generated <name>Config.cmake the way find_package() would, minus the export-set
# include and the dependency lookups, which need the SDK and are covered by the installed-consumer
# check. The config
# calls check_required_components(), so a config generated without that macro fails right here with
# "Unknown CMake command" before a consumer can use anything.
#
# Usage: cmake -DCONFIG_FILE=<path to the generated Config.cmake> -P check_config_evaluates.cmake

if(NOT EXISTS "${CONFIG_FILE}")
  message(FATAL_ERROR "Generated package config not found: ${CONFIG_FILE}")
endif()

file(READ "${CONFIG_FILE}" config_text)
string(REGEX REPLACE "include\\([^\n]*\\.cmake\"\\)" "" config_text "${config_text}")

get_filename_component(config_dir "${CONFIG_FILE}" DIRECTORY)

# find_dependency() makes the whole config return early when a dependency is missing, and a real
# dependency's own config defines check_required_components() as a side effect. Either would hide
# exactly the defect this test exists for, so replace the macro with one that does nothing.
set(stub_dir "${config_dir}/stubs_for_test")
file(MAKE_DIRECTORY "${stub_dir}")
file(WRITE "${stub_dir}/CMakeFindDependencyMacro.cmake" "macro(find_dependency)\nendmacro()\n")
list(PREPEND CMAKE_MODULE_PATH "${stub_dir}")

set(stripped "${config_dir}/stripped_config_for_test.cmake")
file(WRITE "${stripped}" "${config_text}")
include("${stripped}")
file(REMOVE "${stripped}")
file(REMOVE_RECURSE "${stub_dir}")
message(STATUS "Generated package config evaluates: ${CONFIG_FILE}")
