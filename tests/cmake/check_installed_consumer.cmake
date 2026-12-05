# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Installs the built module into a scratch prefix, then configures, builds and runs a separate
# consumer project against only that prefix. This is the check that the exported targets are
# closed: every target the export references has to be either installed or rediscovered by the
# package config, or the consumer fails at configure or generate time.
#
# Usage: cmake -DBUILD_DIR=<producer build> -DCONSUMER_SOURCE=<dir> -DWORK_DIR=<scratch>
#              -Dholoscan_DIR=<SDK config dir> [-DCUDAToolkit_ROOT=<dir>] [-DCOMPONENT=<name>]
#              [-DBUILD_CONFIG=<configuration>] -P check_installed_consumer.cmake
#
# With COMPONENT, only that install component is installed, which is how a parent build or a user
# following the documented `cmake --install --component` route gets the package. Without it, every
# component is installed, which cannot tell a component that is missing a file from a complete one.

foreach(required BUILD_DIR CONSUMER_SOURCE WORK_DIR holoscan_DIR)
  if(NOT DEFINED ${required} OR "${${required}}" STREQUAL "")
    message(FATAL_ERROR "${required} is required")
  endif()
endforeach()

function(run_step description)
  execute_process(COMMAND ${ARGN}
                  RESULT_VARIABLE result
                  OUTPUT_VARIABLE output
                  ERROR_VARIABLE output)
  if(NOT result EQUAL 0)
    message(FATAL_ERROR "${description} failed (${result}):\n${output}")
  endif()
endfunction()

# An explicitly empty single-config build must stay empty: installing it as Release
# omits the generated no-config target exports.
if(NOT DEFINED BUILD_CONFIG)
  set(BUILD_CONFIG "${CMAKE_BUILD_TYPE}")
endif()

set(config_args)
if(BUILD_CONFIG)
  list(APPEND config_args --config "${BUILD_CONFIG}")
endif()

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

set(install_args --install "${BUILD_DIR}" --prefix "${WORK_DIR}/install"
    ${config_args})
if(COMPONENT)
  list(APPEND install_args --component "${COMPONENT}")
endif()
run_step("Installing the module" "${CMAKE_COMMAND}" ${install_args})

set(documentation_dir "${WORK_DIR}/install/share/doc/holoscan-multimedia")
foreach(document LICENSE NOTICE)
  if(NOT EXISTS "${documentation_dir}/${document}")
    message(FATAL_ERROR
      "Installed module is missing ${documentation_dir}/${document}")
  endif()
endforeach()

set(configure_args -S "${CONSUMER_SOURCE}" -B "${WORK_DIR}/consumer"
    "-DCMAKE_PREFIX_PATH=${WORK_DIR}/install" "-Dholoscan_DIR=${holoscan_DIR}"
    "-DHOLOSCAN_TEST_INSTALL_PREFIX=${WORK_DIR}/install"
    "-DCMAKE_BUILD_TYPE=${BUILD_CONFIG}")
if(CUDAToolkit_ROOT)
  list(APPEND configure_args "-DCUDAToolkit_ROOT=${CUDAToolkit_ROOT}")
endif()
run_step("Configuring the installed-package consumer" "${CMAKE_COMMAND}" ${configure_args})
run_step("Building the installed-package consumer" "${CMAKE_COMMAND}" --build
         "${WORK_DIR}/consumer" ${config_args})
message(STATUS "Installed-package consumer configures and links: ${WORK_DIR}/consumer")
