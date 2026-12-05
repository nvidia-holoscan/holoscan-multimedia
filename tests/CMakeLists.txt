# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# C++ tests live beside the operator they cover (operators/<op>/tests). Only the Python suite is
# registered here, because it spans the whole module rather than one operator.

if(HOLOSCAN_MULTIMEDIA_BUILD_PYTHON OR SKBUILD)
    add_test(
        NAME pytest
        COMMAND ${Python_EXECUTABLE} -m pytest ${PROJECT_SOURCE_DIR}/tests/python/ -v --tb=short
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})

    # PYTHONPATH must be *prepended* so an ambient holoscan SDK install on PYTHONPATH stays visible.
    # Use ENVIRONMENT_MODIFICATION + path_list_prepend rather than splicing `:$ENV{PYTHONPATH}` into
    # ENVIRONMENT: splicing evaluates at configure time, and when the variable is empty it yields a
    # trailing colon that Python reads as `.` — silently adding the test CWD to sys.path.
    # SKIP_RETURN_CODE 5 covers the env-broken case where holoscan still isn't importable (pytest
    # collects zero items and exits 5).
    set_tests_properties(pytest PROPERTIES
        ENVIRONMENT_MODIFICATION "PYTHONPATH=path_list_prepend:${MULTIMEDIA_PYTHON_ROOT}"
        SKIP_RETURN_CODE 5
        LABELS "python")
endif()

# These checks inspect the package the module installs, which only exists when the package is
# configured (PKG_holoscan_multimedia, on by default with HOLOSCAN_MULTIMEDIA_BUILD_ALL). The
# Holoscan CLI configures a test run with just the application option, so without this guard they
# would fail there on a config file that was never generated.
if(PKG_holoscan_multimedia)
    # The installed package config must evaluate on its own. See check_config_evaluates.cmake.
    add_test(
        NAME package_config_evaluates
        COMMAND ${CMAKE_COMMAND}
            -DCONFIG_FILE=${CMAKE_BINARY_DIR}/pkg/holoscan-multimedia/holoscan-multimediaConfig.cmake
            -P ${PROJECT_SOURCE_DIR}/tests/cmake/check_config_evaluates.cmake)
    set_tests_properties(package_config_evaluates PROPERTIES LABELS "packaging")

    # The installed package must be usable by a separate project. See check_installed_consumer.cmake.
    add_test(
        NAME installed_package_consumer
        COMMAND ${CMAKE_COMMAND}
            -DBUILD_DIR=${CMAKE_BINARY_DIR}
            -DBUILD_CONFIG=$<CONFIG>
            -DCONSUMER_SOURCE=${PROJECT_SOURCE_DIR}/tests/installed_consumer
            -DWORK_DIR=${CMAKE_BINARY_DIR}/installed_consumer_work
            -Dholoscan_DIR=${holoscan_DIR}
            -DCUDAToolkit_ROOT=${CUDAToolkit_ROOT}
            -P ${PROJECT_SOURCE_DIR}/tests/cmake/check_installed_consumer.cmake)
    set_tests_properties(installed_package_consumer PROPERTIES LABELS "packaging")

    # The documented component install must be a complete package on its own.
    add_test(
        NAME installed_package_consumer_component_only
        COMMAND ${CMAKE_COMMAND}
            -DBUILD_DIR=${CMAKE_BINARY_DIR}
            -DBUILD_CONFIG=$<CONFIG>
            -DCONSUMER_SOURCE=${PROJECT_SOURCE_DIR}/tests/installed_consumer
            -DWORK_DIR=${CMAKE_BINARY_DIR}/installed_consumer_component_work
            -DCOMPONENT=${HOLOSCAN_MULTIMEDIA_INSTALL_COMPONENT}
            -Dholoscan_DIR=${holoscan_DIR}
            -DCUDAToolkit_ROOT=${CUDAToolkit_ROOT}
            -P ${PROJECT_SOURCE_DIR}/tests/cmake/check_installed_consumer.cmake)
    set_tests_properties(installed_package_consumer_component_only PROPERTIES LABELS "packaging")
else()
    message(STATUS "Packaging tests not registered (PKG_holoscan_multimedia=OFF)")
endif()

# Contract compatibility spans both codecs, but compiling these graphs needs no codec engine.
if(TARGET holoscan::video_decoder_op AND TARGET holoscan::video_encoder_op)
    # Installed GTest targets found in sibling operator test directories are not visible here.
    if(NOT TARGET GTest::gtest_main)
        find_package(GTest REQUIRED)
    endif()
    add_executable(test_port_contracts test_port_contracts.cpp)
    target_link_libraries(test_port_contracts PRIVATE
        holoscan::video_decoder_op holoscan::video_encoder_op GTest::gtest_main)
    include(GoogleTest)
    gtest_discover_tests(test_port_contracts DISCOVERY_MODE PRE_TEST PROPERTIES LABELS "unit")
endif()
