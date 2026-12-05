# syntax=docker/dockerfile:1

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Development container for Holoscan Multimedia.
#
# Extends the Holoscan SDK image with the build tools needed to configure,
# compile, and test the module from a live source mount. No source is copied
# into the image; the project tree is bind-mounted by the holoscan-cli at
# /workspace/multimedia when the container is launched.
#
# Build & run via the holoscan-cli wrapper (recommended):
#   ./holoscan_multimedia run-container
#
# Manual build (without the CLI):
#   Set HOLOSCAN_CLI_BASE_IMAGE to an available compatible SDK image first.
#   docker build --build-arg BASE_IMAGE="$HOLOSCAN_CLI_BASE_IMAGE" -t holoscan-multimedia .

ARG BASE_IMAGE
FROM ${BASE_IMAGE}

ARG DEBIAN_FRONTEND=noninteractive

# Install the wrapper-pinned holoscan-cli; copying only the wrapper keeps
# this layer cached until the pin changes.
COPY --chmod=755 holoscan_multimedia /tmp/scripts/
RUN /tmp/scripts/holoscan_multimedia env-info

RUN apt-get update \
    && apt-get install --no-install-recommends -y \
        libgtest-dev \
        clang-format \
        pkg-config \
        git \
    && rm -rf /var/lib/apt/lists/*

# NVDEC / NVENC API headers.
#
# These are the ffnvcodec headers, which carry an MIT notice and declare the
# cuvid and NVENC entry points. They are headers only: dynlink_loader.h
# resolves libnvcuvid and libnvidia-encode at run time from the installed
# driver, so nothing driver-owned is baked into this image.
#
# The tag pins the minimum driver version — n13.0.19.1 requires Linux driver
# 570.0 or newer. Keep it in sync with FFNVCODEC_VERSION in
# cmake/VideoCodecDependency.cmake and the driver floor in README.md.
ARG FFNVCODEC_VERSION=n13.0.19.1
RUN git clone --depth 1 --branch ${FFNVCODEC_VERSION} \
        https://github.com/FFmpeg/nv-codec-headers.git /tmp/nv-codec-headers \
    && make -C /tmp/nv-codec-headers install PREFIX=/usr/local \
    && rm -rf /tmp/nv-codec-headers

# Python tooling: pytest-timeout for tests, build + scikit-build-core for
# `./holoscan_multimedia package --pkg-generator WHEEL` (drives `python -m build`).
RUN pip install --no-cache-dir pytest-timeout build scikit-build-core
