# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Holoscan Multimedia — video encode, decode, and recording components.

This package has no operators yet. The module is C++-only at present: its operators target the
Holoscan 5.x contract, whose Python bindings are built from an authoring-registry row plus a
pure-Python facade rather than from a constructor-shaped pybind11 wrapper. That facade has not
been added yet.

Until then, importing this package succeeds and exports nothing. It deliberately does not raise:
a package that fails to import cannot tell the caller *why*, and a bare ImportError here would
be indistinguishable from a broken installation. Use the C++ API in the meantime --
``#include <video_decoder_op/video_decoder_op.hpp>`` and link ``holoscan::video_decoder_op``.
"""

__all__: list[str] = []
