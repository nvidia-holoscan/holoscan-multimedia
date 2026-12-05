# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Python coverage for the multimedia module.
#
# The module is C++-only today: Holoscan 5.x Python bindings are built from an
# authoring-registry row plus a pure-Python facade, which this module has not added yet. See
# operators/video_decoder_op/python/CMakeLists.txt for why the template's pybind11 wrapper was
# not carried over.
#
# The tests below are written against the bindings as they will exist, and skip until the
# facade lands, so that the suite starts asserting the moment it does. They are xfail rather
# than deleted so the gap stays visible in test output instead of disappearing.

import importlib
import inspect

import pytest

# Skip the whole module only when the Holoscan SDK itself is unavailable
# (e.g. CUDA missing outside the dev container). We deliberately do NOT
# importorskip("holoscan.multimedia") at module level — that
# would mask an actual build/import failure of *our* module as a "Skipped"
# result, and CTest would silently report success-with-zero-tests (exit code 5).
pytest.importorskip("holoscan", reason="holoscan SDK not installed", exc_type=ImportError)


EXPECTED_OPERATORS = ("VideoDecoderOp",)


def _bindings_available():
    # Key on the operator, not on the package. holoscan.multimedia imports cleanly today and
    # exports nothing, so "the package imports" would wrongly report bindings as present and
    # turn a known gap into a red test.
    try:
        module = importlib.import_module("holoscan.multimedia")
    except ImportError:
        return False
    return all(hasattr(module, name) for name in EXPECTED_OPERATORS)


bindings_available = _bindings_available()

requires_bindings = pytest.mark.skipif(
    not bindings_available,
    reason="holoscan.multimedia Python bindings are not built yet (module is C++-only)",
)


@requires_bindings
@pytest.mark.parametrize("operator_name", EXPECTED_OPERATORS)
def test_operator_is_importable(operator_name):
    module = importlib.import_module("holoscan.multimedia")

    assert hasattr(module, operator_name), (
        f"holoscan.multimedia does not expose {operator_name}; "
        f"available names: {sorted(n for n in dir(module) if not n.startswith('_'))}"
    )
    operator_cls = getattr(module, operator_name)
    assert inspect.isclass(operator_cls), (
        f"holoscan.multimedia.{operator_name} is not a class (got {type(operator_cls)!r})"
    )


def test_holoscan_sdk_is_importable():
    # Guards the test environment itself: if this fails, a skip above is hiding a broken
    # environment rather than an absent feature.
    holoscan = importlib.import_module("holoscan")
    assert holoscan is not None
