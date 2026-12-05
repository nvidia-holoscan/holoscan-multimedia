# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise SDK discovery in fresh interpreters, independently of operator bindings."""

import subprocess
import sys

import pytest

pytest.importorskip("holoscan", reason="holoscan SDK not installed", exc_type=ImportError)


@pytest.mark.parametrize("first", ["holoscan_multimedia", "holoscan.multimedia"])
def test_provider_alias_identity(first):
    subprocess.run(
        [
            sys.executable,
            "-c",
            f"import importlib; importlib.import_module({first!r}); "
            "provider = importlib.import_module('holoscan_multimedia'); "
            "alias = importlib.import_module('holoscan.multimedia'); "
            "assert provider is alias",
        ],
        check=True,
    )
