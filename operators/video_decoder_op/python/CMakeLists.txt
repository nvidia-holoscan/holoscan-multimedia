# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Python bindings are not built yet — deliberately, not by oversight.
#
# The HoloHub module template ships a pybind11 binding that subclasses holoscan::Operator and
# drives it through Fragment/OperatorSpec/Arg. That is the Holoscan 4.x operator model. This
# module targets the Holoscan 5.x contract (Operator<>, typed Input/Output ports, expected<>,
# Contract), where Python bindings are built differently:
#
#   * nanobind rather than pybind11;
#   * the C++ side registers an authoring-registry row for the operator (compare
#     holoscan::visualization::register_holoviz_operator_catalog) instead of exporting a
#     constructor-shaped wrapper class;
#   * the user-facing API is a pure-Python facade package over that row.
#
# Porting the template's wrapper would not have produced working bindings; it would have
# produced a file that compiles against headers this module does not use.
#
# The pattern to follow is the Visualization module's Python operator package, which is merged:
# a provider package plus a stable-ABI extension, a `holoscan.modules` entry point publishing the
# identity-preserving alias, a hand-authored registry row translating a closed tagged-dictionary
# grammar into the typed C++ constructor, and a separately owned member wheel carrying PEP 561
# stubs and py.typed. Bindings land here in their own change, at which point this directory gains
# the extension and python/holoscan_multimedia/ gains the facade.
#
# Until then the module is C++-only, which metadata.json and the README state.
