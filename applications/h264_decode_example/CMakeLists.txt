# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Only the C++ pipeline is shipped. The module has no Python bindings yet (see
# operators/video_decoder_op/python/CMakeLists.txt), so a Python example would import a symbol
# that does not exist — a worse starting point for a reader than no example at all. The Python
# example returns with the bindings.
add_subdirectory(cpp)
