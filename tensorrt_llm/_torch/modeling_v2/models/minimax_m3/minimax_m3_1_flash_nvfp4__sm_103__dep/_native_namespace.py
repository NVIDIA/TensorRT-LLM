# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The torch namespace the family library defines this ModelCore's native ops in.

CMake names it from the ModelCore directory, `mv2_<family>_<target>`, whenever the build compiles the ModelCore, and
`load_target_ops` imports the fakes as soon as the library carries it. `namespace_of` answers the same name only for a
ModelCore the family's `route` returns, so the fakes take the name from here and register where the schemas are.
"""

NATIVE_NAMESPACE = "mv2_minimax_m3_minimax_m3_1_flash_nvfp4_sm_103_dep"
