# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""V2 MoE adapter for per-family recipes with a controlled routing load."""

from .moe_module import MoeV2ModuleAdapter


class MoeV2FakedAdapter(MoeV2ModuleAdapter):
    """Reuse the V2 MoE recipe dispatcher with the forced-routing recipes."""

    name = "moe_faked"
    impl = "v2_faked"


__all__ = ["MoeV2FakedAdapter"]
