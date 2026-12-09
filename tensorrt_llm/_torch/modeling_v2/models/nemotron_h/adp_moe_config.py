# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ultra ADP4 expert exchange settings resolved before graph capture."""

import os


def compact_moe_enabled(backend: str) -> bool:
    default = "1" if backend == "CUTEDSL" else "0"
    return os.environ.get("TRTLLM_ULTRA_ADP4_COMPACT_MOE", default) == "1"
