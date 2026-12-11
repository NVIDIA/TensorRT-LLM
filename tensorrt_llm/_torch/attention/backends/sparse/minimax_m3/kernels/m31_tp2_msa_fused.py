# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The one-kernel Q8KV4 top-16 select under the name its callers import (see `msa_fused_select`)."""

from .msa_fused_select import (  # noqa: F401
    TOPK,
    decode_bound,
    enable,
    enabled,
    log_engaged,
    new_table,
    registered_table,
    select_token_major,
    select_waits_on_grid,
)

__all__ = [
    "TOPK",
    "decode_bound",
    "enable",
    "enabled",
    "log_engaged",
    "new_table",
    "registered_table",
    "select_token_major",
    "select_waits_on_grid",
]
