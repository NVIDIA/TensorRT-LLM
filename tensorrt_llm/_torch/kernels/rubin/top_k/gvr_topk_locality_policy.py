# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Select row-local execution for a streaming workload on the available hardware."""

import torch


def is_rubin_sm(sm_version: int) -> bool:
    """Whether the architecture has validated Rubin routing and locality support."""
    return sm_version == 107


def choose_locality(
    dtype: torch.dtype,
    k: int,
    n: int,
    rows: int,
    sms: int | None,
    sm_version: int,
    *,
    l2_bytes: int | None = None,
) -> tuple[str, None] | None:
    """Require enough rows to occupy the SMs and more logical input than fits in L2.

    With no partition yet, the caller checks SM coverage after resource creation.
    A returned budget of None requests the driver's native co-scheduling granularity.
    Allocation ownership and the compiled kernel's cluster size are checked at bind time.
    """
    if not is_rubin_sm(sm_version) or rows < 1 or k not in (512, 1024, 2048) or n <= k:
        return None
    if sms is not None and not 0 < sms <= rows:
        return None
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return None
    if l2_bytes is None:
        l2_bytes = torch.cuda.get_device_properties(torch.cuda.current_device()).L2_cache_size
    if l2_bytes <= 0 or rows * n * dtype.itemsize <= l2_bytes:
        return None
    return "local_preserve", None
