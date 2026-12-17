# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hardware requirements for modeling_v2 accuracy tests."""

import pytest

from tensorrt_llm._utils import CUASSERT, cudart


def require_multicast(num_gpus: int) -> None:
    """Check the first num_gpus visible devices before the test starts model workers."""
    (device_count,) = CUASSERT(cudart.cudaGetDeviceCount())
    if device_count < num_gpus:
        pytest.skip(f"Requires {num_gpus} CUDA GPUs; only {device_count} are visible")

    for device in range(num_gpus):
        (supported,) = CUASSERT(
            cudart.cudaDeviceGetAttribute(
                cudart.cudaDeviceAttr.cudaDevAttrMulticastSupported, device
            )
        )
        if not supported:
            pytest.skip(
                f"Requires NVLink multicast for the modeling_v2 communication kernels; "
                f"CUDA device {device} reports multicast support = 0. "
                "Switchless NVL4 systems do not support this capability; use an NVSwitch system."
            )
