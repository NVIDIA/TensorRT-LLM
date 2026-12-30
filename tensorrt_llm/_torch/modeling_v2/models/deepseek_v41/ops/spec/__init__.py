# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import torch


def sm107_kernel_available(build) -> bool:
    """Whether this process runs ``build``'s CuTe DSL kernel: an SM107 device and a build with tcgen05 (load time)."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        return False
    try:
        build()
    except ImportError:  # no CuTe DSL, or none with tcgen05: the caller keeps its stock path
        return False
    return True
