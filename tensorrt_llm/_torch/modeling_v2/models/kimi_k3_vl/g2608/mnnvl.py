# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The multi-node NVLink memory classes the target allocates its Helix tail and pair-exchange
workspaces with, at this tree's module path.

The target uses ``MnnvlMemory.initialize``, ``MnnvlMemory.supports_mnnvl``, the
``HelixCpMnnvlMemory(mapping, nbytes)`` constructor with its ``ptr`` and ``rank_stride``, and
``HelixCpMnnvlMemory.get_comm(mapping)``; this tree's classes have the same interface.
"""

from tensorrt_llm._mnnvl_utils import HelixCpMnnvlMemory, MnnvlMemory

__all__ = ["HelixCpMnnvlMemory", "MnnvlMemory"]
