# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level methods of KV cache manager v2: the base class and first N / last N."""

from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods.first_last_n import FirstLastNPolicy
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods.level_method import (
    KvLevelPolicy,
    StepInfo,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.transfer import (
    GPU_HI,
    GPU_LO,
    BlockInfo,
    LayerGroupInfo,
    LevelInfo,
    ManagerLevelApi,
    PoolGroupInfo,
    TransferResult,
    request_id_of,
)

__all__ = [
    "GPU_HI",
    "GPU_LO",
    "BlockInfo",
    "FirstLastNPolicy",
    "KvLevelPolicy",
    "LayerGroupInfo",
    "LevelInfo",
    "ManagerLevelApi",
    "PoolGroupInfo",
    "StepInfo",
    "TransferResult",
    "level_policy_class",
    "level_policy_name",
    "request_id_of",
]


def level_policy_name(policy_config) -> str:
    """The name of a policy configuration of a level layout (``first_last_n``)."""
    return policy_config.name


def level_policy_class(name: str) -> type:
    """The class of the policy a level layout names: ``FirstLastNPolicy``; the base class for any other name."""
    return FirstLastNPolicy if name == "first_last_n" else KvLevelPolicy
