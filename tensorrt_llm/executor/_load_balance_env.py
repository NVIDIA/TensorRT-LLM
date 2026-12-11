# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Configure process-start CUDA settings for opt-in MoE load balancing.

Keep this module free of GPU imports: it runs before argument validation and
worker initialization are allowed to probe CUDA.
"""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..llmapi.llm_args import MoeConfig

LAUNCH_QUEUES_ENV = "CUDA_SCALE_LAUNCH_QUEUES"
_FROM_ENVIRON = object()


def configure_moe_launch_queues(
    moe_config: MoeConfig | None,
    env_overrides: dict[str, Any] | None = None,
    *,
    initial_setting: Any = _FROM_ENVIRON,
) -> dict[str, Any] | None:
    """Configure the per-layer dynamic EPLB launch queue before CUDA setup.

    ``moe_config`` must already be validated. Standard EPLB and configurations
    without a load balancer leave the environment and overrides untouched.
    CUDA has no supported operation to resize existing launch queues here.
    The late-init guard detects PyTorch initialization; external CUDA users
    must still arrange for this setting before initializing their contexts.

    ``initial_setting`` is this process's ``CUDA_SCALE_LAUNCH_QUEUES`` before
    the caller replayed ``env_overrides``: an existing CUDA context was created
    with that value, not with the replayed one. It defaults to the current
    environment.
    """
    if moe_config is not None:
        moe_config.resolve_load_balancer_compatibility()
    load_balancer = getattr(moe_config, "load_balancer", None)
    if getattr(load_balancer, "mode", None) != "per_layer_dynamic":
        return env_overrides

    name = LAUNCH_QUEUES_ENV
    if initial_setting is _FROM_ENVIRON:
        initial_setting = os.environ.get(name)
    torch = sys.modules.get("torch")
    if initial_setting != "4x" and torch is not None and torch.cuda.is_initialized():
        raise RuntimeError(
            "Per-layer dynamic EPLB requires CUDA_SCALE_LAUNCH_QUEUES=4x "
            "before CUDA initialization. Restart the process with that "
            "environment setting or construct the LLM before using CUDA."
        )

    overrides = dict(env_overrides or {})
    overrides[name] = "4x"
    os.environ[name] = "4x"
    return overrides


def uses_collective_shutdown(llm_args: Any) -> bool:
    """Return whether executor teardown must release collective GPU resources together.

    Per-layer dynamic EPLB fabric arenas and TP=2 attention-DP CSA2 PeerOffload V2
    sessions both require an all-rank collective release before exports are freed.
    Every other configuration keeps the best-effort, rank-local teardown.
    """
    moe_config = getattr(llm_args, "moe_config", None)
    load_balancer = getattr(moe_config, "load_balancer", None)
    if getattr(load_balancer, "mode", None) == "per_layer_dynamic":
        return True
    sparse_cfg = getattr(llm_args, "sparse_attention_config", None)
    if getattr(sparse_cfg, "algorithm", None) != "csa2":
        return False
    get_offload = getattr(sparse_cfg, "get_kv_cache_offload_config", None)
    if callable(get_offload) and get_offload() is not None:
        return False
    import os

    if os.environ.get("TRTLLM_CSA2_PEER_OFFLOAD_V2", "1").strip() == "0":
        return False
    if os.environ.get("TRTLLM_CSA2_PEER_OFFLOAD_MIN_GAP_US", "500").strip() == "0":
        return False
    tp = getattr(llm_args, "tensor_parallel_size", 1)
    adp = getattr(llm_args, "enable_attention_dp", False)
    pp = getattr(llm_args, "pipeline_parallel_size", 1)
    cp = getattr(llm_args, "context_parallel_size", 1)
    max_tokens = getattr(llm_args, "max_num_tokens", None)
    return bool(
        tp == 2 and adp and pp == 1 and cp == 1 and (max_tokens is None or int(max_tokens) >= 4096)
    )
