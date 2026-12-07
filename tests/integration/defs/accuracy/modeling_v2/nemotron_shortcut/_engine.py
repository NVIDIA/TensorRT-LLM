# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from contextlib import contextmanager

import pytest
import torch

from tensorrt_llm import LLM
from tensorrt_llm._torch.modeling_v2 import MODELING_V2_VALIDATE_ENV
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import archs
from tensorrt_llm._utils import get_sm_version

from .._env import scoped_env_overrides

BF16_MEMORY_MIB = archs.MIN_FULL_LAYOUT_GIB * 1024


def default_parallel_layout(precision: str) -> tuple[int, int, int]:
    """Return (tp_size, moe_tp_size, moe_ep_size) for the current GPU and precision."""
    if get_sm_version() == 90:
        if precision == "bf16":
            return 8, 2, 4
        if torch.cuda.get_device_properties(0).total_memory / (1024**3) < 100:
            # 80 GiB H100 uses 8 ranks for quantized checkpoints.
            return 8, 2, 4
    return 4, 2, 2


def require_four_rank_platform(precision):
    # Only quantized checkpoints fit on four GB200/H200 GPUs or SM107 parts under 256 GiB;
    # BF16 requires four SM103/SM107 GPUs (>= 256 GiB) or eight SM90 GPUs.
    supported_sms = (90, *archs.BF16_FOUR_RANK_SMS) if precision == "bf16" else archs.SERVED_SMS
    sm = get_sm_version()
    if sm not in supported_sms:
        pytest.skip(f"{precision} tests require SM {supported_sms}")
    if sm == 90:
        needed_gpus = default_parallel_layout(precision)[0]
        if torch.cuda.device_count() < needed_gpus:
            pytest.skip(f"{precision} on SM90 requires {needed_gpus} GPUs")


@contextmanager
def shortcut_text_engine(checkpoint, **options):
    require_four_rank_platform(checkpoint.name)
    if not checkpoint.is_dir():
        pytest.skip(f"Checkpoint unavailable: {checkpoint}")
    tp, moe_tp, moe_ep = default_parallel_layout(checkpoint.name)
    overrides = {**options.pop("env_overrides", {}), MODELING_V2_VALIDATE_ENV: "1"}
    with (
        scoped_env_overrides(overrides) as rank_env,
        LLM(
            str(checkpoint),
            modeling_v2="require",
            env_overrides=rank_env,
            trust_remote_code=True,
            disable_mm_encoder=options.pop("disable_mm_encoder", True),
            tensor_parallel_size=options.pop("tensor_parallel_size", tp),
            moe_tensor_parallel_size=options.pop("moe_tensor_parallel_size", moe_tp),
            moe_expert_parallel_size=options.pop("moe_expert_parallel_size", moe_ep),
            enable_attention_dp=options.pop("enable_attention_dp", False),
            **options,
        ) as llm,
    ):
        yield llm
