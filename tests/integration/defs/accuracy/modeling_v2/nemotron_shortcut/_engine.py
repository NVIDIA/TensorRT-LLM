# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from contextlib import contextmanager

import pytest
import torch

from tensorrt_llm import LLM
from tensorrt_llm._torch.modeling_v2 import MODELING_V2_VALIDATE_ENV
from tensorrt_llm._utils import get_sm_version

from .._env import scoped_env_overrides


def require_four_rank_platform(precision):
    # Only quantized checkpoints fit on four GB200 GPUs or SM107 parts under 256 GiB.
    supported_sms = (103, 107) if precision == "bf16" else (100, 103, 107)
    if get_sm_version() not in supported_sms:
        pytest.skip(f"{precision} four-rank tests require SM {supported_sms}")
    if precision == "bf16" and torch.cuda.get_device_properties(0).total_memory < 256 * 2**30:
        pytest.skip("bf16 four-rank tests require GPUs with at least 256 GiB of memory")


@contextmanager
def shortcut_text_engine(checkpoint, **options):
    require_four_rank_platform(checkpoint.name)
    if not checkpoint.is_dir():
        pytest.skip(f"Checkpoint unavailable: {checkpoint}")
    overrides = {**options.pop("env_overrides", {}), MODELING_V2_VALIDATE_ENV: "1"}
    with (
        scoped_env_overrides(overrides) as rank_env,
        LLM(
            str(checkpoint),
            modeling_v2="require",
            env_overrides=rank_env,
            trust_remote_code=True,
            disable_mm_encoder=options.pop("disable_mm_encoder", True),
            tensor_parallel_size=4,
            moe_tensor_parallel_size=2,
            moe_expert_parallel_size=2,
            enable_attention_dp=options.pop("enable_attention_dp", False),
            **options,
        ) as llm,
    ):
        yield llm
