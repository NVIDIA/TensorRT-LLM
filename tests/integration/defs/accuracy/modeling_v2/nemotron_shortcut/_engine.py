# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from contextlib import contextmanager

import pytest
import torch

from tensorrt_llm import LLM
from tensorrt_llm._torch.modeling_v2 import MODELING_V2_VALIDATE_ENV
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import archs
from tensorrt_llm._utils import get_sm_version

try:
    from ....conftest import skip_no_hopper, skip_pre_blackwell, skip_pre_hopper
except ImportError:
    # Standalone imports rooted at tests/integration/defs (e.g. unit-test comparator checks)
    # cannot climb above `accuracy`; mirror the exact SM predicates from defs/conftest.py.
    skip_pre_hopper = pytest.mark.skipif(
        get_sm_version() < 90,
        reason="This test is not supported in pre-Hopper architecture",
    )
    skip_pre_blackwell = pytest.mark.skipif(
        get_sm_version() < 100,
        reason="This test is not supported in pre-Blackwell architecture",
    )
    skip_no_hopper = pytest.mark.skipif(
        get_sm_version() != 90,
        reason="This test is only  supported in Hopper architecture",
    )
from .._env import scoped_env_overrides

BF16_MEMORY_MIB = archs.MIN_FULL_LAYOUT_GIB * 1024
# 80-GiB Hopper uses TP8 for quantized checkpoints; >=100 GiB (H200/Blackwell/Rubin) fits TP4.
HOPPER_TP8_MEMORY_MB = 80_000
H200_OR_BLACKWELL_MEMORY_MB = archs.MIN_SM90_FULL_LAYOUT_GIB * 1024

skip_no_bf16_four_rank = pytest.mark.skipif(
    get_sm_version() not in archs.BF16_FOUR_RANK_SMS,
    reason=f"This test targets SM {archs.BF16_FOUR_RANK_SMS} only",
)
skip_no_sm10x = pytest.mark.skipif(
    get_sm_version() not in archs.SM10X_SMS,
    reason=f"This test targets {archs.sm10x_names()} only",
)


def layout_for_tp(tp: int) -> tuple[int, int, int]:
    """Return (tp_size, moe_tp_size, moe_ep_size) for an explicit TP degree."""
    if tp == 8:
        return 8, 2, 4
    if tp == 4:
        return 4, 2, 2
    raise ValueError(f"Unsupported Nemotron Shortcut TP size: {tp}")


def default_parallel_layout(precision: str, tp: int | None = None) -> tuple[int, int, int]:
    """Return (tp_size, moe_tp_size, moe_ep_size) for the current GPU and precision."""
    if tp is not None:
        return layout_for_tp(tp)
    if get_sm_version() == 90:
        if precision == "bf16":
            return 8, 2, 4
        if (
            torch.cuda.get_device_properties(0).total_memory / (1024**3)
            < archs.MIN_SM90_FULL_LAYOUT_GIB
        ):
            # SM90 GPUs under 100 GiB use eight ranks for quantized checkpoints.
            return 8, 2, 4
    return 4, 2, 2


def hopper_quantized_tp_params() -> list:
    """Collection-time resource variants for SM90 quantized tests: 4xH200 (TP4) and 8xH100 (TP8)."""
    return [
        pytest.param(
            4,
            id="tp4",
            marks=[
                skip_no_hopper,
                pytest.mark.skip_less_device(4),
                pytest.mark.skip_less_device_memory(H200_OR_BLACKWELL_MEMORY_MB),
            ],
        ),
        pytest.param(
            8,
            id="tp8",
            marks=[
                skip_no_hopper,
                pytest.mark.skip_less_device(8),
                pytest.mark.skip_less_device_memory(HOPPER_TP8_MEMORY_MB),
            ],
        ),
    ]


def shared_precision_params(
    *precisions: str, suffix: str = "", include_sm90_tp8: bool = True
) -> list:
    """Build collection-time resource-marked (precision, tp) params reusing 4-GPU IDs."""
    params = []
    for precision in precisions:
        if precision == "bf16":
            params.append(
                pytest.param(
                    ("bf16", 4),
                    id=f"bf16{suffix}",
                    marks=[
                        skip_pre_blackwell,
                        skip_no_bf16_four_rank,
                        pytest.mark.skip_less_device(4),
                        pytest.mark.skip_less_device_memory(BF16_MEMORY_MIB),
                    ],
                )
            )
            if include_sm90_tp8:
                params.append(
                    pytest.param(
                        ("bf16", 8),
                        id=f"bf16{suffix}-sm90-tp8",
                        marks=[
                            skip_no_hopper,
                            pytest.mark.skip_less_device(8),
                            pytest.mark.skip_less_device_memory(H200_OR_BLACKWELL_MEMORY_MB),
                        ],
                    )
                )
        else:
            params.append(
                pytest.param(
                    (precision, 4),
                    id=f"{precision}{suffix}",
                    marks=[
                        skip_pre_hopper,
                        pytest.mark.skip_less_device(4),
                        pytest.mark.skip_less_device_memory(H200_OR_BLACKWELL_MEMORY_MB),
                    ],
                )
            )
            if include_sm90_tp8:
                params.append(
                    pytest.param(
                        (precision, 8),
                        id=f"{precision}{suffix}-sm90-tp8",
                        marks=[
                            skip_no_hopper,
                            pytest.mark.skip_less_device(8),
                            pytest.mark.skip_less_device_memory(HOPPER_TP8_MEMORY_MB),
                        ],
                    )
                )
    return params


def require_four_rank_platform(precision: str) -> None:
    # Quantized checkpoints fit four SM90 (>= 100 GiB) or SM10x GPUs, or eight SM90 (< 100 GiB) GPUs.
    # BF16 requires four SM103/SM107 GPUs (>= 256 GiB) or eight SM90 GPUs (>= 100 GiB).
    supported_sms = (90, *archs.BF16_FOUR_RANK_SMS) if precision == "bf16" else archs.SERVED_SMS
    sm = get_sm_version()
    if sm not in supported_sms:
        pytest.skip(f"{precision} tests require SM {supported_sms}")


@contextmanager
def shortcut_text_engine(checkpoint, **options):
    explicit_tp = options.pop("tp", None)
    require_four_rank_platform(checkpoint.name)
    if not checkpoint.is_dir():
        pytest.skip(f"Checkpoint unavailable: {checkpoint}")
    tp, moe_tp, moe_ep = default_parallel_layout(checkpoint.name, tp=explicit_tp)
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
