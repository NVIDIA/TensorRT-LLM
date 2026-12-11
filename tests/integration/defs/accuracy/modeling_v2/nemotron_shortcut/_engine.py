# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from contextlib import contextmanager

import pytest
import torch

from tensorrt_llm import LLM
from tensorrt_llm._torch.modeling_v2 import MODELING_V2_VALIDATE_ENV
from tensorrt_llm._utils import get_sm_version

from ....conftest import skip_no_hopper, skip_pre_blackwell, skip_pre_hopper
from .._env import scoped_env_overrides

# 80-GiB Hopper uses TP8 for quantized checkpoints; >=100 GiB (H200/Blackwell) fits TP4.
HOPPER_TP8_MEMORY_MB = 80_000
H200_OR_BLACKWELL_MEMORY_MB = 100_000
# 4-GPU BF16 requires SM103 275-284 GiB (B300/GB300); exclude 183-189 GiB B200/GB200.
SM103_BF16_TP4_MEMORY_MB = 200_000

skip_no_sm103 = pytest.mark.skipif(
    get_sm_version() != 103,
    reason="This test targets SM 103 only",
)
skip_no_sm10x = pytest.mark.skipif(
    get_sm_version() not in (100, 103),
    reason="This test targets SM 100 or SM 103 only",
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
        if torch.cuda.get_device_properties(0).total_memory / (1024**3) < 100:
            # 80 GiB H100 uses 8 ranks for quantized checkpoints.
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
                        skip_no_sm103,
                        pytest.mark.skip_less_device(4),
                        pytest.mark.skip_less_device_memory(SM103_BF16_TP4_MEMORY_MB),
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


def require_four_rank_platform(precision, *, tp: int | None = None):
    # Only quantized checkpoints fit on four GB200/H200 GPUs; BF16 requires 4x SM103 or 8x SM90.
    supported_sms = (90, 103) if precision == "bf16" else (90, 100, 103)
    sm = get_sm_version()
    if sm not in supported_sms:
        pytest.skip(f"{precision} tests require SM {supported_sms}")


@contextmanager
def shortcut_text_engine(checkpoint, **options):
    explicit_tp = options.pop("tp", None)
    require_four_rank_platform(checkpoint.name, tp=explicit_tp)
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
