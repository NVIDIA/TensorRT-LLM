# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the cached_replay entry: the default launch equals the reference bitwise (output and the committed
checkpoint), over the TP4 shape (4 key / 12 value heads, K = V = 128). The 32-wide value tile is in
``test_modeling_v2_cached_replay_tile.py``."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.ssm.cached_replay import (  # noqa: E501
    cached_replay as op,
)
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(
    get_sm_version() != 120, reason="the Qwen3.5-27B fp8 sm_120 tp4 entries are certified on sm_120"
)

DEV = "cuda"
SLOTS = 8


def _inputs(
    n: int,
    t: int,
    h: int,
    hv: int,
    k: int,
    v: int,
    hist: int,
    state_dtype,
    seed: int,
    commit: bool = True,
):
    g = torch.Generator(device=DEV).manual_seed(seed)

    def rnd(*shape, dtype=torch.bfloat16, scale=1.0):
        return (torch.randn(*shape, generator=g, device=DEV) * scale).to(dtype)

    return dict(
        q=rnd(n, t, h, k),
        k=rnd(n, t, h, k),
        v=rnd(n, t, hv, v),
        g=-rnd(n, t, hv, dtype=torch.float32, scale=0.1).abs(),
        beta=torch.rand(n, t, hv, generator=g, device=DEV).to(torch.bfloat16),
        ssm_states=rnd(SLOTS, hv, v, k, dtype=state_dtype, scale=0.1),
        state_indices=torch.arange(n, dtype=torch.int32, device=DEV),
        old_u=rnd(SLOTS, 2, hist, hv, v, scale=0.1),
        old_k=rnd(SLOTS, 2, hist, h, k, scale=0.1),
        old_G=-rnd(SLOTS, 2, hv, hist, dtype=torch.float32, scale=0.05).abs().cumsum(-1),
        cache_buf_idx=torch.randint(0, 2, (SLOTS,), generator=g, device=DEV, dtype=torch.int32),
        # A step writes the checkpoint when pnat + T > hist; otherwise it only reads the history.
        prev_num_accepted_tokens=(
            hist - torch.arange(SLOTS, device=DEV, dtype=torch.int32) % 2
            if commit
            else torch.randint(0, hist - t, (SLOTS,), generator=g, device=DEV, dtype=torch.int32)
        ),
        history_size=hist,
    )


def _clone(args: dict) -> dict:
    return {k: (x.clone() if isinstance(x, torch.Tensor) else x) for k, x in args.items()}


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("commit", [True, False], ids=["commit", "read-only"])
@pytest.mark.parametrize("n,t", [(1, 4), (2, 4), (4, 4), (5, 4), (1, 2), (3, 3)])
def test_default_launch_is_bitwise_equal_to_reference(
    n: int, t: int, state_dtype, commit: bool
) -> None:
    args = _inputs(n, t, 4, 12, 128, 128, 16, state_dtype, seed=100 * n + t, commit=commit)
    a, b = _clone(args), _clone(args)
    out = op(**a, use_qk_l2norm_in_kernel=True)
    ref = op.reference(**b, use_qk_l2norm_in_kernel=True)
    assert torch.equal(out, ref)
    for name in ("ssm_states", "old_u", "old_k", "old_G"):
        assert torch.equal(a[name], b[name]), name
    assert torch.isfinite(out.float()).all()
    assert torch.equal(a["ssm_states"], args["ssm_states"]) != commit, (
        "the checkpoint commit did not match the case"
    )


def test_guard_refuses_other_head_dims() -> None:
    args = _inputs(1, 4, 4, 12, 64, 64, 16, torch.float32, seed=1)
    with pytest.raises(AssertionError, match="K = V = 128"):
        op.is_valid(**{k: args[k] for k in ("q", "k", "v", "g", "beta", "ssm_states")})
