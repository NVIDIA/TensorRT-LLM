# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU checks (SM120) for the opt-in Qwen3.5 decode kernels behind ``linear_attention_config``.

* ``sm120_ba_kernel``: the split-K b/a projection is no less accurate than cuBLAS against an FP64 reference,
  is repeatable, and refuses weights it cannot serve.
* ``replay_value_tile=32``: the GDN cached-replay kernel with a 32-wide value tile is bitwise identical to the
  default tiling (output and the committed checkpoint), on the TP4 shape (4 key / 12 value heads, K = V = 128).
"""

import pytest
import torch

from tensorrt_llm._torch.kernels import sm120_inproj_ba as ba
from tensorrt_llm._torch.modules.fla.cached_replay import (
    fused_recurrent_gated_delta_rule_cached_replay_update as replay,
)
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 120,
    reason="the SM120 decode kernels are tuned and validated on SM120",
)

N_BA, K_BA = 24, 5120  # in_proj_ba per GPU at TP4: 2 * 12 value heads, hidden 5120


def _ba_inputs(m, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, K_BA, generator=g, device="cuda")
    x[:, :16] *= 30.0  # outlier channels
    w = torch.randn(N_BA, K_BA, generator=g, device="cuda") * 0.02
    return x.bfloat16(), w.bfloat16()


@pytest.mark.parametrize("m", [1, 4, 16, 64])
def test_ba_kernel_error_vs_fp64_no_worse_than_cublas(m):
    x, w = _ba_inputs(m, seed=7)
    assert ba.supports(x, w)
    ba.prepare(w)
    exact = x.double() @ w.double().t()
    ours = (ba.proj(x, w).double() - exact).pow(2).mean().sqrt()
    cublas = ((x @ w.t()).double() - exact).pow(2).mean().sqrt()
    assert ours <= cublas * 1.05, (ours.item(), cublas.item())


def test_ba_kernel_is_repeatable():
    x, w = _ba_inputs(4, seed=3)
    ba.prepare(w)
    first = ba.proj(x, w)
    for _ in range(50):
        assert torch.equal(ba.proj(x, w), first)


def test_ba_kernel_per_call_fallback_and_weight_guard():
    x, w = _ba_inputs(ba.MAX_ROWS + 1, seed=1)
    assert not ba.supports(x, w)  # too many rows: the caller falls back to cuBLAS
    ba.check_weight(w)  # a valid weight passes
    with pytest.raises(RuntimeError, match="sm120_ba_kernel"):
        ba.check_weight(w.float())
    with pytest.raises(RuntimeError, match="sm120_ba_kernel"):
        ba.check_weight(w[:, :-8].contiguous())


SLOTS, H, HV, KD, VD, HIST = 8, 4, 12, 128, 128, 16


def _replay_args(n, t, state_dtype, commit, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def rnd(*shape, dtype=torch.bfloat16, scale=1.0):
        return (torch.randn(*shape, generator=g, device="cuda") * scale).to(dtype)

    return dict(
        q=rnd(n, t, H, KD),
        k=rnd(n, t, H, KD),
        v=rnd(n, t, HV, VD),
        g=-rnd(n, t, HV, dtype=torch.float32, scale=0.1).abs(),
        beta=torch.rand(n, t, HV, generator=g, device="cuda").bfloat16(),
        ssm_states=rnd(SLOTS, HV, VD, KD, dtype=state_dtype, scale=0.1),
        state_indices=torch.arange(n, dtype=torch.int32, device="cuda"),
        old_u=rnd(SLOTS, 2, HIST, HV, VD, scale=0.1),
        old_k=rnd(SLOTS, 2, HIST, H, KD, scale=0.1),
        old_G=-rnd(SLOTS, 2, HV, HIST, dtype=torch.float32, scale=0.05).abs().cumsum(-1),
        old_beta=torch.empty(0, device="cuda"),
        cache_buf_idx=torch.randint(0, 2, (SLOTS,), generator=g, device="cuda", dtype=torch.int32),
        # A step commits the checkpoint when prev_accepted + T > history, otherwise it only reads.
        prev_num_accepted_tokens=(
            HIST - torch.arange(SLOTS, device="cuda", dtype=torch.int32) % 2
            if commit
            else torch.randint(0, HIST - t, (SLOTS,), generator=g, device="cuda", dtype=torch.int32)
        ),
        history_size=HIST,
    )


def _run(args, tile):
    a = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in args.items()}
    out = replay(**a, replay_value_tile=tile, use_qk_l2norm_in_kernel=True)
    return out, a["ssm_states"], a["old_u"], a["old_k"], a["old_G"]


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("commit", [True, False], ids=["commit", "read-only"])
@pytest.mark.parametrize("n,t", [(1, 4), (2, 4), (4, 4), (5, 2)])
def test_replay_tile32_is_bitwise_equal_to_default(n, t, state_dtype, commit):
    args = _replay_args(n, t, state_dtype, commit, seed=100 * n + t)
    tiled, stock = _run(args, 32), _run(args, None)
    for name, a, b in zip(("output", "ssm_states", "old_u", "old_k", "old_G"), tiled, stock):
        assert torch.equal(a, b), f"{name} differs between the 32-wide tile and the default launch"
    assert torch.isfinite(tiled[0].float()).all()
    # the checkpoint really was (not) written in the case that was meant to commit (not)
    assert torch.equal(tiled[1], args["ssm_states"]) != commit
