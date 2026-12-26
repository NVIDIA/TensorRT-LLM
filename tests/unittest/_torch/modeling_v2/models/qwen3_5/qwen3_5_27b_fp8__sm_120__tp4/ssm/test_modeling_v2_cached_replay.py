# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the cached_replay entry: the default launch against a plain-PyTorch replay (history replay, then the
current tokens' recurrence), for the output, the committed checkpoint and the history it writes, over the TP4 shape
(4 key / 12 value heads, K = V = 128). The bitwise 32-wide value tile check is in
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


def _assert_matches_reference(args: dict, state_dtype, **kw) -> tuple[dict, dict]:
    a, b = _clone(args), _clone(args)
    out = op(**a, use_qk_l2norm_in_kernel=True, **kw)
    ref = op.reference(**b, use_qk_l2norm_in_kernel=True, **kw)
    assert torch.isfinite(out.float()).all()
    torch.testing.assert_close(out.float(), ref.float(), rtol=3e-2, atol=1e-2)
    # The committed checkpoint (the state after the history replays) and the history written for the new tokens.
    state_tol = (
        dict(rtol=1e-3, atol=1e-3) if state_dtype == torch.float32 else dict(rtol=2e-2, atol=2e-2)
    )
    torch.testing.assert_close(a["ssm_states"].float(), b["ssm_states"].float(), **state_tol)
    torch.testing.assert_close(a["old_u"].float(), b["old_u"].float(), rtol=3e-2, atol=1e-2)
    # The normalized keys, rounded to bf16 (one-ulp flips from the normalization arithmetic).
    torch.testing.assert_close(a["old_k"].float(), b["old_k"].float(), rtol=1e-2, atol=1e-3)
    torch.testing.assert_close(a["old_G"], b["old_G"], rtol=1e-5, atol=1e-5)
    return a, b


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("commit", [True, False], ids=["commit", "read-only"])
@pytest.mark.parametrize("n,t", [(1, 4), (2, 4), (4, 4), (5, 4), (1, 2), (3, 3), (2, 8)])
def test_default_launch_matches_the_plain_replay(n: int, t: int, state_dtype, commit: bool) -> None:
    args = _inputs(n, t, 4, 12, 128, 128, 16, state_dtype, seed=100 * n + t, commit=commit)
    a, _ = _assert_matches_reference(args, state_dtype)
    assert torch.equal(a["ssm_states"], args["ssm_states"]) != commit, (
        "the checkpoint commit did not match the case"
    )


def test_exact_fill_appends_without_a_commit() -> None:
    """pnat + T == HIST (12 + 4 == 16) fits: no commit, no buffer rotation, rows 12..15 of the active bank."""
    args = _inputs(2, 4, 4, 12, 128, 128, 16, torch.float32, seed=7, commit=False)
    args["prev_num_accepted_tokens"][:] = 12
    args["cache_buf_idx"][:] = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.int32, device=DEV)
    a, _ = _assert_matches_reference(args, torch.float32)
    assert torch.equal(a["ssm_states"], args["ssm_states"])
    for slot in range(2):
        buf = int(args["cache_buf_idx"][slot])
        assert torch.equal(
            a["old_u"][slot, 1 - buf], args["old_u"][slot, 1 - buf]
        )  # inactive bank untouched
        assert torch.equal(
            a["old_u"][slot, buf, :12], args["old_u"][slot, buf, :12]
        )  # the history prefix
        assert not torch.equal(
            a["old_u"][slot, buf, 12:], args["old_u"][slot, buf, 12:]
        )  # the candidates


def test_one_past_fill_commits_and_rotates() -> None:
    """pnat + T == HIST + 1: the replayed state is committed and the candidates start the other bank."""
    args = _inputs(2, 4, 4, 12, 128, 128, 16, torch.float32, seed=8, commit=False)
    args["prev_num_accepted_tokens"][:] = 13
    a, _ = _assert_matches_reference(args, torch.float32)
    for slot in range(2):
        buf = int(args["cache_buf_idx"][slot])
        assert not torch.equal(a["ssm_states"][slot], args["ssm_states"][slot])
        assert torch.equal(
            a["old_u"][slot, buf], args["old_u"][slot, buf]
        )  # the replayed bank is kept
        assert not torch.equal(a["old_u"][slot, 1 - buf, :4], args["old_u"][slot, 1 - buf, :4])


@pytest.mark.parametrize("pnat", [16, 9], ids=["commit", "append"])
def test_checkpoint_and_history_slots_differ(pnat: int) -> None:
    """Checkpoint slot 2, history (replay) slot 5, distinct history contents: the history is read from and
    written to slot 5 only; every other slot's history is untouched."""
    args = _inputs(1, 4, 4, 12, 128, 128, 16, torch.float32, seed=9, commit=False)
    args["state_indices"] = torch.tensor([2], dtype=torch.int32, device=DEV)
    replay = torch.tensor([5], dtype=torch.int32, device=DEV)
    args["prev_num_accepted_tokens"][:] = (
        3  # a read from the wrong slot would use this history length
    )
    args["prev_num_accepted_tokens"][5] = pnat
    # Different banks for the checkpoint slot and the replay slot: the bank belongs to the replay slot.
    args["cache_buf_idx"][:] = 0
    args["cache_buf_idx"][2], args["cache_buf_idx"][5] = 0, 1
    a, b = _assert_matches_reference(args, torch.float32, replay_indices=replay)
    for name in ("old_u", "old_k", "old_G"):
        for slot in range(SLOTS):
            if slot != 5:
                assert torch.equal(a[name][slot], args[name][slot]), (name, slot)
    others = [s for s in range(SLOTS) if s != 2]
    assert torch.equal(a["ssm_states"][others], args["ssm_states"][others])
    assert (not torch.equal(a["ssm_states"][2], args["ssm_states"][2])) == (pnat + 4 > 16)
    assert not torch.equal(a["old_u"][5], args["old_u"][5])


def test_packed_fused_gating_matches_the_plain_replay() -> None:
    """The model's call: q/k/v views of the packed conv output, raw ``a``/``b`` and ``A_log``/``dt_bias``. The gates
    include a strongly negative ``a + dt_bias`` with a large ``A_log``, where ``softplus`` is far below fp32 epsilon
    but ``exp(A_log) * softplus`` is not (the decay must not round to zero)."""
    n, t, h, hv, k, v, hist = 2, 4, 4, 12, 128, 128, 16
    args = _inputs(n, t, h, hv, k, v, hist, torch.float32, seed=21, commit=False)
    gen = torch.Generator(device=DEV).manual_seed(5)
    packed = (torch.randn(n * t, 2 * h * k + hv * v, generator=gen, device=DEV)).to(torch.bfloat16)
    q, kk, vv = torch.split(packed, [h * k, h * k, hv * v], 1)
    args["q"], args["k"], args["v"] = (
        q.reshape(n, t, h, k),
        kk.reshape(n, t, h, k),
        vv.reshape(n, t, hv, v),
    )
    a = torch.randn(n, t, hv, generator=gen, device=DEV).to(torch.bfloat16)
    a[:, :, : hv // 2] = -20.0  # the negative softplus tail on half of the heads
    args["g"], args["beta"] = a, torch.randn(n, t, hv, generator=gen, device=DEV).to(torch.bfloat16)
    gate = dict(
        A_log=torch.full((hv,), 0.5, device=DEV, dtype=torch.float32),
        dt_bias=torch.rand(hv, generator=gen, device=DEV) * 0.1,
    )
    gate["A_log"][: hv // 2] = 18.0
    kw = dict(packed_qkv=packed, **gate)
    x, y = _clone(args), _clone(args)
    out = op(**x, use_qk_l2norm_in_kernel=True, **kw)
    ref = op.reference(**y, use_qk_l2norm_in_kernel=True, **kw)
    torch.testing.assert_close(out.float(), ref.float(), rtol=3e-2, atol=1e-2)
    torch.testing.assert_close(x["old_u"].float(), y["old_u"].float(), rtol=3e-2, atol=1e-2)
    torch.testing.assert_close(x["old_G"], y["old_G"], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("positional", [False, True], ids=["keyword", "positional"])
def test_guard_checks_the_value_tile_however_it_is_passed(positional: bool) -> None:
    """``__call__`` takes the tile positionally or by keyword: ``is_valid`` rejects 16 and accepts 32 either way."""
    args = _inputs(1, 4, 4, 12, 128, 128, 16, torch.float32, seed=1)
    names = ("q", "k", "v", "g", "beta", "ssm_states", "state_indices", "old_u", "old_k", "old_G")
    names += ("cache_buf_idx", "prev_num_accepted_tokens", "history_size")
    rest = [args[name] for name in names]

    def check(tile):
        if positional:
            op.is_valid(*rest, tile)
        else:
            op.is_valid(*rest, replay_value_tile=tile)

    with pytest.raises(AssertionError, match="32 or None"):
        check(16)
    check(32)
    check(None)
