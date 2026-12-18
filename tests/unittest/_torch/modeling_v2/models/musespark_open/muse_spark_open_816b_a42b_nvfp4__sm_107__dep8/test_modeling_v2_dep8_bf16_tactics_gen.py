# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gen lever ``bf16_expert_tactics_gen``: the BF16-expert layers' decode call at the gen table's tactic.

CPU: the gen table names (128, 0) from 2,560 rows (smaller calls keep the fallback); the gen wrapper is not strict (a
call whose runner does not list the tactic keeps the autotuner's answer and is not self-checked), the ctx one is; the
scoped wrapper's bitwise self-check compares un-finalized results row by row through each result's own permutation map
(another tile pads experts differently), and refuses a differing row, weight or routed set; the check-count parsing.
GPU (sm103 only): the DEP16 decode call (3,328 received rows, 16 local experts of 256, hidden / intermediate 4,096,
SwiGLU, top 8, weights in the served BlockMajorK layout) at every tactic the FlashInfer runner lists is bitwise the
untuned fallback, on uniform, hot and cold routing.
"""

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    ctx_levers as cl,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    gen_levers as gl,
)


def test_gen_table_names_tile_128_from_2560_rows():
    for rows in (2560, 3328, 4096, 16384):
        assert cl.bf16_tactic_for(rows, gl.GEN_BF16_EXPERT_TACTICS) == (128, 0)
    for rows in (1, 16, 208, 2048, 2559):  # warm-up / KV profiling / light steps: the fallback
        assert cl.bf16_tactic_for(rows, gl.GEN_BF16_EXPERT_TACTICS) is None
    assert cl.bf16_tactic_for(3328) is None  # the ctx table keeps the fallback below 16,384 rows
    assert "bf16_expert_tactics_gen" in gl.LEVERS
    assert gl.GEN_BF16_EXPERT_TACTICS_MEASURED_EP == (16,)


def _unfinalized(perm_rows, padded=64, hidden=8, seed=0):
    """A fake un-finalized result: rows of a permuted [padded, hidden] output at the given positions."""
    g = torch.Generator().manual_seed(seed)
    out = torch.randn(padded, hidden, generator=g).to(torch.bfloat16)
    perm = torch.tensor(perm_rows, dtype=torch.int32)
    w = torch.rand(perm.shape, generator=g).to(torch.bfloat16)
    return [out, w, perm]


def test_same_routed_rows_follows_each_map():
    ref = _unfinalized([[0, -1], [5, 9]])
    # the same rows at other permuted positions (another tile's padding): equal
    out = [
        torch.zeros_like(ref[0]),
        ref[1].clone(),
        torch.tensor([[32, -1], [37, 40]], dtype=torch.int32),
    ]
    for (t, k), p in (((0, 0), 0), ((1, 0), 5), ((1, 1), 9)):
        out[0][out[2][t, k]] = ref[0][p]
    same, routed = cl._same_routed_rows(out, ref)
    assert same and routed == 3
    # one element of one routed row differs
    bad = cl._clone_tree(out)
    bad[0][37, 3] = bad[0][37, 3] + 1
    assert cl._same_routed_rows(bad, ref) == (False, 3)
    # a different routed set
    bad = cl._clone_tree(out)
    bad[2][0, 1] = 44
    assert cl._same_routed_rows(bad, ref)[0] is False
    # different weights
    bad = cl._clone_tree(out)
    bad[1][1, 1] = bad[1][1, 1] + 1
    assert cl._same_routed_rows(bad, ref)[0] is False
    # padding rows are not compared
    pad = cl._clone_tree(out)
    pad[0][63] = 7
    assert cl._same_routed_rows(pad, ref) == (True, 3)


def test_same_routed_rows_finalized_and_clone():
    a = torch.randn(4, 8).to(torch.bfloat16)
    assert cl._same_routed_rows(a, a.clone()) == (True, 4)
    b = a.clone()
    b[2, 1] = b[2, 1] * 2 + 1
    assert cl._same_routed_rows(b, a)[0] is False
    tree = cl._clone_tree([a, (a, 3)])
    assert tree[0] is not a and torch.equal(tree[0], a) and tree[1][1] == 3


class _Leaf:
    def __init__(self, results):
        self.results = list(results)
        self.calls = 0

    def run_moe(self, ctx, **kwargs):
        self.calls += 1
        return self.results.pop(0)


class _Ctx:
    def __init__(self, rows):
        self.x = torch.zeros(rows, 4096, dtype=torch.bfloat16)


def _applied_call(w, leaf, applied=True):
    """A stand-in for ``_call``: the leaf's result, with ``applied`` as the real scoped tuner would set it."""

    def call(ctx, **kw):
        w.applied = applied
        return leaf.run_moe(ctx, **kw)

    return call


def test_wrapper_check_runs_fallback_then_tactic(monkeypatch):
    ref = _unfinalized([[0, 1]])
    same = cl._clone_tree(ref)
    leaf = _Leaf([ref, same])
    w = cl.Bf16ExpertTactics(
        leaf,
        gl.GEN_BF16_EXPERT_TACTICS,
        check=1,
        label="bf16_expert_tactics_gen",
        layer=0,
        strict=False,
    )
    monkeypatch.setattr(w, "_call", _applied_call(w, leaf))
    out = w(_Ctx(3328))
    assert leaf.calls == 2 and w.check_left == 0 and w.check_count == 1
    assert out is same
    differ = cl._clone_tree(ref)
    differ[0][1, 0] = differ[0][1, 0] + 1
    leaf2 = _Leaf([ref, differ])
    w2 = cl.Bf16ExpertTactics(
        leaf2,
        gl.GEN_BF16_EXPERT_TACTICS,
        check=2,
        label="bf16_expert_tactics_gen",
        layer=61,
        strict=False,
    )
    monkeypatch.setattr(w2, "_call", _applied_call(w2, leaf2))
    with pytest.raises(RuntimeError, match="DIFFER"):
        w2(_Ctx(3328))
    # no check left: one call
    leaf3 = _Leaf([ref])
    w3 = cl.Bf16ExpertTactics(leaf3, gl.GEN_BF16_EXPERT_TACTICS, check=0)
    monkeypatch.setattr(w3, "_call", _applied_call(w3, leaf3))
    w3(_Ctx(3328))
    assert leaf3.calls == 1
    # below the table (a 16-row warm-up call): no check, one call
    leaf4 = _Leaf([ref])
    w4 = cl.Bf16ExpertTactics(leaf4, gl.GEN_BF16_EXPERT_TACTICS, check=3, strict=False)
    monkeypatch.setattr(w4, "_call", _applied_call(w4, leaf4, applied=False))
    w4(_Ctx(16))
    assert leaf4.calls == 1 and w4.check_left == 3 and w4.check_count == 0


def test_a_call_that_kept_the_fallback_uses_no_check(monkeypatch):
    ref = _unfinalized([[0, 1]])
    leaf = _Leaf([ref, cl._clone_tree(ref)])
    w = cl.Bf16ExpertTactics(leaf, gl.GEN_BF16_EXPERT_TACTICS, check=2, strict=False)
    monkeypatch.setattr(
        w, "_call", _applied_call(w, leaf, applied=False)
    )  # the runner did not list the tactic
    w(_Ctx(3328))
    assert w.check_left == 2 and w.check_count == 0


class _Runner:
    def __init__(self, tactics):
        self.tactics = tactics
        self.queries = 0

    def get_valid_tactics(self, inputs, profile):
        self.queries += 1
        return self.tactics


def test_unlisted_tactic_raises_in_ctx_and_falls_back_in_gen():
    tile8 = [(8, i) for i in range(4)]
    strict = cl.Bf16ExpertTactics(_Leaf([]), cl.BF16_EXPERT_TACTICS)
    with pytest.raises(RuntimeError, match="does not list tactic"):
        strict._check(_Runner(tile8), [], 16, (128, 0))
    gen = cl.Bf16ExpertTactics(_Leaf([]), gl.GEN_BF16_EXPERT_TACTICS, strict=False)
    r = _Runner(tile8)
    assert gen._check(r, [], 16, (128, 0)) is False
    assert gen._check(r, [], 16, (128, 0)) is False and r.queries == 1  # cached per (rows, tactic)
    listed = _Runner([(64, 0), (64, 1), (128, 0), (128, 1)])
    assert gen._check(listed, [], 3328, (128, 0)) is True


def test_check_count_must_be_an_integer():
    with pytest.raises(ValueError, match="not an integer"):
        gl.install_bf16_expert_tactics_gen(
            object(), object(), {gl.GEN_BF16_TACTIC_CHECK_ENV: "yes"}
        )


# ------------------------------------------------------------------------------------------------------------ GPU

NLOC, NE, TOPK, H, INTER = 16, 256, 8, 4096, 4096
T = 16 * 26 * 8
LOADS = {
    "uniform": [104] * 16,
    "hot": [1300, 900, 600] + [180] * 13,
    "cold": [60] * 12 + [0] * 4,
}


def _routing(loads, seed, dev):
    g = torch.Generator().manual_seed(seed)
    ids = torch.stack([torch.randperm(NE - NLOC, generator=g)[:TOPK] + NLOC for _ in range(T)]).to(
        torch.int32
    )
    used = torch.zeros(T, dtype=torch.int32)
    for e, n in enumerate(loads):
        if n == 0:
            continue
        cand = torch.randperm(T, generator=g)
        cand = cand[used[cand] < TOPK][:n]
        ids[cand, used[cand].long()] = e
        used[cand] += 1
    w = torch.rand(T, TOPK, generator=g) + 0.05
    return ids.to(dev), (w / w.sum(-1, keepdim=True)).to(torch.bfloat16).to(dev)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="the gen table is measured on sm103 (GB300)",
)
@pytest.mark.parametrize("profile", sorted(LOADS))
def test_decode_call_every_tactic_bitwise_the_fallback(profile):
    from flashinfer.autotuner import AutoTuner

    from tensorrt_llm._torch.moe.fused_moe.moe_op_backend import get_op_backend
    from tensorrt_llm._torch.moe.fused_moe.routing import RoutingMethodType

    dev = torch.device("cuda")
    be = get_op_backend("flashinfer")
    torch.manual_seed(0)
    w1 = (torch.randn(NLOC, H // 64, 2 * INTER, 64, device=dev) * 0.02).to(torch.bfloat16)
    w2 = (torch.randn(NLOC, INTER // 64, H, 64, device=dev) * 0.02).to(torch.bfloat16)
    hs = (torch.randn(T, H, device=dev) * 0.5).to(torch.bfloat16)
    ids, wts = _routing(LOADS[profile], 7, dev)
    listed = {}

    def call(tactic):
        tuner = AutoTuner.get()
        base = tuner.choose_one

        def choose_one(custom_op, runners, tuning_config, inputs, **kw):
            if custom_op == cl.BF16_MOE_OP:
                listed.setdefault(
                    "t",
                    sorted(
                        {
                            tuple(int(v) for v in t)
                            for t in runners[0].get_valid_tactics(list(inputs), None)
                        }
                    ),
                )
                if tactic is not None:
                    return runners[0], list(tactic)
            return base(custom_op, runners, tuning_config, inputs, **kw)

        tuner.choose_one = choose_one
        try:
            return be.run_bf16_moe(
                router_logits=None,
                routing_bias=None,
                hidden_states=hs,
                gemm1_weights=w1,
                gemm2_weights=w2,
                num_experts=NE,
                top_k=TOPK,
                n_group=None,
                topk_group=None,
                intermediate_size=INTER,
                local_expert_offset=0,
                local_num_experts=NLOC,
                routed_scaling_factor=None,
                routing_method_type=RoutingMethodType.MiniMax2,
                topk_weights=wts,
                topk_ids=ids,
                gated_act_type=0,
                use_shuffled_weight=True,
                weight_layout=2,
                do_finalize=False,
                enable_pdl=True,
            )
        finally:
            tuner.__dict__.pop("choose_one", None)

    ref = cl._clone_tree(call(None))
    assert cl._same_routed_rows(cl._clone_tree(call(None)), ref)[0], (
        "the fallback is not deterministic"
    )
    assert (128, 0) in listed["t"], listed["t"]
    for tactic in listed["t"]:
        same, routed = cl._same_routed_rows(cl._clone_tree(call(tactic)), ref)
        assert routed == sum(LOADS[profile])
        assert same, f"tactic {list(tactic)} differs from the fallback on {profile} routing"
