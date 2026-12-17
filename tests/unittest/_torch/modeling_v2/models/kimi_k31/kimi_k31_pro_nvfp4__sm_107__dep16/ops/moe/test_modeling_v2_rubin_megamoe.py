# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""rubin_megamoe on the CPU: the stateless staging (a replay after any size, the tail a larger one
left reset), and the references of both entries reading expert ids under adaptive EPLB.

The family launcher runs with the engine's MegaMoE op and symmetric-buffer provider replaced by
fakes that record what the kernel reads at each launch. The cells of the EP entries
(``rubin_megamoe.CELLS``, ``rubin_megamoe_in_bucket.CELLS``, ``rubin_moe_a2a_dispatch.CELLS`` and
``rubin_moe_a2a_combine.CELLS``) need four SM107 ranks of one tray, which no CI stage has.
"""

from __future__ import annotations

import ast
import sys
import types
from typing import NamedTuple

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_107__dep16.kernels.moe import (
    rubin_megamoe as K,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_107__dep16.ops.moe import (
    rubin_megamoe_in_bucket as in_bucket,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_107__dep16.ops.moe.rubin_megamoe import (
    rubin_megamoe,
    rubin_megamoe_workspace,
)

__extra_import_path__ = ["../../.."]
from _k31_utils import cpu_or_sm

pytestmark = [pytest.mark.cpu_only, cpu_or_sm(107)]

H, TOP_K, LOCAL, INTER = 64, 4, 2, 32
SF_COLS = H // 16


class _Regions(NamedTuple):
    activation: torch.Tensor
    activation_sf: torch.Tensor
    topk_weights: torch.Tensor
    combine_output: torch.Tensor
    shared_workspace: torch.Tensor
    peer_offsets: list


class _Engine:
    """The engine surface the launcher calls, recording the providers and the launches."""

    def __init__(self, direct=()):
        self.direct = set(direct)
        self.queries = []
        self.providers = []
        self.launches = []
        self.tuning = False
        self.in_op = False  # the fake op's own writes stand for the kernel's

    def module(self):
        m = types.ModuleType("cute_dsl_megamoe_custom_op")
        m.query_megamoe_kernel_properties = self.query
        m.get_megamoe_symm_provider = self.provider
        m.megamoe_activation_sf_bytes_per_row = lambda hidden: hidden // 16
        return m

    def query(self, **kw):
        capacity = kw["max_tokens_per_rank"]
        self.queries.append((capacity, kw.get("tactic")))
        return types.SimpleNamespace(
            shared_workspace_bytes=64,
            supports_direct_inputs=capacity in self.direct,
            masks_invalid_routes=False,
            routes_adaptive=False,
            resolved_tactic=(capacity,),
        )

    def provider(self, **kw):
        t, k = kw["max_tokens_per_rank"], kw["num_topk"]
        self.providers.append((t, kw["rank"], kw["world_size"], kw["combine_format"]))
        regions = _Regions(
            torch.full((t, H // 2), 0xAB, dtype=torch.uint8),
            torch.full((t, SF_COLS), 0xCD, dtype=torch.uint8),
            torch.full((t, k), 9.0),
            torch.zeros(t, 1, H, dtype=torch.bfloat16),
            torch.zeros(kw["shared_workspace_bytes"], dtype=torch.uint8),
            [0, 1, 2, 3],
        )
        return types.SimpleNamespace(get_regions=lambda: regions)

    def op(self, **kw):
        self.in_op = True
        try:
            self._op(**kw)
        finally:
            self.in_op = False

    def _op(self, **kw):
        n = kw["num_tokens"]
        self.launches.append(
            dict(
                bucket=kw["max_tokens_per_rank"],
                precomputed_tactic=kw.get("precomputed_tactic"),
                n=n,
                ids=kw["topk_idx"].clone(),
                weights=kw["topk_weights"].clone(),
                ids_tensor=kw["topk_idx"],
                weights_tensor=kw["topk_weights"],
                activation=kw["activation"],
                activation_sf=kw["activation_sf"],
                activation_rows=kw["activation"].view(torch.uint8)[:n].clone(),
                sf_rows=kw["activation_sf"].view(torch.uint8)[:n].clone(),
                fc1_sf_shape=tuple(kw["fc1_weight_sf"].shape),
                fc2_sf_shape=tuple(kw["fc2_weight_sf"].shape),
                situ=(kw["act_alpha"], kw["act_beta"]),
                apply_topk_in_fc1=kw["apply_topk_in_fc1"],
                combine_format=kw["combine_format"],
            )
        )
        # The routed rows: their activation bytes, so a caller can see which rows it got.
        kw["combine_output"][:n, 0, : H // 2] = (
            kw["activation"].view(torch.uint8)[:n].to(torch.bfloat16)
        )


@pytest.fixture
def engine(monkeypatch):
    e = _Engine(direct=(96,))

    def gather_choices(choices: list[str], choice: str, *, group: object) -> None:
        choices[:] = [choice] * len(choices)

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather_choices)
    monkeypatch.setitem(
        sys.modules, "tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op", e.module()
    )
    tuner = types.SimpleNamespace(get=lambda: types.SimpleNamespace(is_tuning_mode=e.tuning))
    monkeypatch.setitem(
        sys.modules,
        "tensorrt_llm._torch.autotuner",
        types.SimpleNamespace(AutoTuner=tuner),
    )
    monkeypatch.setattr(torch.ops.trtllm, "cute_dsl_megamoe_nvfp4_blackwell", e.op, raising=False)
    K._PRIMED.clear()
    return e


def _ws(ep_size=4, rank=1, rungs=K.SM107_RUNGS, max_num_tokens=1024, chunk=16384):
    return K.build_workspace(
        object(),
        rank,
        ep_size,
        LOCAL,
        H,
        INTER,
        TOP_K,
        max_num_tokens,
        chunk,
        torch.device("cpu"),
        situ=(4.0, 25.0),
        rungs=rungs,
    )


def _experts():
    e = LOCAL
    return (
        torch.zeros(e, 2 * INTER, H // 2, dtype=torch.uint8),
        torch.zeros(e, 2 * INTER, H // 16, dtype=torch.uint8),
        torch.zeros(e, H, INTER // 2, dtype=torch.uint8),
        torch.zeros(e, H, INTER // 16, dtype=torch.uint8),
        torch.ones(e),
        torch.ones(e),
        torch.ones(e),
    )


def _rows(n, seed):
    g = torch.Generator().manual_seed(seed)
    x4 = torch.randint(0, 256, (n, H // 2), dtype=torch.uint8, generator=g)
    sf = torch.randint(0, 256, (n, SF_COLS), dtype=torch.uint8, generator=g)
    ids = torch.randint(0, 4 * LOCAL, (n, TOP_K), dtype=torch.int32, generator=g)
    weights = torch.rand(n, TOP_K, generator=g)
    return x4, sf, ids, weights


@pytest.mark.parametrize(
    ("choice", "ep_size", "expected"),
    [(None, 16, set()), ("stages2", 16, {4096, 8192}), ("stages2", 8, set())],
)
def test_large_tactic_matches_workspace_query_and_launch(
    engine, monkeypatch, choice, ep_size, expected
):
    env = "TRTLLM_K31_MEGAMOE_LARGE_TACTIC"
    if choice is None:
        monkeypatch.delenv(env, raising=False)
    else:
        monkeypatch.setenv(env, choice)
    ws = rubin_megamoe_workspace(
        object(), 1, ep_size, LOCAL, H, INTER, 8192, 8192, torch.device("cpu"), rungs=(32, 4096)
    )

    # The bucket retains the launch choice even if the environment changes.
    monkeypatch.setenv(env, "stages2" if choice is None else "")
    experts = _experts()
    for bucket in ws.buckets:
        assert bucket.resolved_tactic == (bucket.max_tokens,)
        K.run_in_bucket(ws, bucket, experts, 0)
    assert [cap for cap, _ in engine.queries] == [32, 4096, 8192]
    assert {cap for cap, tactic in engine.queries if tactic is not None} == expected
    for (cap, tactic), launch in zip(engine.queries, engine.launches, strict=True):
        assert launch["bucket"] == cap
        encoded = launch["precomputed_tactic"]
        assert (ast.literal_eval(encoded) if encoded is not None else None) == tactic
        if cap in expected:
            assert tactic[1] == [4, 1, 1]
            assert tactic[3:5] == (("phase_interleave", 3), "atomic_counter")
            assert tactic[7] == 2


def test_invalid_large_tactic_is_rejected_before_workspace_setup(engine, monkeypatch):
    env = "TRTLLM_K31_MEGAMOE_LARGE_TACTIC"
    monkeypatch.setenv(env, "stage2")
    with pytest.raises(ValueError, match=env):
        rubin_megamoe_workspace(
            object(), 1, 16, LOCAL, H, INTER, 8192, 8192, torch.device("cpu"), rungs=(32, 4096)
        )
    assert not engine.queries


@pytest.mark.parametrize("order", [(40, 96, 40, 96), (96, 40, 96, 40)])
def test_replay_after_any_size(engine, order):
    """A call's writes depend only on its own rows: a graph captured at one row count replays
    the same staging after any other. A tail a replay of a larger size left behind is reset."""
    ws, ex = _ws(), _experts()
    rows = {40: _rows(40, 3), 96: _rows(96, 4)}
    seen = {}
    for n in order:
        bucket = K.select_bucket(ws, 96)
        bucket.topk_idx.fill_(7)  # what another graph's replay may have left
        bucket.topk_weights.fill_(3.0)
        K.run(ws, *rows[n], ex, 96, n)
        launch = engine.launches[-1]
        snap = (launch["ids"], launch["weights"], launch["activation_rows"])
        if n in seen:
            assert all(torch.equal(a, b) for a, b in zip(seen[n], snap))
        seen[n] = snap
        assert bool((launch["ids"][n:] == -1).all()) and not launch["weights"][n:].any()


# --- rubin_megamoe_in_bucket: the launch on a bucket its producers filled ---


# ---- the references under adaptive EPLB: expert ids, home weights -----------------------------------------------

_REF_RANKS, _REF_HOME, _REF_SLOTS, _REF_H, _REF_I, _REF_K = 2, 4, 6, 128, 64, 2


def _reference_inputs():
    """Two ranks of 4 home experts and 2 replica slots each, whose replica slots hold other values than
    any home slot (an install has not copied a replica yet); rank 1's 5 rows pick experts on both ranks."""
    g = torch.Generator().manual_seed(7)

    def codes(*shape):
        return torch.randint(0, 256, shape, generator=g, dtype=torch.uint8)

    def scales(*shape):  # finite E4M3 bytes between 0.5 and 1.4
        return torch.randint(0x30, 0x3C, shape, generator=g, dtype=torch.uint8)

    def per_rank(make):
        return [make() for _ in range(_REF_RANKS)]

    s, h, i = _REF_SLOTS, _REF_H, _REF_I
    weights = dict(
        fc1_w=per_rank(lambda: codes(s, 2 * i, h // 2)),
        fc1_s=per_rank(lambda: scales(s, 2 * i, h // 16)),
        fc2_w=per_rank(lambda: codes(s, h, i // 2)),
        fc2_s=per_rank(lambda: scales(s, h, i // 16)),
        fc31_alpha=per_rank(lambda: torch.rand(s, generator=g) + 0.5),
        fc2_alpha=per_rank(lambda: torch.rand(s, generator=g) + 0.5),
        fc1_norm_const=per_rank(lambda: torch.ones(s)),
    )
    rows = 5
    x4 = {1: codes(rows, h // 2)}
    sf = {1: scales(rows, h // 16)}
    experts = torch.tensor([[4, 0], [5, 7], [0, 3], [6, -1], [4, 1]], dtype=torch.int32)
    gates = {1: torch.rand(rows, _REF_K, generator=g)}
    return weights, x4, sf, experts, gates, rows


def _slots_of(experts):
    """The home slot of every expert id: rank ``e // 4``, slot ``e % 4`` of its 6."""
    home = torch.div(experts, _REF_HOME, rounding_mode="floor") * _REF_SLOTS + experts % _REF_HOME
    return torch.where(experts < 0, experts, home)


def _ref_ws():
    return types.SimpleNamespace(ep_rank=1, top_k=_REF_K)


def _planes(weights):
    return [weights[p] for p in ("fc1_w", "fc1_s", "fc2_w", "fc2_s")] + [
        weights[p] for p in ("fc31_alpha", "fc2_alpha", "fc1_norm_const")
    ]


def test_the_reference_reads_expert_ids_under_adaptive_eplb_from_the_home_slots():
    """With the launch's adaptive arguments the ids are expert ids: expert 4 is rank 1's home slot 0,
    not rank 0's replica slot 4. The reference equals the one over the same experts' home slot ids."""
    weights, x4, sf, experts, gates, rows = _reference_inputs()
    planes = _planes(weights)
    adaptive = dict(adaptive_route_experts=_REF_RANKS * _REF_HOME, adaptive_route_tables="unread")
    by_expert = rubin_megamoe.reference(
        x4, sf, {1: experts}, gates, *planes, _ref_ws(), rows, rows, adaptive
    )
    by_slot = rubin_megamoe.reference(
        x4, sf, {1: _slots_of(experts)}, gates, *planes, _ref_ws(), rows, rows
    )
    assert torch.allclose(by_expert, by_slot, rtol=0, atol=0)
    # Read as slot ids, the same ids land on replica slots (expert 4 on rank 0's slot 4): another result.
    as_slots = rubin_megamoe.reference(x4, sf, {1: experts}, gates, *planes, _ref_ws(), rows, rows)
    assert not torch.allclose(by_expert, as_slots)


def test_the_bucket_reference_forwards_the_adaptive_arguments():
    weights, x4, sf, experts, gates, rows = _reference_inputs()
    planes = _planes(weights)
    adaptive = dict(adaptive_route_experts=_REF_RANKS * _REF_HOME)
    bucket = types.SimpleNamespace(
        activation=x4[1], activation_sf=sf[1], topk_idx=experts, topk_weights=gates[1]
    )
    got = in_bucket.rubin_megamoe_in_bucket.reference(bucket, *planes, _ref_ws(), rows, adaptive)
    want = rubin_megamoe.reference(
        x4, sf, {1: experts}, gates, *planes, _ref_ws(), rows, rows, adaptive
    )
    assert torch.allclose(got, want, rtol=0, atol=0)


def test_the_reference_refuses_an_expert_count_the_ranks_do_not_divide():
    weights, x4, sf, experts, gates, rows = _reference_inputs()
    with pytest.raises(AssertionError):
        rubin_megamoe.reference(
            x4,
            sf,
            {1: experts},
            gates,
            *_planes(weights),
            _ref_ws(),
            rows,
            rows,
            {"adaptive_route_experts": 7},
        )
