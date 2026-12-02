# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FC_SHARD on the sm_107 TP4 target: the drafter's fc as a column shard per rank + an all-gather.

``FcShard._check`` picks, per row count, the cuBLASLt config whose shard GEMM equals the full fc (the heuristic's
candidates for the full fc, then ``PINNED_CFG``). Each 1536-column shard computed with the chosen config equals the
matching columns of ``torch.nn.functional.linear(x, w)`` for every shard, every row count up to MAX_ROWS, real-scale and
2^+-12 block-scaled inputs other than the self-check's probes, eager and in a CUDA graph; the shards gathered in rank
order are the full fc. The wrapper takes a shard only for the fc it was built from and the checked row counts. Default
on; TRTLLM_M31_DISABLE_FC_SHARD=1 turns it off."""

import importlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm import m31_fc_shard

K, N, TP = 30720, 6144, 4
COLS = N // TP


def _require_sm107():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("the sm_107 TP4 target runs on SM107 only")
    assert m31_fc_shard.fc_shard_op() is not None, (
        "this build has no mv2_minimax_m3::minimax_m31_fc_shard_gemm"
    )
    assert m31_fc_shard.fc_heuristic_op() is not None, (
        "this build has no mv2_minimax_m3::minimax_m31_fc_heuristic_cfgs"
    )


def _mapping(rank):
    return SimpleNamespace(tp_size=TP, tp_rank=rank)


@pytest.fixture(scope="module")
def fc():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    g = torch.Generator(device="cpu").manual_seed(2026)
    w = (torch.randn(N, K, generator=g) * 0.02).to(torch.bfloat16)
    layer = torch.nn.Linear(K, N, bias=False, device="cuda", dtype=torch.bfloat16)
    layer.weight.data.copy_(w)
    return layer


@pytest.fixture(scope="module")
def shards(fc):
    _require_sm107()
    out = []
    for r in range(TP):
        shard, why = m31_fc_shard.FcShard._check(fc, TP, r, _mapping(r))
        assert why is None and shard is not None, why
        out.append(shard)
    return out


def _inputs(rows, stress):
    g = torch.Generator(device="cpu").manual_seed(100 + rows)
    x = torch.randn(rows, K, generator=g)
    if stress:
        e = torch.randint(-12, 13, (rows, K // 128), generator=g).float()
        x = x * torch.pow(2.0, e).repeat_interleave(128, dim=1)
    return x.to(torch.bfloat16).cuda()


def test_the_heuristic_lists_configs_for_the_full_fc(fc):
    _require_sm107()
    for rows in (1, m31_fc_shard.MAX_ROWS):
        cands = m31_fc_shard.candidate_cfgs(fc.weight, rows)
        assert cands[-1] == m31_fc_shard.PINNED_CFG or m31_fc_shard.PINNED_CFG in cands
        assert len(cands) >= 2, "cuBLASLt's heuristic returned no config for the full fc"
        assert all(len(c) == len(m31_fc_shard.PINNED_CFG) for c in cands)
        assert len(set(cands)) == len(cands)


@pytest.mark.parametrize("stress", [False, True])
@pytest.mark.parametrize("rows", list(range(1, m31_fc_shard.MAX_ROWS + 1)))
def test_every_shard_is_the_full_fc_columns(fc, shards, rows, stress):
    x = _inputs(rows, stress)
    full = F.linear(x, fc.weight)
    parts = [s.partial(x) for s in shards]
    for r, got in enumerate(parts):
        assert torch.equal(got, full[:, r * COLS : (r + 1) * COLS]), r
    assert torch.equal(torch.cat(parts, dim=-1), full)


def test_the_shard_in_a_cuda_graph(fc, shards):
    x = _inputs(8, True)
    shard = shards[3]
    out = torch.empty(8, COLS, dtype=torch.bfloat16, device="cuda")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        out.copy_(shard.partial(x))  # set the algo up outside the capture
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out.copy_(shard.partial(x))
    x.copy_(_inputs(8, False))  # the replay reads the new rows
    out.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, F.linear(x, fc.weight)[:, 3 * COLS : 4 * COLS])


def test_the_wrapper_shards_checks_and_gathers(fc, shards, monkeypatch):
    x = _inputs(7, False)
    s0 = shards[0]
    assert s0.applies(fc, 7) and s0.applies(fc, m31_fc_shard.MAX_ROWS)
    assert not s0.applies(fc, m31_fc_shard.MAX_ROWS + 1) and not s0.applies(fc, 0)
    other = torch.nn.Linear(K, N, bias=False, device="cuda", dtype=torch.bfloat16)
    assert not s0.applies(other, 7)
    parts = [s.partial(x) for s in shards]
    assert all(p.shape == (7, COLS) for p in parts)
    # The all-gather concatenates the ranks' tensors in rank order along dim.
    seen = []

    def allgather(y, mapping, dim):
        seen.append((y, mapping, dim))
        return torch.cat(parts, dim=dim)

    monkeypatch.setattr(m31_fc_shard, "allgather", allgather)
    monkeypatch.setattr(s0, "_fast_gather", None)
    assert torch.equal(s0.gather(parts[0]), fc(x))
    assert len(seen) == 1 and seen[0][0] is parts[0] and seen[0][1] is s0.mapping


def test_a_non_applicable_fc_keeps_the_stock_path():
    _require_sm107()
    fc = torch.nn.Linear(K, N, bias=True, device="cuda", dtype=torch.bfloat16)
    shard, why = m31_fc_shard.FcShard._check(fc, TP, 0, _mapping(0))
    assert shard is None and "do not apply" in why


def _cpu_shard(op):
    w = torch.zeros(4, 2, dtype=torch.bfloat16)
    return m31_fc_shard.FcShard(w, w[:2], _mapping(0), op)


def test_select_skips_declined_and_mismatching_configs():
    want = torch.ones(1, 2)
    probes = [(torch.zeros(1, 2), want)]

    def op(x, w, cfg):
        if cfg[0] == 1:
            raise RuntimeError(
                "minimax_m31_fc_shard_gemm: config rejected: cublasLtMatmulAlgoCheck failed with cuBLAS status 15"
            )
        return want if cfg[0] == 3 else torch.zeros(1, 2)

    shard = _cpu_shard(Mock(side_effect=op))
    assert shard._select(1, [(1,), (2,), (3,), (4,)], probes) == [3]
    assert shard._select(1, [(1,), (2,)], probes) is None


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("CUDA error: an illegal memory access"),
        RuntimeError("minimax_m31_fc_shard_gemm: cublasLtMatmul failed with cuBLAS status 13"),
        torch.OutOfMemoryError("out of memory"),
    ],
)
def test_select_propagates_device_failures(error):
    shard = _cpu_shard(Mock(side_effect=error))
    with pytest.raises(type(error)):
        shard._select(1, [(1,), (2,)], [(torch.zeros(1, 2), torch.zeros(1, 2))])


def test_candidates_put_the_heuristic_first_and_pin_last(monkeypatch):
    pinned = m31_fc_shard.PINNED_CFG
    other = (1, 2, 9, 2, 0, 1, 35, 0, 3)
    heuristic = Mock(return_value=list(other) + list(pinned) + list(other))
    monkeypatch.setattr(m31_fc_shard, "fc_heuristic_op", lambda: heuristic)
    assert m31_fc_shard.candidate_cfgs(torch.zeros(1, 1), 3) == [other, pinned]
    heuristic.assert_called_once()
    monkeypatch.setattr(m31_fc_shard, "fc_heuristic_op", lambda: None)
    assert m31_fc_shard.candidate_cfgs(torch.zeros(1, 1), 3) == [pinned]


@pytest.mark.parametrize(
    "env, expected", [({}, True), ({"TRTLLM_M31_DISABLE_FC_SHARD": "1"}, False)]
)
def test_fc_shard_default_on_and_kill_switch(monkeypatch, env, expected):
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp4 import (  # noqa: E501
        dspark,
        m31_switches,
    )

    monkeypatch.delenv("TRTLLM_M31_DISABLE_FC_SHARD", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    importlib.reload(m31_switches)
    try:
        assert importlib.reload(dspark).FC_SHARD is expected
    finally:
        monkeypatch.delenv("TRTLLM_M31_DISABLE_FC_SHARD", raising=False)
        importlib.reload(m31_switches)
        importlib.reload(dspark)
    assert dspark.FC_SHARD is True
