# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FC_SHARD (the MiniMax-M3.1 sm_107 TP4 / TP8 drafters): the drafter's fc as a column shard per rank + an all-gather.

``FcShard._check`` picks, per row count, the cuBLASLt config whose shard GEMM equals the full fc (the heuristic's
candidates for the full fc, then ``PINNED_CFG``). Each TP4 and TP8 shard computed with the chosen config equals the
matching columns of ``torch.nn.functional.linear(x, w)`` for every shard, every row count up to MAX_ROWS, real-scale and
2^+-12 block-scaled inputs other than the self-check's probes, eager and in a CUDA graph; the shards gathered in rank
order are the full fc. The wrapper takes a shard only for the fc it was built from and the checked row counts. The
selection itself (first accepted and matching candidate, per-row dispatch) and the TP2 per-row-count agreement are
pinned on CPU with mock ops. Default on; TRTLLM_M31_DISABLE_FC_SHARD=1 turns it off."""

import importlib
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm import m31_fc_shard

K, N, TP = 30720, 6144, 4
COLS = N // TP


def _require_sm107() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("the sm_107 targets run on SM107 only")
    for name, op in (
        ("minimax_m31_fc_shard_gemm", m31_fc_shard.fc_shard_op()),
        ("minimax_m31_fc_heuristic_cfgs", m31_fc_shard.fc_heuristic_op()),
        ("minimax_m31_fc_cfg_check", m31_fc_shard.fc_cfg_check_op()),
    ):
        assert op is not None, f"this build has no mv2_minimax_m3::{name}"


def _mapping(rank: int, tp: int = TP) -> SimpleNamespace:
    return SimpleNamespace(tp_size=tp, tp_rank=rank)


@pytest.fixture(scope="module")
def fc() -> torch.nn.Linear:
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    g = torch.Generator(device="cpu").manual_seed(2026)
    w = (torch.randn(N, K, generator=g) * 0.02).to(torch.bfloat16)
    layer = torch.nn.Linear(K, N, bias=False, device="cuda", dtype=torch.bfloat16)
    layer.weight.data.copy_(w)
    return layer


@pytest.fixture(scope="module", params=[4, 8], ids=["tp4", "tp8"])
def shards(fc: torch.nn.Linear, request: pytest.FixtureRequest) -> list[m31_fc_shard.FcShard]:
    _require_sm107()
    tp = request.param
    out = []
    for r in range(tp):
        shard, why = m31_fc_shard.FcShard._check(fc, tp, r, _mapping(r, tp))
        assert why is None and shard is not None, why
        out.append(shard)
    return out


def _inputs(rows: int, stress: bool) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(100 + rows)
    x = torch.randn(rows, K, generator=g)
    if stress:
        e = torch.randint(-12, 13, (rows, K // 128), generator=g).float()
        x = x * torch.pow(2.0, e).repeat_interleave(128, dim=1)
    return x.to(torch.bfloat16).cuda()


def test_the_heuristic_ranks_usable_configs_for_the_full_fc(fc: torch.nn.Linear) -> None:
    _require_sm107()
    shard_w = fc.weight[:COLS].contiguous()
    for rows in (1, m31_fc_shard.MAX_ROWS):
        flat = list(
            m31_fc_shard.fc_heuristic_op()(fc.weight, rows, m31_fc_shard.HEURISTIC_CANDIDATES)
        )
        assert flat, "cuBLASLt's heuristic returned no config for the full fc"
        cfg_len = len(m31_fc_shard.PINNED_CFG)
        assert len(flat) % cfg_len == 0 and len(flat) <= cfg_len * m31_fc_shard.HEURISTIC_CANDIDATES
        ranked = [tuple(flat[i : i + cfg_len]) for i in range(0, len(flat), cfg_len)]
        assert m31_fc_shard.candidate_cfgs(fc.weight, rows) == list(
            dict.fromkeys([*ranked, m31_fc_shard.PINNED_CFG])
        )
        accepted = [
            list(c) for c in ranked if m31_fc_shard.fc_cfg_check_op()(shard_w, rows, list(c))
        ]
        assert accepted, "cuBLASLt declines every config its heuristic ranks for the shard"
        x = _inputs(rows, False)
        assert m31_fc_shard.fc_shard_op()(x, shard_w, accepted[0]).shape == (rows, COLS)


def test_cublaslt_declines_an_invalid_config(fc: torch.nn.Linear) -> None:
    _require_sm107()
    shard_w = fc.weight[:COLS].contiguous()
    bogus = [100000, *m31_fc_shard.PINNED_CFG[1:]]
    assert m31_fc_shard.fc_cfg_check_op()(shard_w, 1, bogus) is False
    with pytest.raises(RuntimeError, match="declines this config"):
        m31_fc_shard.fc_shard_op()(_inputs(1, False), shard_w, bogus)


@pytest.mark.parametrize("stress", [False, True])
@pytest.mark.parametrize("rows", list(range(1, m31_fc_shard.MAX_ROWS + 1)))
def test_every_shard_is_the_full_fc_columns(
    fc: torch.nn.Linear, shards: list[m31_fc_shard.FcShard], rows: int, stress: bool
) -> None:
    x = _inputs(rows, stress)
    full = F.linear(x, fc.weight)
    cols = shards[0].w_shard.shape[0]
    parts = [s.partial(x) for s in shards]
    for r, got in enumerate(parts):
        assert torch.equal(got, full[:, r * cols : (r + 1) * cols]), r
    assert torch.equal(torch.cat(parts, dim=-1), full)


def test_the_shard_in_a_cuda_graph(fc: torch.nn.Linear, shards: list[m31_fc_shard.FcShard]) -> None:
    x = _inputs(8, True)
    r, shard = len(shards) - 1, shards[-1]
    cols = shard.w_shard.shape[0]
    out = torch.empty(8, cols, dtype=torch.bfloat16, device="cuda")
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
    assert torch.equal(out, F.linear(x, fc.weight)[:, r * cols : (r + 1) * cols])


def test_the_wrapper_shards_checks_and_gathers(
    fc: torch.nn.Linear, shards: list[m31_fc_shard.FcShard], monkeypatch: pytest.MonkeyPatch
) -> None:
    x = _inputs(7, False)
    s0 = shards[0]
    assert s0.applies(fc, 7) and s0.applies(fc, m31_fc_shard.MAX_ROWS)
    assert not s0.applies(fc, m31_fc_shard.MAX_ROWS + 1) and not s0.applies(fc, 0)
    other = torch.nn.Linear(K, N, bias=False, device="cuda", dtype=torch.bfloat16)
    assert not s0.applies(other, 7)
    parts = [s.partial(x) for s in shards]
    assert all(p.shape == (7, s0.w_shard.shape[0]) for p in parts)
    # The all-gather concatenates the ranks' tensors in rank order along dim.
    seen = []

    def allgather(y: torch.Tensor, mapping: SimpleNamespace, dim: int) -> torch.Tensor:
        seen.append((y, mapping, dim))
        return torch.cat(parts, dim=dim)

    monkeypatch.setattr(m31_fc_shard, "allgather", allgather)
    monkeypatch.setattr(s0, "_fast_gather", None)
    assert torch.equal(s0.gather(parts[0]), fc(x))
    assert len(seen) == 1 and seen[0][0] is parts[0] and seen[0][1] is s0.mapping


def test_a_row_count_without_a_config_keeps_the_stock_path(
    fc: torch.nn.Linear, monkeypatch: pytest.MonkeyPatch
) -> None:
    _require_sm107()
    real = m31_fc_shard.candidate_cfgs
    last = m31_fc_shard.MAX_ROWS
    monkeypatch.setattr(
        m31_fc_shard, "candidate_cfgs", lambda w, rows: [] if rows == last else real(w, rows)
    )
    shard, why = m31_fc_shard.FcShard._check(fc, TP, 0, _mapping(0))
    assert shard is None and f"at {last} rows" in why


def test_a_non_applicable_fc_keeps_the_stock_path() -> None:
    _require_sm107()
    fc = torch.nn.Linear(K, N, bias=True, device="cuda", dtype=torch.bfloat16)
    shard, why = m31_fc_shard.FcShard._check(fc, TP, 0, _mapping(0))
    assert shard is None and "do not apply" in why


def test_an_fc_without_a_weight_still_joins_the_agreement(monkeypatch: pytest.MonkeyPatch) -> None:
    """A refused fc with no weight still issues the agreement all-gather, on the current device."""
    if not torch.cuda.is_available():
        pytest.skip("the agreement all-gather runs on a CUDA device")
    monkeypatch.setattr(m31_fc_shard, "fc_shard_op", lambda: object())
    monkeypatch.setattr(m31_fc_shard, "fc_cfg_check_op", lambda: object())
    gathered = []

    def fake_allgather(t: torch.Tensor, mapping: SimpleNamespace, dim: int) -> torch.Tensor:
        gathered.append(t.clone())
        return torch.cat([t] * TP, dim=dim)

    monkeypatch.setattr(m31_fc_shard, "allgather", fake_allgather)
    shard = m31_fc_shard.FcShard.build(torch.nn.Module(), _mapping(0))
    assert shard is None
    assert len(gathered) == 1
    assert gathered[0].device == torch.device("cuda", torch.cuda.current_device())
    assert gathered[0].tolist() == [0]


def test_tp2_ranks_drop_a_row_count_any_rank_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    """TP2 agrees per row count: a row count that failed on either rank is dropped on both, and the served row counts
    are a subset of the ones with a chosen config."""
    tp2 = importlib.import_module(
        "tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2.ops.gemm.m31_fc_shard"
    )
    want = range(1, tp2.MAX_ROWS + 1)
    shard = tp2.FcShard(torch.empty(4, 2), torch.empty(2, 2), _mapping(0, 2), Mock())
    shard._cfgs = {r: [r] for r in want if r != 3}
    monkeypatch.setattr(
        tp2.FcShard, "_check", classmethod(lambda cls, *args: (shard, None, {3: "no config"}))
    )
    monkeypatch.setattr(tp2, "_AGREE_DEVICE", "cpu")
    monkeypatch.setattr(tp2.torch.cuda, "is_available", lambda: True)
    other = torch.tensor(
        [0 if r == 5 else 1 for r in want], dtype=torch.int32
    )  # rank 1 failed at 5 rows
    monkeypatch.setattr(tp2, "allgather", lambda t, mapping, dim: torch.cat([t, other], dim=dim))
    assert tp2.FcShard.build(torch.nn.Module(), _mapping(0, 2)) is shard
    assert 3 not in shard.rows and 5 not in shard.rows
    assert shard.rows == tuple(r for r in want if r not in (3, 5))
    assert set(shard.rows) <= set(shard._cfgs)


def _probe(value: float) -> torch.Tensor:
    return torch.full((1, 2), value)


def test_select_takes_the_first_accepted_config_equal_on_every_probe() -> None:
    w = torch.zeros(2, 2)
    probes = [(_probe(0.0), _probe(1.0)), (_probe(1.0), _probe(2.0))]
    # 1: declined; 2: equal on the first probe only; 3 and 4: equal on both.
    check = Mock(side_effect=lambda w_, rows, cfg: cfg[0] != 1)
    outputs = {
        2: [_probe(1.0), _probe(0.0)],
        3: [_probe(1.0), _probe(2.0)],
        4: [_probe(1.0), _probe(2.0)],
    }
    op = Mock(side_effect=lambda x, w_, cfg: outputs[cfg[0]][int(x[0, 0].item())])
    cfg, rejected, differing = m31_fc_shard.select_cfg(
        op, check, w, 5, [(1,), (2,), (3,), (4,)], probes
    )
    assert (cfg, rejected, differing) == ([3], 1, 1)
    assert check.call_args_list == [call(w, 5, [1]), call(w, 5, [2]), call(w, 5, [3])]
    assert [c.args[2] for c in op.call_args_list] == [[2], [2], [3], [3]]


def test_select_reports_why_no_config_serves() -> None:
    w = torch.zeros(2, 2)
    probes = [(_probe(0.0), _probe(1.0))]
    check = Mock(side_effect=lambda w_, rows, cfg: cfg[0] != 1)
    op = Mock(return_value=_probe(0.0))
    assert m31_fc_shard.select_cfg(op, check, w, 3, [(1,), (2,), (3,)], probes) == (None, 1, 2)
    assert "1 declined by cuBLASLt, 2 differ" in m31_fc_shard.decline_reason(3, 1, 2)


@pytest.mark.parametrize("where", ["check", "op"])
def test_select_propagates_cublas_failures(where: str) -> None:
    error = RuntimeError("minimax_m31_fc_shard_gemm: cublasLtMatmul failed with cuBLAS status 13")
    check = Mock(side_effect=error) if where == "check" else Mock(return_value=True)
    op = Mock(side_effect=error)
    with pytest.raises(RuntimeError, match="status 13"):
        m31_fc_shard.select_cfg(
            op, check, torch.zeros(2, 2), 1, [(1,), (2,)], [(_probe(0.0), _probe(0.0))]
        )


def test_partial_uses_the_config_chosen_for_its_row_count() -> None:
    w = torch.zeros(4, 2, dtype=torch.bfloat16)
    op = Mock(return_value=torch.zeros(1, 2))
    shard = m31_fc_shard.FcShard(w, w[:2], _mapping(0), op)
    shard._cfgs = {1: [11], 2: [22]}
    shard.partial(torch.zeros(1, 2))
    shard.partial(torch.zeros(2, 2))
    assert [c.args[2] for c in op.call_args_list] == [[11], [22]]


def test_candidates_put_the_heuristic_first_and_pin_last(monkeypatch: pytest.MonkeyPatch) -> None:
    pinned = m31_fc_shard.PINNED_CFG
    other = (1, 2, 9, 2, 0, 1, 35, 0, 3)
    heuristic = Mock(return_value=list(other) + list(pinned) + list(other))
    monkeypatch.setattr(m31_fc_shard, "fc_heuristic_op", lambda: heuristic)
    assert m31_fc_shard.candidate_cfgs(torch.zeros(1, 1), 3) == [other, pinned]
    heuristic.assert_called_once()
    heuristic.return_value = list(other)[:-1]
    with pytest.raises(RuntimeError, match="per config"):
        m31_fc_shard.candidate_cfgs(torch.zeros(1, 1), 3)
    monkeypatch.setattr(m31_fc_shard, "fc_heuristic_op", lambda: None)
    assert m31_fc_shard.candidate_cfgs(torch.zeros(1, 1), 3) == [pinned]


def test_probes_are_seeded_and_cover_both_kinds() -> None:
    probes = m31_fc_shard.probe_inputs(3, 256, torch.device("cpu"))
    assert len(probes) == 2 * m31_fc_shard.PROBES_PER_KIND
    assert all(p.shape == (3, 256) and p.dtype == torch.bfloat16 for p in probes)
    again = m31_fc_shard.probe_inputs(3, 256, torch.device("cpu"))
    assert all(torch.equal(a, b) for a, b in zip(probes, again))
    assert not torch.equal(probes[0], m31_fc_shard.probe_inputs(4, 256, torch.device("cpu"))[0][:3])
    per_kind = m31_fc_shard.PROBES_PER_KIND
    real = torch.stack(probes[:per_kind]).float()
    scaled = torch.stack(probes[per_kind:]).float()
    assert real.abs().max() < 16
    # Each scaled probe is its real probe times one power of two per 128-column block, within 2^+-12.
    exps = torch.log2(scaled / real)
    assert torch.equal(exps, exps.round()) and exps.abs().max() <= 12
    blocks = exps.view(per_kind, 3, 2, 128)
    assert torch.equal(blocks, blocks[..., :1].expand_as(blocks))
    assert exps.min() <= -8 and exps.max() >= 8


def test_the_setup_line_lists_the_configs_by_row_count() -> None:
    cfgs = {1: [1], 2: [1], 3: [2], 4: [1], 6: [1]}
    assert m31_fc_shard.describe_cfgs(cfgs) == "1-2 rows [1]; 3 rows [2]; 4 rows [1]; 6 rows [1]"


@pytest.mark.parametrize("target", ["tp4", "tp8"])
@pytest.mark.parametrize(
    "env, expected", [({}, True), ({"TRTLLM_M31_DISABLE_FC_SHARD": "1"}, False)]
)
def test_fc_shard_default_on_and_kill_switch(
    monkeypatch: pytest.MonkeyPatch, target: str, env: dict[str, str], expected: bool
) -> None:
    pkg = f"tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__{target}"
    m31_switches = importlib.import_module(f"{pkg}.m31_switches")
    dspark = importlib.import_module(f"{pkg}.dspark")
    try:
        with monkeypatch.context() as m:
            m.delenv("TRTLLM_M31_DISABLE_FC_SHARD", raising=False)
            for name, value in env.items():
                m.setenv(name, value)
            importlib.reload(m31_switches)
            assert importlib.reload(dspark).FC_SHARD is expected
    finally:
        # Reload after the context restored the caller's environment.
        importlib.reload(m31_switches)
        importlib.reload(dspark)
