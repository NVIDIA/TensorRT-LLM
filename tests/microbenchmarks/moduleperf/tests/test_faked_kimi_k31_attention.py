# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-side regressions for the Kimi K3.1 controlled-index recipe."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
from moduleperf.adapters.attention_faked import AttentionFakedAdapter
from moduleperf.adapters.attention_module import AttentionModuleAdapter, inputs_seed, weight_seed
from moduleperf.adapters.base import InputPack, ModuleAdapterSkip, ModuleHandle
from moduleperf.cli import build_plan, dry_run_payload, load_cases
from moduleperf.inputs.dsa_index import index_rows
from moduleperf.recipes.faked import kimi_k31_attention as faked
from moduleperf.recipes.production import kimi_k31_attention as production
from moduleperf.recipes.subgraph import ChainStage, get_recipe
from moduleperf.runner.worker import run_candidate
from moduleperf.specs import RunContext, TimingConfig, load_case_rows, make_run_spec

pytestmark = pytest.mark.cpu_only
_CASES = Path(__file__).resolve().parents[1] / "cases"


def _row(pattern="balanced"):
    _, rows = load_case_rows(_CASES / "smoke_attention_faked.csv")
    return next(dict(item.row) for item in rows if item.row["index_pattern"] == pattern)


def _production_row():
    _, rows = load_case_rows(_CASES / "smoke_attention_module.csv")
    return next(dict(item.row) for item in rows if item.row["recipe"] == production.RECIPE.name)


def test_cli_plans_both_controlled_index_rows():
    payload = dry_run_payload(build_plan(load_cases([_CASES / "smoke_attention_faked.csv"])))
    assert payload["candidate_count"] == 2
    assert {row["status"] for row in payload["candidates"]} == {"planned"}
    assert {row["adapter"] for row in payload["candidates"]} == {"attention_faked"}


def test_paired_rows_keep_the_production_fixture_and_seeds():
    recipe = get_recipe("attention", "kimi_k31_attention_faked")
    assert recipe is faked.RECIPE
    assert (recipe.impl, recipe.model_core, recipe.stages) == (
        "v2_faked",
        "kimi_k31",
        production.RECIPE.stages,
    )
    prod_row = _production_row()
    prod_run = make_run_spec(AttentionModuleAdapter().validate_row(prod_row))
    ctx = SimpleNamespace(rank=0, random_seed=7)
    seen = {prod_run.candidate_id}
    for pattern in ("balanced", "hotspot"):
        row = _row(pattern)
        expected_id = prod_row["case_id"].replace("v2_module", "v2_faked").removesuffix("__time")
        assert row["case_id"] == f"{expected_id}__{pattern}__time"
        case = AttentionFakedAdapter().validate_row(row)
        assert case.workload["index_topk"] == 2048
        assert case.timing["cuda_graph"] is True
        run = make_run_spec(case)
        assert run.candidate_id not in seen
        seen.add(run.candidate_id)
        anchor = faked._production_run(run)
        assert anchor.candidate_id == prod_run.candidate_id
        assert anchor.requested_config == prod_run.requested_config
        assert weight_seed(anchor, ctx, production.RECIPE) == weight_seed(
            prod_run, ctx, production.RECIPE
        )
        assert inputs_seed(anchor, ctx) == inputs_seed(prod_run, ctx)


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        ({"index_pattern": ""}, "requires index_pattern"),
        ({"index_pattern": "other"}, "index_pattern"),
        ({"attention_family": "gqa"}, "attention_family=dsa"),
        ({"index_topk": "1024"}, "index_topk=2048"),
        ({"world_size": "8"}, "world_size=1"),
        ({"seq_len": "2", "num_contexts": "1"}, "seq_len=1 and num_contexts=0"),
        ({"recipe": "kimi_k31_attention_module"}, "requires impl=v2_module"),
    ],
)
def test_rejects_unpaired_configurations(fields, error):
    with pytest.raises(ValueError, match=error):
        AttentionFakedAdapter().validate_row({**_row(), **fields})


def test_production_route_does_not_accept_synthetic_indices():
    with pytest.raises(ValueError, match="index_pattern requires impl=v2_faked"):
        AttentionModuleAdapter().validate_row({**_production_row(), "index_pattern": "hotspot"})


def test_fixed_topk_frequency_and_page_footprint():
    expected = {"balanced": (8192, 2, 128), "hotspot": (2048, 8, 32)}
    for pattern, (positions, count, pages) in expected.items():
        rows = index_rows(8, 8192, 2048, pattern)
        assert len(rows) == 8
        for row in rows:
            assert len(row) == len(set(row)) == 2048
            assert row == sorted(row) and 0 <= row[0] <= row[-1] < 8192
            assert len({offset // 64 for offset in row}) == pages
        frequencies = Counter(i for row in rows for i in row)
        assert len(frequencies) == positions and set(frequencies.values()) == {count}


def test_odd_context_and_short_decode_boundary():
    rows = index_rows(3, 2049, 2048, "balanced")
    assert all(len(set(row)) == 2048 and min(row) >= 0 and max(row) < 2049 for row in rows)
    with pytest.raises(ValueError, match="index_topk < kv_len"):
        index_rows(1, 2048, 2048, "hotspot")


class _Indexer:
    def forward_from_projected(self, metadata, hidden_states, intermediates, is_generation=None):
        return "native topk"


def transform_local_topk_and_prepare_pool_view(topk, block_table):
    # Tiny CPU spy for the production remap contract, with nonidentity page order.
    return tuple(block_table[pos // 64] * 64 + pos % 64 for pos in topk[0])


class _Backend:
    def __init__(self):
        self.indexer = _Indexer()

    def sparse_attn_predict(self, hidden, metadata):
        indexer = self.indexer
        topk = indexer.forward_from_projected(metadata, hidden, None, is_generation=True)
        return transform_local_topk_and_prepare_pool_view(topk, metadata)

    def forward(self, hidden, metadata):
        return self.sparse_attn_predict(hidden, metadata)


def test_chain_reuses_one_prestaged_buffer_at_the_logical_topk_boundary(monkeypatch):
    events = []
    backend = _Backend()
    page_table = tuple(reversed(range(4, 132)))

    backend.indexer._update_k_cache = lambda: events.append("index append")

    def forward_generation_sparse_attn(hidden, metadata):
        physical = backend.forward(hidden, metadata)
        events.append("latent append + sparse MLA")
        return physical

    def _forward_dsa_attn(hidden, metadata):
        backend.indexer._update_k_cache()
        return forward_generation_sparse_attn(hidden, metadata)

    def build(run, ctx):
        events.append("production build")
        return ModuleHandle(
            module=_forward_dsa_attn,
            state={
                "runtime": _forward_dsa_attn,
                "mixer": SimpleNamespace(mqa=backend),
                "graph_ops": SimpleNamespace(_forward_dsa_attn=_forward_dsa_attn),
                "metadata": page_table,
                "plan": production.step_plan(run.case),
                "device": "cuda",
            },
            introspection={"step": {}},
        )

    def tensor(rows, *, dtype, device):
        assert (dtype, device) == ("int32", "cuda")
        events.append("stage logical topk")
        return rows

    def stage_calls(handle, inputs):
        attention = production.chain(handle, inputs)
        attention()  # production stages prime the core output during setup
        return (
            ChainStage("projection", lambda: None),
            ChainStage("attention", attention),
            ChainStage("output", lambda: None),
        )

    monkeypatch.setattr(production, "build", build)
    monkeypatch.setattr(production, "stages", stage_calls)
    monkeypatch.setattr(
        production, "make_inputs", lambda *_: InputPack({"hidden_states": "x"}, {}, seed=0)
    )
    monkeypatch.setattr(production, "_with_attrs", lambda _, forward: forward)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(tensor=tensor, int32="int32"))
    adapter = AttentionFakedAdapter()
    run = make_run_spec(adapter.validate_row(_row("hotspot")))
    ctx = SimpleNamespace(world_size=1)
    handle = adapter.build(run, ctx)
    assert handle.introspection["actual_config"]["index_pattern"] == "hotspot"
    inputs = adapter.make_inputs(run, handle, ctx)
    call = adapter.run(handle, inputs)
    assert events == ["production build", "stage logical topk"]
    for _ in range(2):
        output = call()
        assert len(output) == 2048
        assert output[0] == page_table[0] * 64 and output[64] == page_table[1] * 64
    assert events[2:] == ["index append", "latent append + sparse MLA"] * 2
    staged = adapter.stage_callables(handle, inputs)
    assert [stage.name for stage in staged] == list(production.RECIPE.stages)
    assert staged[1].call() == output
    assert events[2:] == ["index append", "latent append + sparse MLA"] * 4
    assert _Indexer().forward_from_projected(None, None, None) == "native topk"

    # A measured wheel bypassing the prediction after graph dispatch cannot report success.
    monkeypatch.setattr(backend, "forward", lambda *_: None)
    for measured in (call, staged[1].call):
        with pytest.raises(
            ModuleAdapterSkip,
            match="version_incompatible:CompositionMismatch: .*consume the fixed Top-K",
        ):
            measured()


def test_present_model_with_changed_signature_reports_actionable_skip(monkeypatch, tmp_path):
    backend = _Backend()
    backend.indexer.forward_from_projected = lambda metadata: None

    def _forward_dsa_attn(indexer, forward_generation_sparse_attn):
        indexer._update_k_cache()
        return forward_generation_sparse_attn()

    handle = ModuleHandle(
        module=None,
        state={
            "mixer": SimpleNamespace(mqa=backend),
            "graph_ops": SimpleNamespace(_forward_dsa_attn=_forward_dsa_attn),
        },
        introspection={},
    )
    monkeypatch.setattr(production, "build", lambda *_: handle)
    adapter = AttentionFakedAdapter()
    run = make_run_spec(adapter.validate_row(_row()))
    ctx = RunContext(0, 1, None, None, 0, "inproc", str(tmp_path), {})
    result = run_candidate(run, adapter, ctx, TimingConfig(mode="eager"))
    assert result.status == "skipped"
    assert result.skip_reason.startswith("version_incompatible:CompositionMismatch:")
    assert "forward_from_projected signature" in result.skip_reason


def test_unrelated_build_failure_stays_a_failure(monkeypatch):
    def build(*args):
        raise RuntimeError("other failure")

    monkeypatch.setattr(production, "build", build)
    adapter = AttentionFakedAdapter()
    run = make_run_spec(adapter.validate_row(_row()))
    with pytest.raises(RuntimeError, match="other failure") as failure:
        adapter.build(run, SimpleNamespace())
    assert failure.type is RuntimeError


def test_missing_model_wheel_is_a_version_incompatible_skip(monkeypatch):
    def build(*args):
        raise ModuleNotFoundError("Kimi K3.1 not present in wheel")

    monkeypatch.setattr(production, "build", build)
    adapter = AttentionFakedAdapter()
    run = make_run_spec(adapter.validate_row(_row()))
    with pytest.raises(ModuleAdapterSkip, match="version_incompatible:ModuleNotFoundError"):
        adapter.build(run, SimpleNamespace())
