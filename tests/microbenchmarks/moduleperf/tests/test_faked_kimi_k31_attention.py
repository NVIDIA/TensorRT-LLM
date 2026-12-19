# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-side regressions for the Kimi K3.1 controlled-index recipe."""

from __future__ import annotations

import sys
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from moduleperf.adapters.attention_faked import AttentionFakedAdapter
from moduleperf.adapters.attention_module import AttentionModuleAdapter, inputs_seed, weight_seed
from moduleperf.adapters.base import InputPack, ModuleAdapterSkip, ModuleHandle
from moduleperf.cli import build_plan, dry_run_payload, load_cases
from moduleperf.inputs.dsa_index import index_rows
from moduleperf.recipes.faked import _paired_attention
from moduleperf.recipes.faked import kimi_k31_attention as faked
from moduleperf.recipes.production import kimi_k31_attention as production
from moduleperf.recipes.subgraph import ChainStage, get_recipe
from moduleperf.runner import worker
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
        anchor = _paired_attention.production_run(run, production.RECIPE)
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
        ({"attention_family": "custom"}, "attention_family=dsa"),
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


def test_one_request_minimum_decode_still_distinguishes_page_footprints():
    adapter = AttentionFakedAdapter()
    pages = {}
    for pattern in ("balanced", "hotspot"):
        case = adapter.validate_row(
            {**_row(pattern), "batch_size": "1", "num_cached_tokens": "2048"}
        )
        plan = production.step_plan(case)
        (row,) = index_rows(plan["batch"], plan["kv_len"], case.workload["index_topk"], pattern)
        assert len(set(row)) == 2048 and 0 <= min(row) <= max(row) < 2049
        pages[pattern] = {offset // plan["stride_factor"] for offset in row}
    assert pages == {"balanced": set(range(33)), "hotspot": set(range(32))}


class _Indexer:
    def forward_from_projected(self, metadata, hidden_states, intermediates, is_generation=None):
        return "native topk"


def transform_local_topk_and_prepare_pool_view(topk, block_table):
    # Tiny CPU spy for the production remap contract, with nonidentity page order.
    return [block_table[pos // 64] * 64 + pos % 64 for pos in topk[0]], None


def thop_attention(*, sparse_attn_indices, output):
    output.append(sparse_attn_indices)


class _Backend:
    def __init__(self):
        self.indexer = _Indexer()

    def sparse_attn_predict(self, hidden, metadata):
        indexer = self.indexer
        topk_indices = indexer.forward_from_projected(metadata, hidden, None, is_generation=True)
        topk_indices_global, _ = transform_local_topk_and_prepare_pool_view(topk_indices, metadata)
        return topk_indices_global

    def forward(self, hidden, metadata):
        sparse_attn_indices = self.sparse_attn_predict(hidden, metadata)
        output = []
        thop_attention(sparse_attn_indices=sparse_attn_indices, output=output)
        return output[0]


@pytest.fixture
def dsa_fixture(monkeypatch):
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
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            tensor=tensor,
            int32="int32",
            cuda=SimpleNamespace(is_available=lambda: False),
            inference_mode=nullcontext,
        ),
    )
    return backend, page_table, events


def test_chain_reuses_one_prestaged_buffer_at_the_logical_topk_boundary(monkeypatch, dsa_fixture):
    backend, page_table, events = dsa_fixture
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


@pytest.mark.parametrize(
    ("drift", "reason"),
    [
        ("omits_prediction", "consume the fixed Top-K"),
        ("paged", "must be remapped from logical positions"),
        ("runtime_error", "untimed pre-pass failed: unrelated forward failure"),
    ],
)
def test_worker_classifies_callable_drift_during_prepass(
    monkeypatch, tmp_path, dsa_fixture, drift, reason
):
    backend, _, _ = dsa_fixture
    chain = production.chain
    original_forward = backend.forward

    def forward(*args):
        if drift == "runtime_error":
            raise RuntimeError("unrelated forward failure")
        if drift == "paged":
            output = original_forward(*args)
            backend.indexer._gen_rows_paged = True
            return output
        return None

    def chain_after_dispatch(handle, inputs):
        # Build sees the supported backend; only runtime dispatch changes the behavior.
        monkeypatch.setattr(backend, "forward", forward)
        return chain(handle, inputs)

    monkeypatch.setattr(production, "chain", chain_after_dispatch)
    monkeypatch.setattr(
        worker, "time_callable", lambda *a, **kw: pytest.fail("prepass did not stop timing")
    )
    adapter = AttentionFakedAdapter()
    run = make_run_spec(adapter.validate_row(_row()))
    ctx = RunContext(0, 1, None, None, 0, "inproc", str(tmp_path), {})
    result = worker.run_candidate(run, adapter, ctx, TimingConfig(mode="eager"))
    assert reason in result.skip_reason
    if drift == "runtime_error":
        assert result.status == result.instrumentation["autotune_status"] == "failed"
    else:
        assert result.status == result.instrumentation["autotune_status"] == "skipped"
        assert result.skip_reason.startswith("version_incompatible:CompositionMismatch:")


@pytest.mark.parametrize(
    ("old", "new", "error"),
    [
        ("", "", ""),
        (
            "topk_indices,\n            metadata,",
            "unrelated_indices,\n            metadata,",
            "remaps the predicted Top-K",
        ),
        (
            "return topk_indices_global",
            "topk_indices_global = unrelated_indices\n        return topk_indices_global",
            "remaps the predicted Top-K",
        ),
        (
            "topk_indices_global, _ =",
            "topk_indices.zero_()\n        topk_indices_global, _ =",
            "remaps the predicted Top-K",
        ),
        (
            "return topk_indices_global",
            "topk_indices_global.copy_(metadata.cached_pool_indices)\n"
            "        return topk_indices_global",
            "remaps the predicted Top-K",
        ),
        (
            "sparse_attn_indices=sparse_attn_indices,",
            "sparse_attn_indices=unrelated_indices,",
            "consumes the remapped Top-K",
        ),
        (
            "thop_attention(",
            "alias = sparse_attn_indices\n        alias[:] = unrelated_indices\n"
            "        thop_attention(",
            "consumes the remapped Top-K",
        ),
        (
            "thop_attention(",
            "return unrelated_indices\n        thop_attention(",
            "consumes the remapped Top-K",
        ),
    ],
)
def test_wheel_guard_checks_predictor_result_flows_to_sparse_mla(
    monkeypatch, production_source, old, new, error
):
    path = "tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/attention/dsa_attention.py"
    predict = production_source(path, "K31MLAAttention.sparse_attn_predict")
    forward = production_source(path, "K31MLAAttention.forward")
    if old:
        assert old in predict or old in forward
        predict, forward = predict.replace(old, new), forward.replace(old, new)
    monkeypatch.setattr(production, "composition_source", lambda fn, _: fn)
    if error:
        with pytest.raises(production.CompositionMismatch, match=error):
            faked._check_topk_flow(predict, forward)
    else:
        faked._check_topk_flow(predict, forward)


#: The measured wheel's generation forward after the conditional-prediction refactor: the
#: caller may supply ``sparse_attn_indices``, a gated verification path returns ``output`` early,
#: and ``thop_attention`` still consumes the predicted indices on the general TP1 target.
_NEW_FORWARD = """def forward(self, hidden, metadata, sparse_attn_indices=None):
    if sparse_attn_indices is None:
        sparse_attn_indices = self.sparse_attn_predict(hidden, metadata)
    output = []
    if self._verify_tensor_mla.try_run(sparse_attn_indices, output):
        return output
    thop_attention(sparse_attn_indices=sparse_attn_indices, output=output)
    return output
"""

_NEW_PREDICT = """def sparse_attn_predict(self, hidden, metadata):
    indexer = self.indexer
    topk_indices = indexer.forward_from_projected(metadata, hidden, None, is_generation=True)
    topk_indices_global, _ = transform_local_topk_and_prepare_pool_view(topk_indices, metadata)
    return topk_indices_global
"""


@pytest.mark.parametrize(
    ("old", "new", "error"),
    [
        ("", "", ""),
        (
            "sparse_attn_indices=sparse_attn_indices,",
            "sparse_attn_indices=unrelated_indices,",
            "consumes the remapped Top-K",
        ),
        (
            "thop_attention(",
            "alias = sparse_attn_indices\n    alias[:] = unrelated_indices\n    thop_attention(",
            "consumes the remapped Top-K",
        ),
        (
            "return output",
            "return unrelated_indices",
            "consumes the remapped Top-K",
        ),
    ],
)
def test_wheel_guard_accepts_conditional_generation_prediction(monkeypatch, old, new, error):
    """The guard accepts the conditional-prediction forward and still rejects its drifts."""
    predict, forward = _NEW_PREDICT, _NEW_FORWARD
    if old:
        assert old in forward
        forward = forward.replace(old, new)
    monkeypatch.setattr(production, "composition_source", lambda fn, _: fn)
    if error:
        with pytest.raises(production.CompositionMismatch, match=error):
            faked._check_topk_flow(predict, forward)
    else:
        faked._check_topk_flow(predict, forward)


def test_worker_skips_wheel_with_mutated_pool_indices(monkeypatch, tmp_path, dsa_fixture) -> None:
    backend, _, events = dsa_fixture

    def sparse_attn_predict(hidden, metadata):
        indexer = backend.indexer
        topk_indices = indexer.forward_from_projected(metadata, hidden, None, is_generation=True)
        topk_indices_global, _ = transform_local_topk_and_prepare_pool_view(topk_indices, metadata)
        topk_indices_global[:] = [7, 8]
        return topk_indices_global

    monkeypatch.setattr(backend, "sparse_attn_predict", sparse_attn_predict)
    monkeypatch.setattr(
        worker, "time_callable", lambda *a, **kw: pytest.fail("mutating wheel entered timing")
    )
    adapter = AttentionFakedAdapter()
    run = make_run_spec(adapter.validate_row(_row()))
    ctx = RunContext(0, 1, None, None, 0, "inproc", str(tmp_path), {})
    result = worker.run_candidate(run, adapter, ctx, TimingConfig(mode="eager"))
    assert result.status == "skipped"
    assert result.skip_reason.startswith("version_incompatible:CompositionMismatch:")
    assert "remaps the predicted Top-K" in result.skip_reason
    assert events == ["production build"]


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
    result = worker.run_candidate(run, adapter, ctx, TimingConfig(mode="eager"))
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
