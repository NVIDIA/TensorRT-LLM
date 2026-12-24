# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the control seams using the actual production Python methods."""

from __future__ import annotations

import ast
import csv
import inspect
import linecache
import sys
from contextlib import nullcontext
from pathlib import Path
from textwrap import dedent
from types import ModuleType, SimpleNamespace
from typing import Optional

import pytest
from moduleperf.adapters.base import InputPack, ModuleHandle
from moduleperf.adapters.registry import create_adapter_for_impl
from moduleperf.recipes.faked import (
    _paired_attention,
    _paired_moe,
    inkling2_attention,
    inkling2_moe,
    minimax_m3_attention,
)
from moduleperf.recipes.subgraph import CompositionMismatch

pytestmark = pytest.mark.cpu_only
torch = pytest.importorskip("torch")
_ROOT = Path(__file__).resolve().parents[4]
_CASES = Path(__file__).resolve().parents[1] / "cases"


def _production_class(path, name, methods, **bindings):
    """Load only the target methods, with CPU spies in place of the GPU ops."""
    source = _ROOT / Path(*path.split(".")).with_suffix(".py")
    tree = ast.parse(source.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)
    cls.bases, cls.keywords, cls.decorator_list = [], [], []
    cls.body = [
        node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in methods
    ]
    tree.body = [cls]
    exec(compile(tree, str(source), "exec"), bindings)
    return bindings[name]


def _rows(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


@pytest.mark.parametrize("recipe", [minimax_m3_attention, inkling2_attention, inkling2_moe])
def test_catalog_controls_recover_the_native_candidate_identity(recipe):
    module, name = recipe.RECIPE.module, recipe.RECIPE.name
    prod = recipe.production
    fake_rows = _rows(_CASES / "faked" / f"{name.replace('_faked', '')}.csv")
    anchors = {
        row["attention_window_size"] if module == "attention" else "": row
        for row in _rows(_CASES / f"smoke_{module}_module.csv")
        if row["recipe"] == prod.RECIPE.name
    }
    native = create_adapter_for_impl(module, "v2_module")
    faked = create_adapter_for_impl(module, "v2_faked")
    assert len(fake_rows) == 2 * len(anchors)
    for row in fake_rows:
        key = row.get("attention_window_size", "")
        anchor = anchors[key]
        assert None not in row
        varying = {
            "case_id",
            "priority_group",
            "impl",
            "recipe",
            "notes",
            "index_pattern",
            "kv_page_pattern",
            "routing_mode",
            "expert_pattern",
        }
        assert {k: v for k, v in row.items() if k not in varying} == {
            k: v for k, v in anchor.items() if k not in varying
        }
        (actual,) = faked.expand(faked.validate_row(row))
        (expected,) = native.expand(native.validate_row(anchor))
        paired = (
            _paired_moe.production_run(actual, prod)
            if module == "moe"
            else _paired_attention.production_run(actual, prod.RECIPE)
        )
        assert paired.candidate_id == expected.candidate_id
        assert paired.requested_config == expected.requested_config
        assert actual.case.timing == expected.case.timing
    assert recipe.RECIPE.stages == prod.RECIPE.stages
    assert recipe.RECIPE.weight_layout_source == prod.RECIPE.weight_layout_source
    assert recipe.RECIPE.weight_semantics == prod.RECIPE.weight_semantics
    assert not hasattr(recipe, "stages")
    if hasattr(prod, "STAGE_PROBES"):
        assert recipe.STAGE_PROBES is prod.STAGE_PROBES
    else:
        assert recipe.stage_probes is prod.stage_probes


@pytest.mark.parametrize(
    ("page_pattern", "reason"),
    [("balanced", "mutually exclusive"), ("", "index_pattern requires.*sparse attention")],
)
def test_inkling_dense_rows_reject_index_control(page_pattern: str, reason: str) -> None:
    row = _rows(_CASES / "faked" / "inkling2_attention.csv")[0]
    adapter = create_adapter_for_impl("attention", "v2_faked")
    with pytest.raises(ValueError, match=reason):
        adapter.validate_row({**row, "index_pattern": "hotspot", "kv_page_pattern": page_pattern})


def test_inkling_rejects_single_live_page_during_row_validation():
    row = _rows(_CASES / "faked" / "inkling2_attention.csv")[0]
    page_size = inkling2_attention.production.GEOMETRY["tokens_per_block"]
    adapter = create_adapter_for_impl("attention", "v2_faked")
    with pytest.raises(ValueError, match="at least two live KV pages"):
        adapter.validate_row({**row, "num_cached_tokens": str(page_size - 1)})
    adapter.validate_row({**row, "num_cached_tokens": str(page_size)})


def test_minimax_selected_blocks_go_through_the_actual_decode_remap(monkeypatch):
    recipe = minimax_m3_attention
    path = f"{recipe.production._TARGET}.modeling"
    batch, num_pages, page_size, topk_width = 8, 64, 128, 16
    calls = []
    table = torch.tensor(
        [
            [(i * (13 + 2 * req) + 53) % num_pages + num_pages * req for i in range(num_pages)]
            for req in range(batch)
        ],
        dtype=torch.int32,
    )
    validator = _production_class(
        f"{recipe.production._TARGET}.ops.attention.m3_sparse_decode",
        "M3SparseDecode",
        {"is_valid"},
        torch=torch,
        Optional=Optional,
        PAGE=page_size,
    )()

    def decode(q, k, v, ids, pages, seq_lens, **kwargs):
        validator.is_valid(q, k, v, ids, pages, seq_lens, **kwargs)
        assert ids.shape == (1, batch, topk_width) and ids.dtype == torch.int32
        assert ids.is_contiguous()
        assert pages.data_ptr() == table.data_ptr()
        assert not kwargs["identity_blocks"]
        assert ids[0, :, -1].tolist() == [num_pages - 1] * batch
        calls.append(pages.gather(1, ids[0].long()).tolist())

    def native_selector(*args, **kwargs):
        calls.append("native selector")
        return torch.arange(topk_width, dtype=torch.int32).repeat(batch, 1, 1)

    k, v = [torch.empty(batch * num_pages, 1, page_size, 64, dtype=torch.uint8) for _ in range(2)]
    scales = torch.empty(batch * num_pages, 2, 1, page_size, 8, dtype=torch.uint8)
    target_cls = _production_class(
        path,
        "DecodeTarget",
        {"_attention", "_attention_core", "_decode_sparse_core"},
        _index_score_kernel=SimpleNamespace(IndexScoreRunner=SimpleNamespace(kernel_cache={})),
        INDEX_SCORE=SimpleNamespace(path="scorer"),
        INDEX_SCORE_SPLIT_K=1,
        INDEX_SCORE_EARLY_MAX_REQUESTS=8,
        SELECT_EARLY_MAX_ROWS=8,
        get_env_enable_pdl=lambda: False,
        missed=lambda *args: None,
        _record=lambda *args: None,
        m3_index_score=lambda *args: calls.append("scorer"),
        long_select_blocks=native_selector,
        m3_sparse_decode=decode,
        msa_paged_kv=lambda *args: (k, v),
        _aligned_nvfp4_dequant_scales=lambda _, scales: scales,
    )
    config = SimpleNamespace(
        num_kv_heads=1, num_index_heads=1, sparse_index_dim=128, init_blocks=0, local_blocks=1
    )
    backend = SimpleNamespace(indexer=SimpleNamespace(config=config), m3_config=config)
    core = SimpleNamespace(
        attn={1: backend},
        heads=16,
        head_dim=128,
        sm_scale=lambda _: 1.0,
        kv_scales={1: (torch.ones(()), torch.ones(()))},
    )
    q = torch.empty(batch, 16 * 128, dtype=torch.float8_e4m3fn)
    idxq = torch.empty(batch, 128, dtype=torch.float8_e4m3fn)
    out = torch.empty_like(q, dtype=torch.bfloat16)
    step = {
        "num_seqs": batch,
        "num_tokens": batch,
        "msa_decode_span": SimpleNamespace(query_len=1),
        "msa_block_table": table,
        "msa_seq_lens_cuda": torch.full((batch,), num_pages * page_size, dtype=torch.int32),
        "msa_short_ok": False,
        "msa_idx_k_cache": lambda _: torch.empty(num_pages, 1),
        "msa_proxy_max_score_view": lambda *a: torch.empty(1, num_pages, batch),
        "msa_worst_case_max_k_tiles": num_pages,
        "msa_n_valid_blocks": torch.full((batch,), num_pages, dtype=torch.int32),
        "kv_cache_manager": SimpleNamespace(
            is_nvfp4_layer=lambda _: True, get_block_scale_buffers=lambda *_: scales
        ),
    }
    spans = {}
    adapter = create_adapter_for_impl("attention", "v2_faked")
    fixture = InputPack({"position_ids": torch.full((1, batch), num_pages * page_size - 1)}, {}, 42)
    monkeypatch.setattr(recipe.production, "make_inputs", lambda *args: fixture)
    for row in _rows(_CASES / "faked" / "minimax_m3_attention.csv"):
        (run,) = adapter.expand(adapter.validate_row(row))
        pattern = row["index_pattern"]
        target = target_cls()
        target.core = core
        recipe._check_boundary(target_cls)
        state = {
            "target": target,
            "step": step,
            "plan": {"batch": batch, "pages_per_request": num_pages},
            "fused_attn_args": lambda *args: None,
            "device": "cpu",
        }
        inputs = recipe.make_inputs(run, ModuleHandle(target, state, {}), SimpleNamespace())
        assert inputs.tensors is fixture.tensors and inputs.seed == fixture.seed
        selected = recipe.block_rows(table.tolist(), topk_width, pattern)
        assert len({tuple(ids) for ids in selected}) == batch
        target._decode_sparse_core(1, q, idxq, step, out)
        scorer, remapped = calls
        calls.clear()
        assert scorer == "scorer"
        assert remapped == [[row[i] for i in ids] for row, ids in zip(table.tolist(), selected)]
        spans[pattern] = [max(row) - min(row) for row in remapped]
    assert all(a > b for a, b in zip(spans["balanced"], spans["hotspot"]))
    assert target_cls._decode_sparse_core.__globals__["long_select_blocks"] is native_selector


@pytest.mark.parametrize("live_start", [0, 1], ids=["global", "sliding"])
def test_inkling_dense_remaps_append_and_reads_without_changing_logical_kv(live_start):
    recipe = inkling2_attention
    cache = torch.arange(96).reshape(12, 2, 1, 2, 2).to(torch.bfloat16)
    table = torch.tensor([[1, 2, 4, 6], [3, 5, 7, 9]], dtype=torch.int32)
    lengths = torch.tensor([8, 8], dtype=torch.int32)
    k, v = torch.full((2, 1, 2), 123), torch.full((2, 1, 2), 124)

    def append(k, v, pool, pages, bounds, lengths, token_request):
        final = pages[:, -1].long()
        pool[final, 0, :, -1] = k.to(pool.dtype)
        pool[final, 1, :, -1] = v.to(pool.dtype)

    def attend(q, pool, pages, bounds, lengths, *rest):
        return pool[pages[:, live_start:].long()]

    paged = _production_class(
        "tensorrt_llm._torch.modeling_v2.models.inkling2.ops.attention.inkling2_paged_attention",
        "Inkling2PagedAttention",
        {"__call__"},
        append_kv=append,
        attention=attend,
    )()
    cls = _production_class(recipe.production._MODELING, "Inkling2SmallCore", {"_attention"})
    recipe._check_boundary(cls, paged)

    def run(pool, pages):
        return paged(
            None, k, v, pool, pages, None, lengths, None, None, None, 0, None, None, None, 0, 1.0
        )

    expected = run(cache.clone(), table)
    spans = {}
    for pattern in ("balanced", "hotspot"):
        pool, pages = cache.clone(), table.clone()
        ptrs = pool.data_ptr(), pages.data_ptr()
        layout = recipe._place_pages(
            pool, pages, live_start=live_start, live_end=4, pattern=pattern
        )
        assert torch.equal(run(pool, pages), expected)
        assert torch.equal(pages[:, :live_start], table[:, :live_start])
        assert torch.equal(pool[table[:, :live_start].long()], cache[table[:, :live_start].long()])
        assert ptrs == (pool.data_ptr(), pages.data_ptr())
        assert not torch.equal(pages, table)
        spans[pattern] = sum(layout["page_span_per_request"])
    assert spans["balanced"] > spans["hotspot"]
    with pytest.raises(CompositionMismatch, match="aliased"):
        recipe._place_pages(
            cache, torch.zeros_like(table), live_start=live_start, live_end=4, pattern="balanced"
        )


def test_inkling_rejects_separate_append_and_read_page_tables(monkeypatch):
    paged_cls = _production_class(
        "tensorrt_llm._torch.modeling_v2.models.inkling2.ops.attention.inkling2_paged_attention",
        "Inkling2PagedAttention",
        {"__call__"},
    )
    core_cls = _production_class(
        inkling2_attention.production._MODELING, "Inkling2SmallCore", {"_attention"}
    )
    inkling2_attention._check_boundary(core_cls, paged_cls())
    source = dedent(inspect.getsource(paged_cls.__call__))
    source = source.replace(
        "    return attention(", "    page_table = page_table.roll(1, 0)\n    return attention("
    )
    filename = "<mutated Inkling2 KV reads>"
    monkeypatch.setitem(
        linecache.cache, filename, (len(source), None, source.splitlines(True), filename)
    )
    namespace = {}
    exec(compile(source, filename, "exec", dont_inherit=False), namespace)
    paged_cls.__call__ = namespace["__call__"]
    with pytest.raises(CompositionMismatch, match="same page table"):
        inkling2_attention._check_boundary(core_cls, paged_cls())


def test_inkling_forced_routes_preserve_per_rank_work_and_feed_native_experts(monkeypatch):
    recipe = inkling2_moe
    prod = recipe.production
    rows = _rows(_CASES / "faked" / "inkling2_moe.csv")
    adapter = create_adapter_for_impl("moe", "v2_faked")
    formats = SimpleNamespace(NVFP4="NVFP4")
    dims = SimpleNamespace(
        top_k=8,
        route_scale=8.0,
        num_experts=384,
        expert_formats=[formats.NVFP4],
        gate_softcap=4,
        up_softcap=25,
    )
    calls = []

    def router(*args):
        calls.append(("router",))
        return "native ids", "native weights"

    def experts(x, ids, weights, *args):
        calls.append(("experts", ids, weights))
        return "partial"

    def all_reduce(m):
        calls.append(("allreduce", m))
        return "reduced"

    modeling = ModuleType(prod._MODELING)
    modeling.inkling2_router = router
    modeling.inkling2_nvfp4_experts = experts
    modeling.Inkling2SmallCore = _production_class(
        prod._MODELING,
        "Inkling2SmallCore",
        {"_moe"},
        ExpertFormat=formats,
        inkling2_router=router,
        inkling2_nvfp4_experts=experts,
    )
    recipe._check_boundary(modeling)
    monkeypatch.setitem(sys.modules, prod._MODELING, modeling)
    monkeypatch.setattr(prod, "make_inputs", lambda *args: InputPack({"x": "activation"}, {}, 42))
    for row in rows:
        (run,) = adapter.expand(adapter.validate_row(row))
        core = modeling.Inkling2SmallCore()
        core.dims, core.shares = dims, SimpleNamespace(expert_offset=96)
        core._layers = [SimpleNamespace(**dict.fromkeys(prod.MOE_ENTRIES))]
        core._all_reduce, core._conv, core._fc2_scale = all_reduce, lambda m, *a: m, None
        md = SimpleNamespace(kv_cache_manager=prod._ConvStateHolder(0, "state"))
        handle = ModuleHandle(core, {"md": md, "step": None}, {"actual_config": {}})
        inputs = recipe.make_inputs(run, handle, SimpleNamespace(device="cpu", rank=1))
        ids, weights = inputs.tensors["expert_ids"], inputs.tensors["expert_weights"]
        assert ids.dtype == torch.int32 and ids.shape == (256, 8)
        assert weights.dtype == torch.float32 and weights.unique().tolist() == [1.0]
        assert (ids // 96).tolist() == [[0, 0, 1, 1, 2, 2, 3, 3]] * 256
        histogram = inputs.metadata["routing"]["expert_histogram"]
        assert len([n for n in histogram if n]) == (
            384 if row["expert_pattern"] == "balanced" else 8
        )
        if row["expert_pattern"] == "balanced":
            assert min(histogram) == 5 and max(histogram) == 6
        assert calls == []
        assert recipe.chain(handle, inputs)() == "reduced"
        assert calls == [("router",), ("experts", ids, weights), ("allreduce", "partial")]
        calls.clear()
        assert not hasattr(recipe, "stages")
        assert hasattr(recipe, "STAGE_PROBES") or hasattr(recipe, "stage_probes")
    assert modeling.Inkling2SmallCore._moe.__globals__["inkling2_router"] is router


@pytest.mark.parametrize(
    ("anchor", "insertion", "detail"),
    [
        pytest.param(
            "            topk = table.permute",
            "            table = _new_selector(max_score_kv)",
            "selected-path boundary changed",
            id="selector-overwritten",
        ),
        pytest.param(
            "        manager = step",
            "        topk = _new_selector(max_score_kv)",
            "selected-path boundary changed",
            id="decode-input-overwritten",
        ),
        pytest.param(
            "            table = long_select_blocks(",
            "            from .ops.long_select import long_select_blocks",
            "unmodified module-global callable",
            id="selector-locally-imported",
        ),
        pytest.param(
            "            table = long_select_blocks(",
            "            global long_select_blocks\n            long_select_blocks = _new_selector",
            "unmodified module-global callable",
            id="selector-globally-reassigned",
        ),
        pytest.param(
            "            table = long_select_blocks(",
            '            _record("long_select_blocks", num_tokens)',
            None,
            id="selector-name-as-label",
        ),
    ],
)
def test_minimax_present_boundary_checks_selection(
    monkeypatch: pytest.MonkeyPatch, anchor: str, insertion: str, detail: str | None
) -> None:
    recipe = minimax_m3_attention
    target = _production_class(
        f"{recipe.production._TARGET}.modeling",
        "DecodeTarget",
        {"_attention", "_attention_core", "_decode_sparse_core"},
        long_select_blocks=lambda *args, **kwargs: None,
    )
    recipe._check_boundary(target)
    method = target._decode_sparse_core
    original = inspect.getsource(method)
    assert original.count(anchor) == 1
    changed = dedent(original.replace(anchor, f"{insertion}\n{anchor}"))
    filename = "<changed_minimax_decode_core>"
    monkeypatch.setitem(
        linecache.cache, filename, (len(changed), None, changed.splitlines(keepends=True), filename)
    )
    namespace = dict(method.__globals__)
    exec(compile(changed, filename, "exec"), namespace)
    target._decode_sparse_core = namespace["_decode_sparse_core"]
    if detail is None:
        recipe._check_boundary(target)
    else:
        with pytest.raises(CompositionMismatch, match=detail):
            recipe._check_boundary(target)


def test_boundary_drift_does_not_silently_run_uncontrolled():
    with pytest.raises(CompositionMismatch, match="dense KV page boundary changed"):
        inkling2_attention._check_boundary(SimpleNamespace, nullcontext)
    with pytest.raises(CompositionMismatch, match="selected-path boundary changed"):
        minimax_m3_attention._check_boundary(SimpleNamespace())
    with pytest.raises(RuntimeError, match="version_incompatible:CompositionMismatch"):
        inkling2_moe._check_boundary(ModuleType("old_inkling"))
