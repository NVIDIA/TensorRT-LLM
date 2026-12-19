# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify the paired fixture identities and injection seams without CUDA or a TRT-LLM wheel."""

from __future__ import annotations
import __future__

import ast
import inspect
import linecache
import sys
from collections import namedtuple
from collections.abc import Sequence
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from textwrap import dedent
from types import FunctionType, MethodType, ModuleType, SimpleNamespace
from typing import Any

import pytest
from moduleperf.adapters.attention_faked import AttentionFakedAdapter
from moduleperf.adapters.attention_module import AttentionModuleAdapter
from moduleperf.adapters.base import InputPack, ModuleAdapterSkip, ModuleHandle
from moduleperf.adapters.moe_faked import MoeV2FakedAdapter
from moduleperf.adapters.moe_module import MoeV2ModuleAdapter
from moduleperf.recipes.faked import _paired_attention, _paired_moe
from moduleperf.recipes.faked import deepseek_v41_attention as csa
from moduleperf.recipes.faked import kimi_k31_helix8_attention as dsa
from moduleperf.recipes.faked import kimi_k31_helix8_moe as moe
from moduleperf.specs import load_case_rows, make_run_spec

pytestmark = pytest.mark.cpu_only
_CASES = Path(__file__).resolve().parents[1] / "cases"
_MODELS = Path(__file__).resolve().parents[4] / "tensorrt_llm/_torch/modeling_v2/models"
_DEEPSEEK = _MODELS / "deepseek_v41/flash_nvfp4__sm_103__dep/attention.py"
_HELIX = _MODELS / "kimi_k31/kimi_k31_pro_nvfp4__sm_107__helix8/modeling.py"


def _rows(path: str, recipe: str) -> list[dict[str, str]]:
    _, rows = load_case_rows(_CASES / path)
    return [dict(item.row) for item in rows if item.row["recipe"] == recipe]


def _load_functions(path: Path, nodes: Sequence[ast.stmt]) -> SimpleNamespace:
    # Execute only the declarations. The production file's GPU imports and initializers do not run.
    scope = {"__name__": "production_seam_fixture"}
    exec(
        compile(
            ast.Module(body=list(nodes), type_ignores=[]),
            str(path),
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        scope,
    )
    return SimpleNamespace(**scope)


def _methods(path: Path, cls: str, *names: str) -> list[ast.FunctionDef]:
    body = ast.parse(path.read_text()).body
    if cls:
        body = next(
            node.body for node in body if isinstance(node, ast.ClassDef) and node.name == cls
        )
    return [node for node in body if isinstance(node, ast.FunctionDef) and node.name in names]


def _mutate(fn: FunctionType, old: str, new: str, monkeypatch: pytest.MonkeyPatch) -> FunctionType:
    source = dedent(inspect.getsource(fn))
    assert source.count(old) == 1
    source = source.replace(old, new)
    path = f"<mutated {fn.__name__}>"
    monkeypatch.setitem(linecache.cache, path, (len(source), None, source.splitlines(True), path))
    scope = dict(fn.__globals__)
    exec(compile(source, path, "exec", flags=__future__.annotations.compiler_flag), scope)
    return scope[fn.__name__]


def _unexpected(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("unexpected production branch")


def _noop(*_args: Any, **_kwargs: Any) -> None:
    pass


@pytest.mark.parametrize(
    ("recipe", "family", "path", "batch", "topk", "page_rows", "page_counts"),
    [
        (csa, "deepseek_v41", "smoke_attention_module.csv", 32, 512, 64, (64, 8)),
        (dsa, "kimi_k31_helix8", "production/kimi_k31_helix8_attention.csv", 8, 256, 64, (16, 4)),
    ],
)
def test_attention_anchor_and_locality(
    recipe: Any,
    family: str,
    path: str,
    batch: int,
    topk: int,
    page_rows: int,
    page_counts: tuple[int, int],
) -> None:
    [native] = _rows(path, recipe.production.RECIPE.name)
    native_run = make_run_spec(AttentionModuleAdapter().validate_row(native))
    faked_rows = _rows(f"faked/{family}_attention.csv", recipe.RECIPE.name)
    assert [row["index_pattern"] for row in faked_rows] == ["balanced", "hotspot"]
    for row, touched in zip(faked_rows, page_counts):
        case = AttentionFakedAdapter().validate_row(row)
        run = make_run_spec(case)
        paired = _paired_attention.production_run(run, recipe.production.RECIPE)
        assert (
            paired.candidate_id == native_run.candidate_id
        )  # both fixture seed functions use this ID
        assert paired.requested_config == native_run.requested_config
        assert paired.case.timing == native_run.case.timing
        pattern = row["index_pattern"]
        if recipe is csa:
            rows = recipe.compressed_index_rows(batch, 8191, topk, pattern)
            assert max(max(row) for row in rows) < 8191 // 2
        else:
            plan = recipe.production.step_plan(case)
            rows, kept = recipe.local_index_rows(plan, pattern)
            assert kept * recipe.production.HELIX_CP == 2048
            for rank in range(recipe.production.HELIX_CP):
                rank_plan = recipe.production.step_plan(case, rank)
                for local in rows:
                    assert len(local) == 2048 and set(local[kept:]) == {-1}
                    # A local page only maps to positions owned by this CP rank, before the new token.
                    assert max(local) < rank_plan["local_cached_tokens"]
                    for pos in local[:kept]:
                        block, off = divmod(pos, page_rows)
                        assert (block * 8 + rank) * page_rows + off < 8191
        assert len(rows) == batch
        for indices in rows:
            valid = [i for i in indices if i >= 0]
            assert len(set(valid)) == len(valid) == topk
            assert len({i // page_rows for i in valid}) == touched


@pytest.fixture
def csa_model() -> SimpleNamespace:
    loaded = _load_functions(
        _DEEPSEEK, _methods(_DEEPSEEK, "_Attention", "forward", "_forward_fused", "_index_topk")
    )
    loaded._forward_fused.__globals__["_DIRECT_MAX_ROWS"] = 16
    loaded.is_owner = loaded.is_index_source = True
    loaded.ratio = 2
    loaded.is_cand_source = loaded.uses_cands = False
    return loaded


def test_csa_rejects_paged_b32_dispatch_bypass(
    csa_model: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    csa.check_injection_boundary(csa_model)
    csa_model.forward = _mutate(
        csa_model.forward,
        "    n = x.shape[0]",
        "    if ctx.paged and x.shape[0] == 32:\n"
        "        return self._forward_paged(x, ctx, x_mxfp8)\n"
        "    n = x.shape[0]",
        monkeypatch,
    )
    with pytest.raises(csa.CompositionMismatch, match="changed paged forward"):
        csa.check_injection_boundary(csa_model)


@pytest.mark.parametrize("overwrite", ["topk = native_topk", "topk.copy_(native_topk)"])
def test_csa_rejects_topk_overwrite(
    csa_model: SimpleNamespace, overwrite: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    csa.check_injection_boundary(csa_model)
    csa_model._forward_fused = _mutate(
        csa_model._forward_fused,
        "    if plan is not None:  # (no TP reduction",
        f"    {overwrite}\n    if plan is not None:  # (no TP reduction",
        monkeypatch,
    )
    with pytest.raises(csa.CompositionMismatch, match="published Top-K"):
        csa.check_injection_boundary(csa_model)


def test_csa_native_indexer_and_stage_restore() -> None:
    torch = pytest.importorskip("torch")

    calls = []
    fixed = torch.zeros((32, 512), dtype=torch.int32)
    ctx = SimpleNamespace(paged=True, topk=None)

    def native(step: Any, *_args: Any) -> None:
        calls.append(step)
        step.topk = torch.ones_like(fixed)

    select = csa._controlled_topk(native, fixed)
    for _ in range(2):
        select(ctx, None, None, None)
        assert ctx.topk is fixed
    assert calls == [ctx, ctx]

    # Production stage isolation must restore the faked per-instance override, even on failure.
    attn = SimpleNamespace(_index_topk=select)
    with pytest.raises(ValueError), csa.production._use_indexer(attn, native):
        assert attn._index_topk is native
        raise ValueError("stage failure")
    assert attn._index_topk is select


def test_csa_b32_passes_fixed_rows_and_page_table_to_sparse_decode(
    csa_model: SimpleNamespace,
) -> None:
    torch = pytest.importorskip("torch")
    ops = _MODELS / "deepseek_v41/ops/attention"
    sparse_path = ops / "csa2_sparse_decode.py"
    sparse = _load_functions(
        sparse_path,
        [
            *_methods(sparse_path, "Csa2SparseDecode", "__call__"),
            *_methods(sparse_path, "", "_pad_topk"),
        ],
    ).__call__
    mapping = ops / "csa2_rows_io.py"
    row_addr = _load_functions(mapping, _methods(mapping, "Csa2RowAddr", "__call__")).__call__
    row_addr.__globals__["torch"] = torch
    req, table = _reversed_pages(torch, 32, 64)
    req = req.long()
    fixed = torch.tensor(csa.compressed_index_rows(32, 8191, 512, "balanced"), dtype=torch.int32)
    pos = torch.full((32,), 8191, dtype=torch.int32)
    calls = []

    def store(*_args: Any) -> object:
        calls.append("store")
        return object()

    def index(ctx: Any, *_args: Any) -> None:
        calls.append("native indexer")
        ctx.topk = torch.zeros_like(fixed)

    def kernel(
        _q: Any,
        _swa: Any,
        _swa_idx: Any,
        _pool: Any,
        logical: Any,
        actual_table: Any,
        request: Any,
        visible: Any,
        rpp: int,
        max_positions: int,
        *_args: Any,
    ) -> None:
        calls.append("paged sparse decode")
        assert logical is fixed and actual_table is table and request is req
        assert (rpp, max_positions) == (64, 4096) and (visible == 4096).all()
        physical = row_addr(None, actual_table, request[:, None], logical, rpp)
        expected = (req[:, None] * 64 + (63 - fixed // 64)) * 64 + fixed % 64
        assert torch.equal(physical, expected)

    sparse.__globals__.update(
        torch=SimpleNamespace(
            **{
                **vars(torch),
                "ops": SimpleNamespace(trtllm=SimpleNamespace(csa2_sparse_decode=kernel)),
            }
        ),
        HEADS=64,
        HEAD_DIM=512,
        SWA_ROW=528,
        MAIN_ROW=288,
        _O_GROUPS=8,
    )
    model = csa_model
    model._forward_fused.__globals__.update(
        torch=torch,
        contextlib=SimpleNamespace(nullcontext=nullcontext),
        SWA="swa",
        GLOBAL="global",
        INDEX="index",
        _QUERY_ROPE_GEMM_MIN_ROWS=1024,
        _FP8_QUERY_MIN_ROWS=32,
        _LATE_QUERY_MAX_ROWS=256,
        SMALL_M_ROWS=16,
        csa2_stock_rope_table=lambda rope: rope,
        csa2_store_rows=store,
        csa2_mxfp8_linear=lambda x, w, *_a, **_kw: (x, x) if w == "joint" else torch.empty(32, 1),
        flashinfer_mxfp8_decode_graph_capture_active=lambda: True,
        csa2_query_gemm_fp8=lambda *_args, **_kwargs: (torch.empty(32, 64 * 512),),
        _owner_plan=_noop,
        _note=lambda _layer, _ctx, route, _mode: calls.append(route),
        _swa_plan=lambda *_args: (
            [torch.empty(32, 128, dtype=torch.int64)],
            [None],
            [torch.full((32,), 4096)],
        ),
        _pool=lambda _ctx, _layer, kind: torch.empty(
            528 if kind == "swa" else 288, dtype=torch.uint8
        ),
        _table=lambda _ctx, _layer, kind: table if kind == "global" else None,
        _sparse_workspace=_noop,
        csa2_sparse_decode=partial(sparse, None),
        csa2_gen_fmha_decode=_unexpected,
        csa2_direct_decode=_unexpected,
        csa2_o_projection=lambda *_a, **_kw: fixed,
    )
    model.__dict__.update(
        layer=0,
        owner=0,
        sources=(0,),
        ratios=(2,),
        side_stream=None,
        window=128,
        hl=64,
        hd=512,
        rd=64,
        gl=8,
        direct_decode=True,
        stage_group=None,
        index_hd=1,
        index_heads=1,
        alpha=1,
        q_rank=1,
        eps=1e-6,
        w_qkv="joint",
        w_qkv_s=None,
        wq_b=None,
        q_norm=None,
        kv_norm=None,
        i_wq_b=None,
        i_wq_b_s=None,
        i_knorm=None,
        sw={"qkv": 1, "q_b": 1, "i_q_b": 1, "o_b": 1},
        scale=1,
        attn_sink=torch.zeros(64),
        o_a_w=None,
        o_a_sf=None,
        o_a_mx=None,
        wo_b=None,
        _compress=lambda *_args: (None,) * 4,
    )
    model._forward_fused = MethodType(model._forward_fused, model)
    model._index_topk = csa._controlled_topk(index, fixed)
    rope = torch.empty(64)
    ctx = SimpleNamespace(
        paged=True, nctx=0, published=False, pos=pos, rid=req, floor=None, rope=[rope, rope]
    )
    assert model.forward(model, torch.empty(32, 1), ctx) is fixed
    assert calls == ["store", "native indexer", "sparse_decode", "paged sparse decode"]


@pytest.fixture
def helix_attention_model() -> SimpleNamespace:
    loaded = _load_functions(
        _HELIX,
        _methods(_HELIX, "", "mla_generate", "_mla_generation", "_idx_decode", "_idx_remap"),
    )
    loaded._IDX_TOPK = 2048
    loaded._IDX_REMAP_TRITON_ROWS = 256
    return loaded


@pytest.mark.parametrize(
    ("name", "old", "new", "message"),
    [
        (
            "_idx_remap",
            "    scale, layer_offset",
            "    topk = st.dsa.topk_out\n    scale, layer_offset",
            "_idx_remap",
        ),
        (
            "_mla_generation",
            "sparse_attn_indices=indices",
            "sparse_attn_indices=d.topk_out",
            "through the page table",
        ),
    ],
)
def test_helix_rejects_topk_bypass(
    helix_attention_model: SimpleNamespace,
    name: str,
    old: str,
    new: str,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dsa.check_injection_boundary(helix_attention_model)
    changed = _mutate(getattr(helix_attention_model, name), old, new, monkeypatch)
    setattr(helix_attention_model, name, changed)
    with pytest.raises(dsa.CompositionMismatch, match=message):
        dsa.check_injection_boundary(helix_attention_model)


def _reversed_pages(torch: Any, batch: int, pages: int) -> tuple[Any, Any]:
    req = torch.arange(batch - 1, -1, -1, dtype=torch.int32)
    table = torch.arange(batch * pages, dtype=torch.int32).reshape(batch, pages).flip(1)
    return req, table


def test_helix_graph_remaps_fixed_rows_for_native_mla(
    helix_attention_model: SimpleNamespace,
) -> None:
    torch = pytest.importorskip("torch")
    model = helix_attention_model
    refs = _MODELS / "kimi_k31/ops/attention/convert_req_index_to_global.py"
    remap = _load_functions(refs, _methods(refs, "ConvertReqIndexToGlobal", "reference")).reference
    remap.__globals__["torch"] = torch
    req, table = _reversed_pages(torch, 8, 16)
    native_topk = torch.full((8, 2048), -1, dtype=torch.int32)
    counts = torch.empty(8, dtype=torch.int32)
    ds = namedtuple(
        "Dsa",
        "tokens_per_block skip_gen ks_next_n counts_out sparse_gen req_idx_gen block_table_gen",
    )
    step = namedtuple("Step", "dsa cuda_graph")(
        ds(64, False, 1, counts, {"sequence_length": counts}, req, table), True
    )
    rt = SimpleNamespace(
        ks_ws=object(),
        events={0: (SimpleNamespace(record=_noop, wait=_noop),) * 2},
        fork_stream=object(),
        mla_rope=object(),
        cp_mapping=object(),
        dsa_pools=SimpleNamespace(pool_params=[(3, 1)], local=[0], rope_positions=8192),
    )
    calls = []
    rows, kept = dsa.local_index_rows({"batch": 8, "cached_tokens": 8191}, "hotspot")
    fixed = torch.tensor(rows, dtype=torch.int32)

    def native_decode(_i: int, _q: Any, _w: Any, st: Any, _rt: Any) -> tuple[Any, Any]:
        calls.append("native CP merge")
        assert st.dsa.counts_out is counts
        counts.fill_(1)
        return native_topk, torch.ones(8, dtype=torch.bool)

    def attend(*, sparse_attn_indices: Any, sequence_length: Any, **_kwargs: Any) -> Any:
        calls.append("sparse MLA")
        assert sequence_length.tolist() == [kept] * 8
        page = table[req.long()[:, None], (fixed[:, :kept] // 64).long()]
        expected = page * 192 + 64 + fixed[:, :kept] % 64
        assert torch.equal(sparse_attn_indices[:, :kept], expected)
        assert (sparse_attn_indices[:, kept:] == -1).all()
        return torch.empty(8, 1)

    def combine(*args: Any) -> Any:
        calls.append("native CP combine")
        assert args[2] is rt.cp_mapping and not args[-1].any()
        return args[0]

    model._idx_decode = native_decode
    model._mla_helix_mask = _unexpected
    model._mla_generation.__globals__.update(
        torch=SimpleNamespace(
            **{
                **vars(torch),
                "cuda": SimpleNamespace(
                    current_stream=object,
                    stream=lambda _: nullcontext(),
                    is_current_stream_capturing=lambda: True,
                ),
            }
        ),
        _EV_ATTN=0,
        _IDX_TOPK=2048,
        _IDX_REMAP_TRITON_ROWS=256,
        _MLA_PAD_HEADS=1,
        _MLA_KV_LORA=1,
        _MLA_HEADS=1,
        _MLA_V=1,
        _MLA_GENERATION=1,
        _MLA_ATTN_PAD128={},
        _MLA_GATE_FORK_LINE="gate",
        logger=SimpleNamespace(info_once=_noop),
        rubin_dsa_topk_remap=_unexpected,
        convert_req_index_to_global=partial(remap, None),
        _mla_query=lambda _L, _i, q, *_args: (q, q),
        rubin_linear=_noop,
        thop_attention=attend,
        _mla_window=lambda *_: 8192,
        _mla_expand=_noop,
        rubin_dflash2_helix_combine=combine,
    )
    handle = ModuleHandle(model, {"device": "cpu", "st": step, "rt": rt}, {})
    controlled = dsa._control_step(handle, rows, kept)
    q = torch.empty(8, 1)
    controlled.module._mla_generation(
        SimpleNamespace(g=object(), v_b_t=object()),
        0,
        q,
        q,
        None,
        None,
        None,
        (None,) * 6,
        controlled.state["st"],
        rt,
    )
    assert calls == ["native CP merge", "sparse MLA", "native CP combine"]
    assert counts.tolist() == [1] * 8 and (native_topk == -1).all()
    assert handle.module._mla_generation is model._mla_generation


def test_helix_moe_anchors_and_expert_histograms() -> None:
    natives = _rows("production/kimi_k31_helix8_moe.csv", moe.production.RECIPE.name)
    anchors = {
        row["cuda_graph"]: next(
            iter(MoeV2ModuleAdapter().expand(MoeV2ModuleAdapter().validate_row(row)))
        )
        for row in natives
    }
    seen = set()
    for row in _rows("faked/kimi_k31_helix8_moe.csv", moe.RECIPE.name):
        adapter = MoeV2FakedAdapter()
        case = adapter.validate_row(row)
        run = next(iter(adapter.expand(case)))
        paired = _paired_moe.production_run(run, moe.production)
        anchor = anchors[row["cuda_graph"]]
        assert paired.candidate_id == anchor.candidate_id
        assert paired.requested_config == anchor.requested_config
        assert paired.case.timing == anchor.case.timing
        ids, routing = moe.materialize_routing(case)
        assert len(ids) == 64
        for experts in ids:
            assert len(set(experts)) == 16
            assert [sum(eid // 224 == dst for eid in experts) for dst in range(4)] == [4] * 4
        for hist in routing["expert_histogram"]:
            assert sum(hist) == 256
            assert set(hist) == ({1, 2} if row["expert_pattern"] == "balanced" else {0, 64})
        seen.add((row["cuda_graph"], row["expert_pattern"]))
    assert seen == {
        (graph, pattern) for graph in ("false", "true") for pattern in ("balanced", "hotspot")
    }


def test_helix_routes_distinguish_absent_module_from_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    moeadapter = MoeV2FakedAdapter()
    [row, *_] = _rows("faked/kimi_k31_helix8_moe.csv", moe.RECIPE.name)
    moe_run = next(iter(moeadapter.expand(moeadapter.validate_row(row))))
    attnadapter = AttentionFakedAdapter()
    [row, *_] = _rows("faked/kimi_k31_helix8_attention.csv", dsa.RECIPE.name)
    attn_run = make_run_spec(attnadapter.validate_row(row))
    ctx = SimpleNamespace(world_size=8)
    real_import = dsa.importlib.import_module
    target = moe.production._MODELING

    def missing(path: str) -> Any:
        if path == target:
            raise ModuleNotFoundError(name=path)
        return real_import(path)

    monkeypatch.setattr(dsa.importlib, "import_module", missing)
    for adapter, run in [(moeadapter, moe_run), (attnadapter, attn_run)]:
        with pytest.raises(ModuleAdapterSkip, match="version_incompatible:ModuleNotFoundError"):
            adapter.build(run, ctx)

    def drifted(path: str) -> Any:
        return SimpleNamespace() if path == target else real_import(path)

    monkeypatch.setattr(dsa.importlib, "import_module", drifted)
    with pytest.raises(ModuleAdapterSkip, match="version_incompatible:CompositionMismatch"):
        attnadapter.build(attn_run, ctx)
    with pytest.raises(RuntimeError, match="version_incompatible:CompositionMismatch"):
        moeadapter.build(moe_run, ctx)


@pytest.mark.parametrize(
    "refresh", [None, 0, lambda _required: None], ids=["absent", "not_callable", "wrong_signature"]
)
def test_helix_attention_adapter_reports_metadata_refresh_drift(
    helix_attention_model: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, refresh: Any
) -> None:
    adapter = AttentionFakedAdapter()
    [row, *_] = _rows("faked/kimi_k31_helix8_attention.csv", dsa.RECIPE.name)
    run = make_run_spec(adapter.validate_row(row))
    ctx = SimpleNamespace(world_size=8, rank=0)
    target = f"{dsa.production._TARGET}.modeling"
    real_import = dsa.importlib.import_module

    def import_target(path: str) -> Any:
        return helix_attention_model if path == target else real_import(path)

    metadata = SimpleNamespace(update_helix_param=_noop, prepare=_noop)
    if refresh is not None:
        metadata.on_update_kv_lens = refresh

    def prepare_fixture(anchor: Any, context: Any) -> ModuleHandle:
        dsa.production._prepare_decode_metadata(
            metadata, dsa.production.step_plan(anchor.case, context.rank)
        )
        raise AssertionError("metadata refresh drift was not detected")

    monkeypatch.setattr(dsa.importlib, "import_module", import_target)
    monkeypatch.setattr(dsa.production, "check_composition", _noop)
    monkeypatch.setattr(dsa.production, "build", prepare_fixture)

    with pytest.raises(
        ModuleAdapterSkip, match=r"version_incompatible:CompositionMismatch:.*on_update_kv_lens"
    ) as error:
        adapter.build(run, ctx)
    assert isinstance(error.value.__cause__, dsa.CompositionMismatch)


@pytest.fixture
def helix_moe_model() -> SimpleNamespace:
    names = {
        "latent_moe",
        "_moe_tp_gen",
        "_moe_tp_gen_streams",
        "_moe_route",
        "_moe_sort",
        "_moe_fc12",
    }
    loaded = _load_functions(_HELIX, _methods(_HELIX, "", *names))
    loaded._MOE_NUM_EXPERTS = 896
    loaded._MOE_TOP_K = 16
    loaded._MOE_SCALE = 1.0
    loaded._MOE_ROUTE_BANDS = "helix8"
    loaded._MOE_ROUTE_TAIL_MAX_M = 256
    loaded._MOE_TILE = 128
    loaded._MOE_ALLTOALL = False
    return loaded


def test_helix_moe_seam_from_target(helix_moe_model: SimpleNamespace) -> None:
    loaded = helix_moe_model
    moe.check_injection_boundary(loaded)
    loaded._moe_tp_gen_streams = loaded._moe_tp_gen
    with pytest.raises(RuntimeError, match=r"CompositionMismatch.*_moe_tp_gen_streams"):
        moe.check_injection_boundary(loaded)


def test_helix_moe_rejects_t64_fallback(
    helix_moe_model: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = helix_moe_model
    route = model._moe_route
    tables = tuple(object() for _ in range(6))
    route.__globals__.update(
        {name: value for name, value in vars(model).items() if name.startswith("_MOE_")}
    )
    route.__globals__.update(
        _MOE_GROUPS=1,
        rubin_route_tail=lambda *_args, **_kw: ("fused_ids", "fused_weights", *tables),
        noaux_tc_op=lambda *_args: ("fallback_weights", "fallback_ids"),
    )
    layer = SimpleNamespace(
        router_bias=None, expert_offset=224, fc1_w=SimpleNamespace(shape=(224,))
    )
    logits = SimpleNamespace(shape=(64, 896))
    assert route(layer, logits) == ("fused_ids", "fused_weights", tables)
    model._moe_route = _mutate(
        route, "1 <= rows <= _MOE_ROUTE_TAIL_MAX_M", "1 <= rows < 64", monkeypatch
    )
    assert model._moe_route(layer, logits) == ("fallback_ids", "fallback_weights", None)
    with pytest.raises(
        RuntimeError, match=r"CompositionMismatch.*_moe_route T64 fused-tail predicate"
    ):
        moe.check_injection_boundary(model)


@pytest.fixture
def sort_reference(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    torch = pytest.importorskip("torch")
    common = _MODELS / "kimi_k31/ops/moe/_rubin_moe_common.py"
    # Load the real reference but not its GPU-only package imports.
    constants = [
        node
        for node in ast.parse(common.read_text()).body
        if isinstance(node, ast.Assign)
        and any(ast.unparse(target) in {"TOP_K", "TILE"} for target in node.targets)
    ]
    reference = _load_functions(
        common, [*constants, *_methods(common, "", "token_ordered_sort", "sort_buffer_sizes")]
    )
    reference.token_ordered_sort.__globals__["torch"] = torch
    module = ModuleType("tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.moe._rubin_moe_common")
    module.token_ordered_sort = reference.token_ordered_sort
    module.sort_buffer_sizes = reference.sort_buffer_sizes
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


@pytest.mark.parametrize(
    ("pattern", "drift", "mismatch"),
    [
        pytest.param("balanced", "", "", id="balanced"),
        pytest.param("hotspot", "", "", id="hotspot"),
        pytest.param("hotspot", "signature", "positional argument", id="signature"),
        pytest.param("hotspot", "length", "expected six", id="length"),
        pytest.param("hotspot", "shape", "table 0", id="shape"),
        pytest.param("hotspot", "dtype", "table 0", id="dtype"),
        pytest.param("hotspot", "device", "table 0", id="device"),
        pytest.param("hotspot", "stride", "table 0", id="stride"),
        pytest.param("hotspot", "swapped_counts", "512 tiles, 4 padded rows", id="swapped-counts"),
        pytest.param("hotspot", "padded", "4 tiles, 513 padded rows", id="bad-padding"),
        pytest.param("hotspot", "swapped_owners", "owners or row limits", id="swapped-owners"),
        pytest.param("hotspot", "past_end", "outside the expanded route range", id="p2e-past-end"),
        pytest.param("hotspot", "negative", "outside the expanded route range", id="p2e-negative"),
        pytest.param("hotspot", "wrong_owner", "tile owner and expert offset", id="wrong-owner"),
        pytest.param("hotspot", "duplicate", "maps are not inverses", id="duplicate-live-route"),
        pytest.param("hotspot", "wrong_inverse", "maps are not inverses", id="wrong-inverse"),
        pytest.param(
            "hotspot", "missing", "do not cover the local expert window", id="missing-route"
        ),
        pytest.param("hotspot", "nonlocal", "must not map nonlocal routes", id="nonlocal-e2p"),
        pytest.param("balanced", "capacity", r"table 0.*\(230,\)", id="coherent-wrong-capacity"),
    ],
)
def test_helix_moe_stages_token_ordered_fc12_tables(
    pattern: str,
    drift: str,
    mismatch: str,
    sort_reference: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    adapter = MoeV2FakedAdapter()
    row = next(
        row
        for row in _rows("faked/kimi_k31_helix8_moe.csv", moe.RECIPE.name)
        if row["expert_pattern"] == pattern and row["cuda_graph"] == "true"
    )
    run = next(iter(adapter.expand(adapter.validate_row(row))))
    # Use a nonzero offset and a production CPU activation fixture.
    ctx = SimpleNamespace(rank=4, random_seed=17, device="cpu")
    offset, local = 448, 224
    model = SimpleNamespace(_MOE_TILE=128, _moe_sort=_unexpected)
    handle = ModuleHandle(
        model, {"local_expert_offset": offset, "local_num_experts": local}, {"actual_config": {}}
    )
    if drift:
        reference = sort_reference.token_ordered_sort

        def stale_tables(ids: Any, offset: int, local: int, tile: int) -> Any:
            owners, limits, e2p, p2e, padded, active = reference(ids, offset, local, tile)
            if drift == "length":
                return owners, limits, e2p, p2e, padded
            if drift == "swapped_counts":
                return owners, limits, e2p, p2e, active, padded
            if drift == "padded":
                return owners, limits, e2p, p2e, padded + 1, active
            if drift == "swapped_owners":
                return limits, owners, e2p, p2e, padded, active
            if drift == "past_end":
                p2e[0] = ids.numel()
            elif drift == "negative":
                p2e[0] = -1
            elif drift == "wrong_owner":
                owners[0] = owners[1]
            elif drift == "duplicate":
                p2e[1] = p2e[0]
            elif drift == "wrong_inverse":
                e2p.flatten()[p2e[0].item()] = 1
            elif drift == "missing":
                limits[0] -= 1
            elif drift == "nonlocal":
                e2p[0, 0] = 0  # Slot zero belongs to EP window 0, not this rank's window 2.
            else:
                owners = {
                    "shape": lambda: owners[:-1],
                    "dtype": owners.long,
                    "device": lambda: owners.to("meta"),
                    "stride": lambda: owners.repeat_interleave(2)[::2],
                }[drift]()
            return owners, limits, e2p, p2e, padded, active

        if drift == "signature":
            sort_reference.token_ordered_sort = lambda ids, offset, local: reference(
                ids, offset, local
            )
        elif drift == "capacity":

            def oversized(_rows: int, _local: int, tile: int) -> tuple[int, int]:
                return 512, 512 * tile

            # The same changed sizing helper is visible to the reference and its caller.
            monkeypatch.setattr(sort_reference, "sort_buffer_sizes", oversized)
            monkeypatch.setitem(reference.__globals__, "sort_buffer_sizes", oversized)
        else:
            sort_reference.token_ordered_sort = stale_tables
        with pytest.raises(RuntimeError, match=f"CompositionMismatch.*{mismatch}"):
            moe.make_inputs(run, handle, ctx)
        return

    inputs = moe.make_inputs(run, handle, ctx)
    native = moe.production.make_inputs(
        _paired_moe.production_run(run, moe.production), handle, ctx
    )
    assert inputs.seed == native.seed
    assert torch.equal(inputs.tensors["hidden_states"], native.tensors["hidden_states"])
    ids, weights = inputs.tensors["expert_ids"], inputs.tensors["expert_weights"]
    assert ids.shape == weights.shape == (64, 16)
    assert ids.dtype == torch.int32 and weights.dtype == torch.float32
    assert torch.equal(weights.sum(dim=1), torch.ones(64))
    tables = inputs.tensors["expert_tables"]
    assert tuple(t.shape for t in tables) == ((230,), (230,), (64, 16), (29440,), (1,), (1,))
    assert all(t.is_contiguous() and t.dtype == torch.int32 for t in tables)
    owners, limits, e2p, p2e, padded, active = tables
    count = active.item()
    assert count == (224 if pattern == "balanced" else 4) and padded.item() == count * 128
    flat_ids = ids.flatten()
    window = (flat_ids >= offset) & (flat_ids < offset + local)
    assert window.sum().item() == 256 and (e2p.flatten()[~window] == -1).all()
    for tile, expert in enumerate(owners[:count].tolist()):
        assert 0 <= expert < local
        start = tile * 128
        live = p2e[start : limits[tile]].long()
        expected = torch.nonzero(flat_ids == offset + expert).flatten()
        assert torch.equal(live, expected)
        assert torch.equal(
            e2p.flatten()[live], torch.arange(start, start + len(live), dtype=torch.int32)
        )
        if len(live) > 1:
            tok = live // 16
            assert (tok[1:] > tok[:-1]).all()


@pytest.mark.parametrize("graph", [False, True])
def test_helix_moe_chain_runs_native_route_and_passes_fixed_outputs(graph: bool) -> None:
    calls = []

    def native_route(_layer: Any, _logits: Any) -> Any:
        calls.append("native fused route tail")
        return object(), object(), tuple(object() for _ in range(6))

    namespace = {"_moe_route": native_route, "calls": calls}
    exec(
        "def _moe_tp_gen(L, x, st, rt):\n"
        "    calls.append('eager')\n"
        "    return _moe_route(L, x)\n"
        "def _moe_tp_gen_streams(L, x, st, rt):\n"
        "    calls.append('graph')\n"
        "    return _moe_route(L, x)\n"
        "def latent_moe(L, i, x, st, rt):\n"
        "    if st.cuda_graph:\n"
        "        return _moe_tp_gen_streams(L, x, st, rt)\n"
        "    return _moe_tp_gen(L, x, st, rt)\n",
        namespace,
    )
    fields = ("num_tokens", "cuda_graph")
    modeling = SimpleNamespace(**namespace, _Step=namedtuple("Step", fields))
    state = {"layer": object(), "rt": object(), "cuda_graph": graph}
    handle = ModuleHandle(modeling, state, {})
    ids, weights, tables = object(), object(), tuple(object() for _ in range(6))
    inputs = InputPack(
        {
            "hidden_states": SimpleNamespace(shape=(64, 7168)),
            "expert_ids": ids,
            "expert_weights": weights,
            "expert_tables": tables,
        },
        {},
        7,
    )
    assert moe.chain(handle, inputs)() == (ids, weights, tables)
    assert calls == ["graph" if graph else "eager", "native fused route tail"]
    assert modeling._moe_route is native_route
