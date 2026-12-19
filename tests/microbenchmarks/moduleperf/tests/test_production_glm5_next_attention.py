# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU tests of the GLM5-Next production attention recipe (``impl=v2_module``)."""

from __future__ import annotations

import ast
import csv
import subprocess
import sys
import types
from pathlib import Path
from typing import Any, Callable

import pytest
from moduleperf.adapters.attention_faked import AttentionFakedAdapter
from moduleperf.adapters.attention_module import AttentionModuleAdapter, inputs_seed, weight_seed
from moduleperf.adapters.base import InputPack, ModuleAdapterSkip, ModuleHandle
from moduleperf.recipes import subgraph
from moduleperf.recipes.faked import _paired_moe
from moduleperf.recipes.faked import glm5_next_attention as faked
from moduleperf.recipes.production import glm5_next_attention as prod
from moduleperf.runner.report import registered_stages
from moduleperf.specs import ATTENTION_CSV_COLUMNS, RunContext, RunSpec, make_run_spec

pytestmark = pytest.mark.cpu_only

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "cases" / "smoke_attention_module.csv"
MLA_SOURCE = (
    ROOT.parents[2]
    / "tensorrt_llm"
    / "_torch"
    / "modeling_v2"
    / "models"
    / "glm5_next"
    / prod.MODEL
    / "layers"
    / "mla.py"
)


def _row(**overrides: str) -> dict[str, str]:
    with CSV_PATH.open(newline="") as handle:
        row = dict(
            next(r for r in csv.DictReader(handle) if r["recipe"] == "glm5_next_attention_module")
        )
    row.update(overrides)
    return row


def _case(**overrides: str):
    return AttentionModuleAdapter().validate_row(_row(**overrides))


def test_recipe_is_registered_for_v2_module():
    recipe = subgraph.get_recipe("attention", "glm5_next_attention_module")
    assert recipe is prod.RECIPE
    assert recipe.impl == "v2_module"
    assert recipe.weight_semantics == "production_loader_synthetic"
    assert recipe.stages == ("prologue", "indexer", "attention")
    assert subgraph.load_impl("attention", recipe.name) is prod
    for fn in ("validate", "build", "make_inputs", "chain", "stages"):
        assert callable(getattr(prod, fn))


def test_import_is_cpu_only():
    code = (
        "import sys; from moduleperf.recipes import subgraph\n"
        "subgraph.load_impl('attention', 'glm5_next_attention_module')\n"
        "assert 'torch' not in sys.modules and 'tensorrt_llm' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], cwd=ROOT.parent, check=True)


def test_csv_row_matches_the_attention_schema():
    with CSV_PATH.open(newline="") as handle:
        assert tuple(next(csv.reader(handle))) == tuple(ATTENTION_CSV_COLUMNS)
    row = _row()
    assert row["case_id"] == (
        "attention__v2_module__glm5_next_sparse_mla_decode_b8_kv8k__generation__time"
    )
    assert (row["impl"], row["recipe"], row["world_size"]) == (
        "v2_module",
        prod.RECIPE.name,
        "1",
    )


def test_row_validates_with_provenance_and_stages():
    case = _case()
    assert case.impl == "v2_module"
    assert case.provenance["weight_semantics"] == "production_loader_synthetic"
    assert tuple(case.provenance["stages"]) == prod.RECIPE.stages
    assert registered_stages(case) == list(prod.RECIPE.stages)
    assert case.timing["cuda_graph"] is True


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"num_heads": "64"}, "num_heads=16"),
        ({"index_topk": "1024"}, "index_topk=2048"),
        ({"tokens_per_block": "64", "page_size": "64"}, "tokens_per_block=32"),
        ({"model": "custom"}, "model="),
        ({"world_size": "4"}, "world_size=1"),
        ({"phase": "context"}, "generation"),
        ({"predicted_tokens_per_seq": "2"}, "one token"),
        ({"num_cached_tokens": "2"}, "num_cached_tokens"),
        ({"kv_cache_dtype": "bf16"}, "FP8"),
        ({"dtype": "float16"}, "bfloat16"),
    ],
)
def test_non_production_geometry_is_rejected(overrides, match):
    with pytest.raises(ValueError, match=match):
        _case(**overrides)


def test_step_plan_lengths():
    plan = prod.step_plan(_case())
    assert plan["batch"] == 8
    assert plan["kv_lens"] == [8192 - b % 4 for b in range(8)]
    assert plan["cached_lens"] == [n - 1 for n in plan["kv_lens"]]
    assert plan["max_seq_len"] == 8192 + 32 and plan["pages"] == 257
    assert plan["max_tokens"] >= sum(plan["kv_lens"])


def test_truncated_config_keeps_the_production_layer_geometry():
    fields = prod.text_config_fields()
    layers = fields["num_hidden_layers"]
    assert len(fields["layer_types"]) == len(fields["mlp_layer_types"]) == layers
    assert fields["layer_types"][prod.LAYER] == "deepseek_sparse_attention"
    linear = fields["linear_attn_config"]
    kda = [i for i, t in enumerate(fields["layer_types"]) if t == "linear_attention"]
    assert linear["kda_layers"] == kda and linear["full_attn_layers"] == [prod.LAYER]
    assert fields["num_attention_heads"] // prod.TP_SIZE == prod.GEOMETRY["num_heads"]
    for key in (
        "kv_lora_rank",
        "qk_nope_head_dim",
        "index_n_heads",
        "index_head_dim",
        "index_topk",
    ):
        assert fields[key] == prod.GEOMETRY[key]


def test_synthetic_checkpoint_has_the_keys_load_mla_reads(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(prod, "_target", lambda name: types.SimpleNamespace(BLOCK=4))
    dims = types.SimpleNamespace(
        mla_heads=2,
        qk_nope=4,
        v_head=4,
        hidden=8,
        q_lora=8,
        kv_lora=4,
        index_heads=2,
        index_head_dim=4,
        index_kpool=4,
        layer_prefix=lambda layer: f"model.language_model.layers.{layer}.",
    )
    ck = prod._synthetic_checkpoint(dims, 1, torch.device("cpu"), seed=3)
    prefix = "model.language_model.layers.1.self_attn."
    fp8 = ("q_a_proj", "kv_a_proj_with_mqa", "q_b_proj", "o_proj")
    bf16 = (
        "kv_b_proj.weight",
        "q_a_layernorm.weight",
        "kv_a_layernorm.weight",
        "indexer.wk.weight",
        "indexer.index_kpool_compress_gate",
        "indexer.weights_proj.weight",
        "indexer.wq_b.weight",
        "indexer.k_norm.weight",
        "indexer.k_norm.bias",
        "indexer.index_kpool_compress_ape",
    )
    expected = {f"{prefix}{n}.weight" for n in fp8} | {f"{prefix}{n}.weight_scale_inv" for n in fp8}
    expected |= {f"{prefix}{n}" for n in bf16}
    assert set(ck) == expected
    assert ck[f"{prefix}q_b_proj.weight"].dtype == torch.float8_e4m3fn
    assert tuple(ck[f"{prefix}q_b_proj.weight"].shape) == (8, 8)
    assert tuple(ck[f"{prefix}o_proj.weight_scale_inv"].shape) == (2, 2)
    assert tuple(ck[f"{prefix}kv_b_proj.weight"].shape) == (16, 4)
    assert all(t.dtype == torch.bfloat16 for k, t in ck.items() if k.endswith(bf16))


def _ctx() -> RunContext:
    return RunContext(
        rank=0,
        world_size=1,
        device="cpu",
        act_dtype="bfloat16",
        random_seed=0,
        isolation="inproc",
        work_dir=".",
        env={},
    )


def test_build_constructs_the_production_layer(monkeypatch):
    torch = pytest.importorskip("torch")
    calls = []

    class Dims:
        mla_heads_local = 16

        @staticmethod
        def from_config(text, mapping, mtp, max_num_tokens):
            calls.append(("dims", text, mapping, mtp, max_num_tokens))
            return dims

    dims = Dims()

    class MlaLayer:
        def __new__(cls, *args):
            calls.append(("layer", *args))
            return "layer"

        def generation_partial(self, x, step):
            return x, step

    mla = types.SimpleNamespace(
        load_mla=lambda ck, d, layer: calls.append(("load_mla", ck, d, layer)) or "weights",
        SparseAttentionScratch=lambda d: calls.append(("scratch", d)) or "scratch",
        MlaLayer=MlaLayer,
    )
    checked = []
    monkeypatch.setattr(prod, "check_composition", checked.append)

    class Checkpoint:
        def __init__(self, weights, device):
            self.weights = weights

        def check_coverage(self, skipped):
            calls.append(("coverage", tuple(skipped)))

    targets = {
        "dims": types.SimpleNamespace(Dims=Dims),
        "layers.mla": mla,
        "layers.streams": types.SimpleNamespace(AuxStream=lambda: "aux"),
        "checkpoint": types.SimpleNamespace(Checkpoint=Checkpoint),
    }
    mapping_mod = types.ModuleType("tensorrt_llm.mapping")
    mapping_mod.Mapping = lambda **kw: ("mapping", tuple(sorted(kw.items())))
    monkeypatch.setitem(sys.modules, "tensorrt_llm", types.ModuleType("tensorrt_llm"))
    monkeypatch.setitem(sys.modules, "tensorrt_llm.mapping", mapping_mod)
    monkeypatch.setattr(prod, "_target", targets.__getitem__)
    monkeypatch.setattr(prod, "_text_config", lambda fields: ("text", fields["num_hidden_layers"]))
    monkeypatch.setattr(prod, "_synthetic_checkpoint", lambda d, layer, dev, seed: {"k": layer})
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)

    case = _case()
    handle = prod.build(RunSpec(case=case, candidate_id="c", requested_config={}), _ctx())

    assert handle.module == "layer"
    assert handle.state["recipe"] == prod.RECIPE.name and handle.state["mla"] is mla
    tp4 = ("mapping", (("rank", 0), ("tp_size", 4), ("world_size", 4)))
    assert calls[0] == ("dims", ("text", 2), tp4, False, 8192)
    assert calls[1][0] == "load_mla" and calls[1][2:] == (dims, prod.LAYER)
    assert calls[2] == ("coverage", ())
    assert calls[3] == ("scratch", dims)
    assert calls[4] == ("layer", "weights", dims, prod.LAYER, "aux", "scratch")
    assert handle.introspection["production"].endswith("layers.mla.MlaLayer.generation_partial")
    assert len(checked) == 1 and "def generation_partial" in checked[0]


def test_chain_is_the_production_method():
    seen = []
    layer = types.SimpleNamespace(generation_partial=lambda x, step: seen.append((x, step)) or "y")
    handle = ModuleHandle(module=layer, state={"recipe": prod.RECIPE.name}, introspection={})
    inputs = InputPack(tensors={"x": "x"}, metadata={"step": "step"}, seed=0)
    assert prod.chain(handle, inputs)() == "y"
    assert seen == [("x", "step")]


def _fake_stage_setup(torch, rows: int = 2):
    heads, nope, index_dim, index_heads = 2, 4, 4, 2
    calls = []

    def op(name, result=None):
        def call(*args, **kwargs):
            calls.append(name)
            return result(*args, **kwargs) if callable(result) else result

        return call

    pools = types.SimpleNamespace(
        latent="latent",
        index="index",
        kv_rows="kv_rows",
        base_row=32,
        rows_per_slot=96,
        tokens_per_block=32,
    )
    idx = torch.zeros(rows, 2 * index_dim + index_heads)
    mla = types.SimpleNamespace(
        _cache_pools=op("_cache_pools", pools),
        _linear_fp8=op("_linear_fp8", lambda x, *a: torch.zeros(rows, heads * nope)),
        low_m_bf16_gemm=op(
            "low_m_bf16_gemm",
            lambda x, w: idx if w == "kgw" else torch.zeros(rows, index_heads * index_dim),
        ),
        mla_prologue=op("mla_prologue", "q_resid_unused"),
        kpool_update=op("kpool_update"),
        kpool_score=op("kpool_score", "scores"),
        kpool_select=op("kpool_select", ("packed", "lengths", "nonempty")),
        saturate_fp8=op("saturate_fp8", "query_fp8"),
        sparse_mla_decode=op("sparse_mla_decode", "latent_out"),
        latent_values=op("latent_values", "values"),
        _INDEX_KEY_NORM_EPS=1e-6,
    )
    q_resid = torch.zeros(rows, 8)
    mla.mla_prologue = op("mla_prologue", q_resid)
    w = types.SimpleNamespace(
        qkv_a="qkv_a",
        qkv_a_scale="s",
        qkv_a_bf16="b",
        index_kgw="kgw",
        q_norm="qn",
        kv_norm="kvn",
        index_k_norm="ikn",
        index_k_bias="ikb",
        index_ape="ape",
        index_q="iq",
        local=types.SimpleNamespace(
            q_b="qb",
            q_b_scale="qbs",
            w_k=torch.zeros(heads, nope, 8),
            w_v_t="wvt",
            o="o",
            o_scale="os",
        ),
        q_b_bf16="qbb",
        o_bf16="ob",
    )
    aux = types.SimpleNamespace(fork_join=lambda main, side: (main(), side()))
    scratch = types.SimpleNamespace(
        kv_scale_inv="ksi", kv_scale="ks", workspace="ws", counter=lambda r, h: "counter"
    )
    layer = types.SimpleNamespace(
        w=w,
        aux=aux,
        scratch=scratch,
        layer_idx=prod.LAYER,
        rms_eps=1e-5,
        index_heads=index_heads,
        index_head_dim=index_dim,
        kpool=4,
        select_k=512,
        out_width=2112,
        q_scale=0.1,
        w_scale=0.2,
        heads_local=heads,
        qk_nope=nope,
        bmm1_scale=0.0625,
    )
    gen_rows = types.SimpleNamespace(positions="pos", tables="row_tables", visible="visible")
    step = types.SimpleNamespace(
        num_contexts=0,
        num_generations=rows,
        block_tables=torch.zeros(rows, 256),
        metadata=types.SimpleNamespace(kv_cache_manager="manager"),
        generation_rows=lambda: gen_rows,
    )
    handle = ModuleHandle(
        module=layer, state={"recipe": prod.RECIPE.name, "mla": mla}, introspection={}
    )
    inputs = InputPack(tensors={"x": torch.zeros(rows, 16)}, metadata={"step": step}, seed=0)
    return handle, inputs, calls


def test_stages_call_the_production_layer_ops_in_method_order():
    torch = pytest.importorskip("torch")
    handle, inputs, calls = _fake_stage_setup(torch)
    stages = prod.stages(handle, inputs)
    assert tuple(s.name for s in stages) == prod.RECIPE.stages
    assert calls == [
        "_cache_pools",
        "_linear_fp8",
        "low_m_bf16_gemm",
        "mla_prologue",
        "_cache_pools",
        "kpool_update",
        "low_m_bf16_gemm",
        "kpool_score",
        "kpool_select",
    ]
    for stage, expected in zip(
        stages,
        (
            ["_cache_pools", "_linear_fp8", "low_m_bf16_gemm", "mla_prologue"],
            ["_cache_pools", "kpool_update", "low_m_bf16_gemm", "kpool_score", "kpool_select"],
            [
                "_cache_pools",
                "_linear_fp8",
                "saturate_fp8",
                "sparse_mla_decode",
                "latent_values",
                "_linear_fp8",
            ],
        ),
    ):
        calls.clear()
        stage.call()
        assert calls == expected, stage.name


def _generation_partial_source() -> str:
    if not MLA_SOURCE.is_file():
        pytest.skip("modeling_v2 sources are not present")
    tree = ast.parse(MLA_SOURCE.read_text(encoding="utf-8"))
    layer = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MlaLayer")
    method = next(
        n for n in layer.body if isinstance(n, ast.FunctionDef) and n.name == "generation_partial"
    )
    return ast.get_source_segment(MLA_SOURCE.read_text(encoding="utf-8"), method)


def test_production_method_runs_the_calls_stages_recompose():
    source = _generation_partial_source()
    assert prod.production_calls(source) == prod.PRODUCTION_CALLS
    prod.check_composition(source)


def test_stage_calls_concatenate_to_the_production_sequence():
    torch = pytest.importorskip("torch")
    handle, inputs, calls = _fake_stage_setup(torch)
    seen = []
    for stage in prod.stages(handle, inputs):
        calls.clear()
        stage.call()
        seen.extend(c for c in calls if c != "_cache_pools" or not seen)
    assert tuple(seen) == prod.PRODUCTION_CALLS


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("kpool_select(", "kpool_select_v2("),
        ("latent_values(latent", "_apply_values(latent"),
        ("q_resid = mla_prologue(", "q_resid = mla_prologue_v2("),
    ],
)
def test_check_composition_fails_when_the_production_method_changes(old, new):
    source = _generation_partial_source()
    assert old in source
    with pytest.raises(RuntimeError, match="generation_partial calls"):
        prod.check_composition(source.replace(old, new, 1))


def _faked_attention_row(pattern: str) -> dict[str, str]:
    with (ROOT / "cases" / "faked" / "glm5_next_attention.csv").open(newline="") as handle:
        return next(row for row in csv.DictReader(handle) if row["index_pattern"] == pattern)


def _source_method(
    path: Path, class_name: str, method: str, globals_: dict[str, Any]
) -> Callable[..., Any]:
    """Exercise production Python methods without importing their CUDA modules."""
    if not path.is_file():
        pytest.skip(f"production model source missing: {path.name}")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    method_node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method)
    code = compile(ast.Module(body=[method_node], type_ignores=[]), str(path), "exec")
    exec(code, globals_)  # noqa: S102 - production source under test
    return globals_[method]


@pytest.mark.parametrize(
    ("pattern", "page_counts"), [("balanced", [256] * 8), ("hotspot", [64, 65, 65, 65] * 2)]
)
def test_faked_attention_uses_native_cache_writes_and_physical_remap(
    pattern: str, page_counts: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    row = _faked_attention_row(pattern)
    varied = {"case_id", "priority_group", "impl", "recipe", "index_pattern", "notes"}
    assert {k: v for k, v in row.items() if k not in varied} == {
        k: v for k, v in _row().items() if k not in varied
    }
    adapter = AttentionFakedAdapter()
    (run,) = adapter.expand(adapter.validate_row(row))
    anchor = make_run_spec(_case())
    ctx = _ctx()
    plan = prod.step_plan(anchor.case)
    handle, base_inputs, calls = _fake_stage_setup(torch, rows=plan["batch"])
    mla = handle.state["mla"]
    pools = mla._cache_pools(None, None)
    step = base_inputs.metadata["step"]
    # Nonlinear, disjoint slot mappings make logical and physical IDs distinguishable.
    slots = torch.arange(8 * 256).reshape(8, 256).flip(1)
    step.block_tables = slots
    step.num_generation_tokens = 8
    rows = step.generation_rows()
    rows.visible = torch.tensor(plan["kv_lens"])
    rows.positions = (rows.visible - 1).view(-1, 1)
    rows.tables = slots

    ops = MLA_SOURCE.parents[1] / "ops" / "attention"
    expand = _source_method(ops / "kpool_expand.py", "KpoolExpand", "reference", {"torch": torch})
    compact = _source_method(
        ops / "compact_sparse_rows.py",
        "CompactSparseRows",
        "reference",
        {"torch": torch, "triton": types.SimpleNamespace(cdiv=lambda n, d: -(-n // d))},
    )
    select = _source_method(
        ops / "kpool_select.py",
        "KpoolSelect",
        "reference",
        {
            "torch": torch,
            "kpool_expand": types.SimpleNamespace(
                reference=lambda *args, **kw: expand(None, *args, **kw)
            ),
            "compact_sparse_rows": types.SimpleNamespace(
                reference=lambda tensor: compact(None, tensor)
            ),
        },
    )
    prologue_calls, attention_calls = [], []
    original_prologue = mla.mla_prologue
    native_scores = torch.zeros((8, 2048))

    def prologue(*args: Any) -> Any:
        prologue_calls.append(args)
        return original_prologue(*args)

    def score(*args: Any, **kwargs: Any) -> Any:
        calls.append("kpool_score")
        assert args[0].shape == (8, 2, 4) and args[1].shape == (8, 2)
        assert args[2] is pools.index and args[3] is slots
        assert kwargs["num_pools_max"] == native_scores.shape[1]
        return native_scores

    def selection(scores: Any, *args: Any, **kwargs: Any) -> Any:
        calls.append("kpool_select")
        assert scores is not native_scores and args[0] is rows.visible and args[1] is slots
        return select(None, scores, *args, **kwargs)

    def attend(*args: Any) -> str:
        calls.append("sparse_mla_decode")
        attention_calls.append(args)
        return "latent"

    mla.mla_prologue = prologue
    mla.kpool_score = score
    mla.kpool_select = selection
    mla.sparse_mla_decode = attend
    mla.MlaLayer = type(
        "MlaLayer",
        (),
        {
            "generation_partial": _source_method(
                MLA_SOURCE, "MlaLayer", "generation_partial", {**vars(mla), "torch": torch}
            )
        },
    )
    layer = mla.MlaLayer()
    vars(layer).update(vars(handle.module))
    handle.module = layer
    monkeypatch.setitem(sys.modules, f"{prod._TARGET}.layers.mla", mla)

    def build_fixture(fixture_run: RunSpec, ctx: RunContext) -> ModuleHandle:
        assert fixture_run.candidate_id == anchor.candidate_id
        seed = weight_seed(fixture_run, ctx, prod.RECIPE)
        handle.state["plan"] = plan
        handle.introspection.update(weight_seed=seed, step={"batch": plan["batch"]})
        return handle

    def inputs_fixture(fixture_run: RunSpec, _handle: ModuleHandle, ctx: RunContext) -> InputPack:
        assert fixture_run.candidate_id == anchor.candidate_id
        base_inputs.seed = inputs_seed(fixture_run, ctx)
        return base_inputs

    monkeypatch.setattr(prod, "build", build_fixture)
    monkeypatch.setattr(prod, "make_inputs", inputs_fixture)
    handle = adapter.build(run, ctx)
    inputs = adapter.make_inputs(run, handle, ctx)
    assert inputs.seed == inputs_seed(anchor, ctx)
    assert inputs.tensors["x"] is base_inputs.tensors["x"]
    assert handle.introspection["weight_seed"] == weight_seed(anchor, ctx, prod.RECIPE)
    assert handle.introspection["step"]["physical_pages_per_row"] == page_counts
    assert subgraph.get_recipe("attention", run.case.recipe) == faked.RECIPE

    calls.clear()
    output = adapter.run(handle, inputs)()
    assert tuple(calls) == prod.PRODUCTION_CALLS
    write = prologue_calls[-1]
    assert write[8] is rows.positions and write[10] is pools.latent and write[11] is pools.index
    assert torch.equal(write[9], slots)
    _, kv_rows, packed, lengths, *_ = attention_calls[-1]
    assert kv_rows is pools.kv_rows and packed.shape == (8, 2112)
    assert lengths.tolist() == [2048 + n % 4 for n in plan["kv_lens"]]
    selected = faked.pool_rows(plan["kv_lens"], layer.select_k, run.case.workload["index_pattern"])
    for r, (n, chosen, length) in enumerate(
        zip(plan["kv_lens"], selected, lengths.tolist(), strict=True)
    ):
        positions = [4 * pool + offset for pool in chosen for offset in range(4)]
        positions.extend(range(n - n % 4, n))
        assert max(positions) < n and len(positions) == len(set(positions))
        expected = [32 + int(slots[r, p // 32]) * 96 + p % 32 for p in positions]
        assert packed[r, :length].tolist() == expected
        assert packed[r, length:].eq(-1).all()
        assert len({(row - 32) // 96 for row in expected}) == page_counts[r]

    stages = adapter.stage_callables(handle, inputs)
    assert tuple(stage.name for stage in stages) == prod.RECIPE.stages
    torch.testing.assert_close(stages[-1].call(), output)
    torch.testing.assert_close(attention_calls[-1][2], packed)
    assert handle.module is layer and mla.kpool_select is selection


def test_faked_attention_rejects_remap_drift_but_skips_absent_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = AttentionFakedAdapter()
    (run,) = adapter.expand(adapter.validate_row(_faked_attention_row("balanced")))
    source = _generation_partial_source()
    monkeypatch.setattr(
        faked.inspect,
        "getsource",
        lambda _: source.replace("            packed,", "            rows.tables,"),
    )
    mla = types.SimpleNamespace(
        MlaLayer=types.SimpleNamespace(generation_partial=lambda: None), kpool_select=lambda: None
    )
    model_path = f"{prod._TARGET}.layers.mla"
    monkeypatch.setitem(sys.modules, model_path, mla)
    with pytest.raises(RuntimeError, match="CompositionMismatch.*native remap"):
        adapter.build(run, _ctx())

    import_module = _paired_moe.importlib.import_module

    def absent(path: str) -> types.ModuleType:
        if path == model_path:
            raise ModuleNotFoundError(name=path)
        return import_module(path)

    monkeypatch.setattr(_paired_moe.importlib, "import_module", absent)
    with pytest.raises(ModuleAdapterSkip, match="version_incompatible:ModuleNotFoundError"):
        adapter.build(run, _ctx())
