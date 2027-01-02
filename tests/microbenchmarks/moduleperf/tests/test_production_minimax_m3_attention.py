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
"""CPU-only tests for the MiniMax-M3 production attention recipe (``impl=v2_module``)."""

from __future__ import annotations

import ast
import contextlib
import csv
import dataclasses
import subprocess
import sys
import types
from pathlib import Path

import pytest
from moduleperf.adapters import attention_module as dispatch
from moduleperf.adapters.base import InputPack, ModuleHandle
from moduleperf.adapters.registry import create_adapter_for_impl
from moduleperf.recipes import subgraph
from moduleperf.recipes.production import minimax_m3_attention as m3
from moduleperf.runner.report import registered_stages

pytestmark = pytest.mark.cpu_only

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[4]
CSV_PATH = ROOT / "cases" / "smoke_attention_module.csv"


def _row(**overrides: str) -> dict[str, str]:
    with CSV_PATH.open(newline="") as handle:
        row = dict(
            next(r for r in csv.DictReader(handle) if r["recipe"] == "minimax_m3_attention_module")
        )
    row.update(overrides)
    return row


def _case(**overrides: str):
    return dispatch.AttentionModuleAdapter().validate_row(_row(**overrides))


def _ctx():
    return types.SimpleNamespace(random_seed=0, rank=0, device=None)


def test_recipe_is_registered_and_discovered():
    recipe = subgraph.get_recipe("attention", "minimax_m3_attention_module")
    assert recipe is m3.RECIPE
    assert (recipe.impl, recipe.model_core) == ("v2_module", "minimax_m3")
    assert recipe.weight_semantics == "production_loader_synthetic"
    assert recipe.stages == ("qkv", "producer", "attention", "o_proj")
    assert recipe.name in subgraph.recipes("attention")
    assert dispatch._impl_for(recipe.name) is m3
    for fn in ("validate", "build", "make_inputs", "chain"):
        assert callable(getattr(m3, fn))
    assert not hasattr(m3, "stages")


def test_lookup_is_cpu_only():
    code = (
        "import sys\n"
        "from moduleperf.recipes import subgraph\n"
        "subgraph.load_impl('attention', 'minimax_m3_attention_module')\n"
        "assert 'torch' not in sys.modules and 'tensorrt_llm' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], cwd=ROOT.parent, check=True)


def test_csv_header_and_row_identity():
    from moduleperf.specs import ATTENTION_CSV_COLUMNS

    with CSV_PATH.open(newline="") as handle:
        assert tuple(next(csv.reader(handle))) == tuple(ATTENTION_CSV_COLUMNS)
    row = _row()
    assert (
        row["case_id"] == "attention__v2_module__minimax_m3_sparse_decode_b8_kv8k__generation__time"
    )
    assert (row["impl"], row["recipe"], row["world_size"]) == (
        "v2_module",
        m3.RECIPE.name,
        "1",
    )


def test_v2_module_row_validates_and_reports_production_stages():
    adapter = create_adapter_for_impl("attention", "v2_module")
    assert isinstance(adapter, dispatch.AttentionModuleAdapter)
    case = adapter.validate_row(_row())
    assert case.impl == "v2_module"
    assert tuple(case.provenance["stages"]) == m3.RECIPE.stages
    assert case.provenance["weight_semantics"] == "production_loader_synthetic"
    assert registered_stages(case) == list(m3.RECIPE.stages)


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"num_heads": "64"}, "num_heads=16"),
        ({"index_topk": "8"}, "index_topk=16"),
        ({"num_cached_tokens": "2000"}, "selected path"),
        ({"num_cached_tokens": "40000"}, "selected path"),
        ({"batch_size": "9"}, "batch_size"),
        ({"predicted_tokens_per_seq": "2"}, "one token"),
        ({"world_size": "4"}, "world_size=1"),
        ({"model": "minimax_m3_nvfp4__sm_107__tp4"}, "requires model"),
    ],
)
def test_validate_rejects_rows_outside_the_production_step(overrides, match):
    with pytest.raises(ValueError, match=match):
        _case(**overrides)


def test_step_plan_is_one_decode_token_per_request():
    plan = m3.step_plan(_case())
    assert plan["batch"] == plan["tokens"] == 8
    assert plan["kv_len"] == 8192 and plan["pages_per_request"] == 64
    assert plan["max_tokens"] >= 8 * 8192


def test_a_renamed_production_symbol_fails_the_row():
    target = types.SimpleNamespace(_attention_core=lambda *a: None)
    assert m3.production(target, "_attention_core") is target._attention_core
    with pytest.raises(RuntimeError, match="_attention is gone"):
        m3.production(target, "_attention")


def test_checkpoint_shapes_pack_the_production_five_way_qkv():
    cfg = types.SimpleNamespace(**m3.TEXT_CONFIG)
    cfg.vocab_size = m3.ENGINE["vocab"]
    cfg.sparse_attention_config = {"sparse_num_index_heads": 1, "sparse_index_dim": 128}
    shapes = m3._checkpoint_shapes(cfg)
    rows = sum(
        shapes[f"self_attn.{p}_proj.weight"][0][0] for p in ("q", "k", "v", "index_q", "index_k")
    )
    # DecodeTarget._attention takes the five-way projection only at 2560 packed columns.
    assert rows == 2560
    assert shapes["self_attn.o_proj.weight"][0] == (6144, 2048)
    assert shapes["self_attn.o_proj.weight_scale_inv"][0] == (6144, 64)
    assert shapes["expert.w1.weight"][0] == (768, 3072)
    layer = "language_model.model.layers.1."
    for key, want in (
        (
            layer + "self_attn.index_k_proj.weight_scale_inv",
            "self_attn.index_k_proj.weight_scale_inv",
        ),
        (layer + "block_sparse_moe.experts.127.w2.weight_scale_2", "expert.w2.weight_scale_2"),
        (
            layer + "block_sparse_moe.shared_experts.up_proj.weight",
            "block_sparse_moe.shared_experts.up_proj.weight",
        ),
        ("language_model.model.embed_tokens.weight", "model.embed_tokens.weight"),
        ("language_model.lm_head.weight", "lm_head.weight"),
    ):
        assert m3._shape_key(key) == want
        assert want in shapes


def test_synthetic_checkpoint_feeds_every_manifest_key():
    torch = pytest.importorskip("torch")
    cfg = types.SimpleNamespace(**m3.TEXT_CONFIG)
    cfg.vocab_size = 8
    cfg.hidden_size = 64
    cfg.dense_intermediate_size = cfg.shared_intermediate_size = cfg.intermediate_size = 64
    cfg.num_local_experts = 2
    cfg.sparse_attention_config = {"sparse_num_index_heads": 1, "sparse_index_dim": 128}
    lm = "language_model."
    keys = (
        lm + "model.layers.1.self_attn.q_proj.weight",
        lm + "model.layers.1.self_attn.q_proj.weight_scale_inv",
        lm + "model.layers.1.self_attn.q_norm.weight",
        lm + "model.layers.1.block_sparse_moe.experts.1.w3.weight_scale",
        lm + "model.layers.1.block_sparse_moe.experts.1.w1.input_scale",
    )
    weights_mod = types.SimpleNamespace(
        _LM=lm,
        MODEL_WEIGHTS=types.SimpleNamespace(
            manifest=lambda core: {
                "a": [((keys[0], keys[1]), None, None)],
                "b": [(k, None, None) for k in keys[2:]],
            }
        ),
    )
    model = types.SimpleNamespace(
        model=types.SimpleNamespace(model_config=types.SimpleNamespace(pretrained_config=cfg))
    )
    ckpt = m3.synthetic_checkpoint(
        torch, weights_mod, model, "cpu", torch.Generator().manual_seed(0)
    )
    assert set(ckpt) == {*keys, lm + "lm_head.weight"}
    assert ckpt[keys[0]].dtype == torch.float8_e4m3fn and ckpt[keys[0]].shape == (2048, 64)
    assert ckpt[keys[1]].dtype == torch.uint8 and ckpt[keys[1]].shape == (2048, 2)
    assert ckpt[keys[3]].dtype == torch.float8_e4m3fn and ckpt[keys[3]].shape == (64, 4)
    assert ckpt[keys[4]].shape == () and ckpt[keys[4]].item() == 1.0
    weights_mod.MODEL_WEIGHTS.manifest = lambda core: {
        "x": [(lm + "model.unknown.weight", None, None)]
    }
    with pytest.raises(RuntimeError, match="unknown key"):
        m3.synthetic_checkpoint(torch, weights_mod, model, "cpu", torch.Generator())


class _Production:
    """The production surface ``chain``/``stages`` call, recording every call and the MXFP8 decode-graph context."""

    def __init__(self, fused=None):
        self.calls: list[tuple] = []
        self.in_graph = False
        self.fused = fused

    @contextlib.contextmanager
    def decode_graph(self):
        self.in_graph = True
        try:
            yield
        finally:
            self.in_graph = False

    def attention(self, i, position_ids, hidden, step, push=None):
        self.calls.append(("_attention", i, position_ids, hidden, step["tag"], push, self.in_graph))
        return ("out", False)

    def linear(self, core, x, wk, sk, low_m_gemm, push=None):
        self.calls.append(("_linear", wk, sk, x, low_m_gemm, self.in_graph))
        return (f"{wk}:out", False)

    def producer(self, core, i, packed, position_ids, manager, idx_k, out_loc):
        self.calls.append(("_sparse_qkv_producer", i, packed, manager, out_loc))
        return ("q", "idx_q")

    def attention_core(self, i, q, k, v, idx_q, step):
        self.calls.append(("_attention_core", i, q, k, v, idx_q))
        return "o"

    def fused_attn_args(self, i, position_ids, step):
        return self.fused

    def handle(self):
        step = {
            "tag": "step",
            "kv_cache_manager": "manager",
            "msa_idx_k_cache": "idx_k",
            "msa_out_cache_loc": "out_loc",
        }
        state = {
            "recipe": m3.RECIPE.name,
            "core": "core",
            "step": step,
            "attention": self.attention,
            "attention_core": self.attention_core,
            "fused_attn_args": self.fused_attn_args,
            "linear": self.linear,
            "producer": self.producer,
            "decode_graph": self.decode_graph,
        }
        return ModuleHandle(module=None, state=state, introspection={})


_INPUTS = InputPack(tensors={"hidden": "hidden", "position_ids": "pos"}, metadata={}, seed=0)


def test_chain_is_the_production_attention_under_the_decode_graph_dispatch():
    prod = _Production()
    run = m3.chain(prod.handle(), _INPUTS)
    assert prod.calls == []
    assert run() == "out"
    assert prod.calls == [("_attention", m3.LAYER, "pos", "hidden", "step", None, True)]


def _source_symbols(module_path: str, class_name: str | None = None) -> set[str]:
    source_path = REPO_ROOT / Path(*module_path.split(".")).with_suffix(".py")
    if not source_path.is_file():
        pytest.skip(f"production source missing: {source_path}")
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    if class_name is not None:
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
        return {n.name for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
    return names


def test_stage_probes_match_recipe_stages_and_production_symbols():
    assert not hasattr(m3, "stages")
    probes = m3.STAGE_PROBES
    assert probes
    assert all(isinstance(probe, subgraph.StageProbe) for probe in probes)
    assert tuple(dict.fromkeys(probe.stage for probe in probes)) == m3.RECIPE.stages
    assert "other" not in m3.RECIPE.stages

    target_methods = _source_symbols(m3._MODELING, "DecodeTarget")
    mod_symbols = _source_symbols(m3._MODELING)
    for probe in probes:
        root, sep, attr = probe.target.partition(":")
        assert sep == ":" and root and attr
        if root == "handle.state.target":
            assert attr in target_methods, f"{probe.target} missing from DecodeTarget"
        else:
            assert root == m3._MODELING and attr in mod_symbols


def test_adapter_dispatches_build_inputs_and_chain(monkeypatch):
    prod = _Production()
    seen = []

    def build(run, ctx):
        seen.append("build")
        return prod.handle()

    def make_inputs(run, handle, ctx):
        seen.append("make_inputs")
        return _INPUTS

    monkeypatch.setattr(m3, "build", build)
    monkeypatch.setattr(m3, "make_inputs", make_inputs)
    adapter = dispatch.AttentionModuleAdapter()
    case = adapter.validate_row(_row())
    run = next(iter(adapter.expand(dataclasses.replace(case))))
    handle = adapter.build(run, _ctx())
    inputs = adapter.make_inputs(run, handle, _ctx())
    assert seen == ["build", "make_inputs"]
    assert adapter.run(handle, inputs)() == "out"
    assert prod.calls[0][0] == "_attention"
