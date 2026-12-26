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
"""CPU-only tests for the Mistral Large 4 production attention recipe (``impl=v2_module``)."""

from __future__ import annotations

import ast
import csv
import types
from pathlib import Path

import pytest
from moduleperf.adapters import attention_module as dispatch
from moduleperf.adapters.base import InputPack, ModuleHandle
from moduleperf.adapters.registry import create_adapter_for_impl
from moduleperf.recipes import subgraph
from moduleperf.recipes.production import mistral_large4_attention as ml4
from moduleperf.runner.report import registered_stages

pytestmark = pytest.mark.cpu_only

_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = Path(__file__).resolve().parents[4]
CSV_PATH = _ROOT / "cases" / "smoke_attention_module.csv"


def _row(**overrides: str) -> dict[str, str]:
    with CSV_PATH.open(newline="") as handle:
        row = dict(
            next(
                r
                for r in csv.DictReader(handle)
                if r["recipe"] == "mistral_large4_attention_module"
            )
        )
    row.update(overrides)
    return row


def _case(**overrides: str):
    return dispatch.AttentionModuleAdapter().validate_row(_row(**overrides))


def _ctx():
    return types.SimpleNamespace(random_seed=0, rank=0, device=None)


def test_recipe_is_registered_and_discovered():
    recipe = subgraph.get_recipe("attention", "mistral_large4_attention_module")
    assert recipe is ml4.RECIPE
    assert (recipe.impl, recipe.model_core) == ("v2_module", "mistral_large4")
    assert recipe.weight_semantics == "production_loader_synthetic"
    assert recipe.stages == ("indexer", "attention")
    assert recipe.name in subgraph.recipes("attention")
    assert dispatch._impl_for(recipe.name) is ml4
    for fn in ("validate", "build", "make_inputs", "chain"):
        assert callable(getattr(ml4, fn))
    assert not hasattr(ml4, "stages")


def test_lookup_is_cpu_only():
    import subprocess
    import sys

    code = (
        "import sys\n"
        "from moduleperf.recipes import subgraph\n"
        "subgraph.load_impl('attention', 'mistral_large4_attention_module')\n"
        "assert 'torch' not in sys.modules and 'tensorrt_llm' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], cwd=_ROOT.parent, check=True)


def test_csv_header_and_row_identity():
    from moduleperf.specs import ATTENTION_CSV_COLUMNS

    with CSV_PATH.open(newline="") as handle:
        assert tuple(next(csv.reader(handle))) == tuple(ATTENTION_CSV_COLUMNS)
    row = _row()
    assert (
        row["case_id"]
        == "attention__v2_module__mistral_large4_sparse_decode_b8_kv8k__generation__time"
    )
    assert (row["impl"], row["recipe"], row["world_size"]) == ("v2_module", ml4.RECIPE.name, "1")


def test_v2_module_row_validates_and_reports_production_stages():
    adapter = create_adapter_for_impl("attention", "v2_module")
    assert isinstance(adapter, dispatch.AttentionModuleAdapter)
    case = adapter.validate_row(_row())
    assert case.impl == "v2_module"
    assert tuple(case.provenance["stages"]) == ml4.RECIPE.stages
    assert case.provenance["weight_semantics"] == "production_loader_synthetic"
    assert registered_stages(case) == list(ml4.RECIPE.stages)


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"num_heads": "32"}, "num_heads=64"),
        ({"index_topk": "512"}, "index_topk=2048"),
        ({"num_cached_tokens": "2047"}, "num_cached_tokens"),
        ({"num_cached_tokens": "9000"}, "8192"),
        ({"batch_size": "9"}, "batch_size"),
        ({"predicted_tokens_per_seq": "2"}, "one token"),
        ({"world_size": "4"}, "world_size=1"),
        ({"model": "mistral_large_4_nvfp4__sm_107__dep"}, "requires model"),
        ({"kv_cache_dtype": "bf16", "quant_mode": "0"}, "latent cache"),
        ({"dtype": "float16"}, "bfloat16"),
    ],
)
def test_validate_rejects_rows_outside_the_production_step(overrides, match):
    with pytest.raises(ValueError, match=match):
        _case(**overrides)


def test_step_plan_is_one_decode_token_per_request():
    plan = ml4.step_plan(_case())
    assert plan["batch"] == plan["tokens"] == 8
    assert plan["kv_len"] == 8192 and plan["pages_per_request"] == 64
    assert plan["max_tokens"] >= 8 * 8192


def test_kv_cache_config_sets_the_token_quota(monkeypatch):
    import sys

    captured: dict = {}

    class _KvCacheConfig:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    llm_args = types.ModuleType("tensorrt_llm.llmapi.llm_args")
    llm_args.KvCacheConfig = _KvCacheConfig
    monkeypatch.setitem(sys.modules, "tensorrt_llm", types.ModuleType("tensorrt_llm"))
    monkeypatch.setitem(sys.modules, "tensorrt_llm.llmapi", types.ModuleType("tensorrt_llm.llmapi"))
    monkeypatch.setitem(sys.modules, "tensorrt_llm.llmapi.llm_args", llm_args)

    plan = ml4.step_plan(_case())
    ml4.kv_cache_config(plan)
    # The cache manager asserts on a missing quota ("Quota not set"); it must come from max_tokens.
    assert captured["max_tokens"] == plan["max_tokens"]
    assert captured["max_tokens"] > 0
    assert captured["dtype"] == "fp8_ds_mla"


def test_synthetic_history_matches_the_packed_cache_layout():
    torch = pytest.importorskip("torch")

    tpb = ml4.GEOMETRY["tokens_per_block"]
    key_bytes = tpb * ml4.GEOMETRY["index_head_dim"]
    latent = torch.zeros((2, 1, tpb, 656), dtype=torch.uint8)
    indexer = torch.zeros((2, 1, key_bytes + tpb * 4), dtype=torch.uint8)
    manager = types.SimpleNamespace(
        get_latent_pool=lambda: latent, get_indexer_k_cache_buffers=lambda _: indexer
    )
    ml4._fill_cache(torch, manager, torch.Generator().manual_seed(7))

    assert torch.isfinite(latent[..., :512].view(torch.float8_e4m3fn).float()).all()
    assert torch.isfinite(latent[..., 528:].view(torch.bfloat16)).all()
    assert torch.isfinite(indexer[..., :key_bytes].view(torch.float8_e4m3fn).float()).all()
    torch.testing.assert_close(latent[..., 512:528].view(torch.float32), torch.ones(2, 1, tpb, 4))
    torch.testing.assert_close(indexer[..., key_bytes:].view(torch.float32), torch.ones(2, 1, tpb))


def test_a_renamed_production_symbol_fails_the_row():
    target = types.SimpleNamespace(_attention=lambda *a: None)
    assert ml4.production(target, "_attention") is target._attention
    with pytest.raises(RuntimeError, match="_indexer is gone"):
        ml4.production(target, "_indexer")


def test_checkpoint_shapes_match_the_production_manifest():
    cfg = types.SimpleNamespace(**ml4.TEXT_CONFIG)
    cfg.vocab_size = ml4.ENGINE["vocab"]
    shapes = ml4._checkpoint_shapes(cfg)
    # The FP8 query projection: 64 heads x 128 (qk_dim) = 8192 rows over hidden 6144.
    assert shapes["attention.wq.weight"][0] == (8192, 6144)
    assert shapes["attention.wq.weight_scale"][0] == (64, 1, 48, 1)
    # The output projection: hidden 6144 over 64 heads x 128 (v_dim) = 8192.
    assert shapes["attention.wo.weight"][0] == (6144, 8192)
    assert shapes["attention.wo.weight_scale"][0] == (48, 1, 64, 1)
    # The regrouped wkv_b: 64 heads x (nope 64 + v 128) = 12288 over kv_lora 512.
    assert shapes["attention.wkv_b.weight"][0] == (12288, 512)
    # The indexer query: 32 heads x 128 = 4096 over hidden 6144.
    assert shapes["attention.indexer.wq_b.weight"][0] == (4096, 6144)
    # The dense MLP at full width.
    assert shapes["feed_forward.w1.weight"][0] == (24576, 6144)
    assert shapes["feed_forward.w2.weight"][0] == (6144, 24576)


def test_shape_key_strips_the_layer_prefix():
    assert ml4._shape_key("layers.0.attention.wq.weight") == "attention.wq.weight"
    assert ml4._shape_key("norm.weight") == "norm.weight"
    assert ml4._shape_key("output.weight") == "output.weight"


def test_synthetic_checkpoint_feeds_every_manifest_key():
    torch = pytest.importorskip("torch")
    cfg = types.SimpleNamespace(**ml4.TEXT_CONFIG)
    cfg.vocab_size = 8
    cfg.hidden_size = 128
    cfg.intermediate_size = 256
    cfg.num_attention_heads = 4
    cfg.index_n_heads = 2
    lm = "layers.0."
    keys = (
        lm + "attention.wq.weight",
        lm + "attention.wq.weight_scale",
        lm + "attention.wkv_b.weight",
        lm + "attention.indexer.k_norm.weight",
        lm + "feed_forward.w1.weight_scale",
    )
    weights_mod = types.SimpleNamespace(
        MODEL_WEIGHTS=types.SimpleNamespace(
            manifest=lambda core: {
                "a": [(keys[0], None, None, None), (keys[1], None, None, None)],
                "b": [(k, None, None, None) for k in keys[2:]],
            }
        )
    )
    model = types.SimpleNamespace(
        model=types.SimpleNamespace(model_config=types.SimpleNamespace(pretrained_config=cfg))
    )
    ckpt = ml4.synthetic_checkpoint(
        torch, weights_mod, model, "cpu", torch.Generator().manual_seed(0)
    )
    assert set(ckpt) == {*keys, "output.weight"}
    assert ckpt[keys[0]].dtype == torch.float8_e4m3fn
    assert ckpt[keys[1]].dtype == torch.float32 and ckpt[keys[1]].shape == (4, 1, 1, 1)
    assert ckpt[keys[2]].dtype == torch.bfloat16
    weights_mod.MODEL_WEIGHTS.manifest = lambda core: {
        "x": [(lm + "unknown.weight", None, None, None)]
    }
    with pytest.raises(RuntimeError, match="unknown key"):
        ml4.synthetic_checkpoint(torch, weights_mod, model, "cpu", torch.Generator())


class _Production:
    """The production surface ``chain``/``stages`` call, recording every call."""

    def __init__(self):
        self.calls: list[tuple] = []
        self._indexer = self.indexer

    def attention(self, step, L, x, pos, req_idx, topk_buf, scratch, skip_gen):
        self.calls.append(("_attention", step["tag"], L, x, pos, req_idx, topk_buf, skip_gen))
        return "out"

    def indexer(self, step, x, pos, L, topk_buf, skip_gen):
        self.calls.append(("_indexer", step["tag"], x, pos, L, topk_buf, skip_gen))
        return "topk"


def _handle(prod: _Production) -> ModuleHandle:
    state = {
        "recipe": ml4.RECIPE.name,
        "target": prod,
        "attention": prod.attention,
        "indexer": prod.indexer,
        "step": {"tag": "step"},
        "layer": "L0",
        "pos": "pos",
        "req_idx": "req",
        "topk_buf": "topk",
        "scratch": "scratch",
        "skip_gen": False,
    }
    return ModuleHandle(module=prod, state=state, introspection={})


_INPUTS = InputPack(tensors={"hidden": "x"}, metadata={}, seed=0)


def test_chain_is_the_production_attention():
    prod = _Production()
    run = ml4.chain(_handle(prod), _INPUTS)
    assert prod.calls == []
    assert run() == "out"
    assert prod.calls == [("_attention", "step", "L0", "x", "pos", "req", "topk", False)]


def _source_symbols(module_path: str, class_name: str | None = None) -> set[str]:
    source_path = _REPO_ROOT / Path(*module_path.split(".")).with_suffix(".py")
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
    assert not hasattr(ml4, "stages")
    probes = ml4.STAGE_PROBES
    assert probes
    assert all(isinstance(probe, subgraph.StageProbe) for probe in probes)
    assert tuple(dict.fromkeys(probe.stage for probe in probes)) == ml4.RECIPE.stages
    assert "other" not in ml4.RECIPE.stages

    target_methods = _source_symbols(ml4._MODELING, "DecodeTarget")
    mod_symbols = _source_symbols(ml4._MODELING)
    for probe in probes:
        root, sep, attr = probe.target.partition(":")
        assert sep == ":" and root and attr
        if root == "handle.state.target":
            assert attr in target_methods, f"{probe.target} missing from DecodeTarget"
        else:
            assert root == ml4._MODELING and attr in mod_symbols


def test_adapter_dispatches_build_inputs_and_chain(monkeypatch):
    prod = _Production()
    seen = []

    def build(run, ctx):
        seen.append("build")
        return _handle(prod)

    def make_inputs(run, handle, ctx):
        seen.append("make_inputs")
        return _INPUTS

    monkeypatch.setattr(ml4, "build", build)
    monkeypatch.setattr(ml4, "make_inputs", make_inputs)
    adapter = dispatch.AttentionModuleAdapter()
    case = adapter.validate_row(_row())
    run = next(iter(adapter.expand(case)))
    handle = adapter.build(run, _ctx())
    inputs = adapter.make_inputs(run, handle, _ctx())
    assert seen == ["build", "make_inputs"]
    assert adapter.run(handle, inputs)() == "out"
