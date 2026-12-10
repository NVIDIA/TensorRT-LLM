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
"""CPU-only tests of the ``deepseek_v41_attention_module`` production recipe."""

from __future__ import annotations

import contextlib
import csv
import dataclasses
import json
import sys
import types
from pathlib import Path

import pytest
from moduleperf.adapters.attention_subgraph import AttentionModuleAdapter
from moduleperf.adapters.base import InputPack, ModuleHandle
from moduleperf.recipes import subgraph
from moduleperf.recipes.production import deepseek_v41_attention as recipe
from moduleperf.runner.report import registered_stages

pytestmark = pytest.mark.cpu_only

_CSV = Path(__file__).resolve().parents[1] / "cases" / "smoke_attention_module.csv"


def _row(**overrides: str) -> dict[str, str]:
    with _CSV.open(newline="") as handle:
        (row,) = [
            r for r in csv.DictReader(handle) if r["recipe"] == "deepseek_v41_attention_module"
        ]
    row.update(overrides)
    return row


def test_recipe_is_registered_as_production_module():
    found = subgraph.get_recipe("attention", "deepseek_v41_attention_module")
    assert found is recipe.RECIPE
    assert found.impl == "v2_module"
    assert found.stages == ("indexer", "attention")
    assert found.weight_semantics == "production_loader_synthetic"
    assert subgraph.load_impl("attention", found.name) is recipe


def test_case_row_validates_through_the_module_adapter():
    case = AttentionModuleAdapter().validate_row(_row())
    assert case.impl == "v2_module"
    assert case.world_size == 1
    assert case.provenance["weight_semantics"] == "production_loader_synthetic"
    assert registered_stages(case) == ["indexer", "attention"]
    assert subgraph.case_value(case, "batch_size") == 32


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"world_size": "2"}, "world_size=1"),
        ({"phase": "context", "num_contexts": "32"}, "generation"),
        ({"num_heads": "32"}, "num_heads=64"),
        ({"num_cached_tokens": "512"}, "num_cached_tokens >= 1024"),
        ({"kv_cache_dtype": "bf16", "quant_mode": "0"}, "FP8"),
    ],
)
def test_validate_rejects_other_geometry(overrides, match):
    with pytest.raises(ValueError, match=match):
        AttentionModuleAdapter().validate_row(_row(**overrides))


def test_text_config_embedded_and_published(monkeypatch, tmp_path):
    monkeypatch.setenv(recipe.CONFIG_ENV, str(tmp_path / "missing.json"))
    cfg = recipe.text_config()
    assert len(cfg.compress_ratios) == 43
    assert cfg.compress_ratios[recipe.LAYER] == 2
    assert recipe.LAYER in cfg.kv_source_layer_ids
    assert recipe.LAYER in cfg.index_source_layer_ids

    published = tmp_path / "config.json"
    published.write_text(json.dumps({"text_config": {"hidden_size": 4096}}))
    monkeypatch.setenv(recipe.CONFIG_ENV, str(published))
    with pytest.raises(ValueError, match="hidden_size"):
        recipe.text_config()


def test_synthetic_checkpoint_has_the_loader_keys():
    torch = pytest.importorskip("torch")
    p = lambda *shape: types.SimpleNamespace(shape=shape)  # noqa: E731
    attn = types.SimpleNamespace(
        n_heads=4, q_rank=64, hd=64, index_hd=32, ratio=2, is_owner=True, is_index_source=True,
        wq_a=p(64, 128), wq_b=p(256, 64), wkv=p(64, 128), wo_a=p(128, 128), wo_b=p(128, 128),
        c_wkv=p(64, 128), c_wgate=p(64, 128), i_wk=p(32, 64), i_wq_b=p(128, 64), i_wproj=p(4, 128),
    )  # fmt: skip
    gen = torch.Generator().manual_seed(0)
    weights = recipe.synthetic_checkpoint(torch, attn, "layers.2.attn.", gen)
    names = {k.removeprefix("layers.2.attn.") for k in weights}
    mxfp8 = ("wq_a", "wq_b", "wkv", "wo_a", "wo_b", "indexer.wq_b")
    assert names == {
        "attn_sink", "q_norm.weight", "kv_norm.weight",
        *(f"{n}.{part}" for n in mxfp8 for part in ("weight", "scale")),
        "compressor.norm.weight", "compressor.wkv.weight", "compressor.wgate.weight",
        "indexer.wk.weight", "indexer.k_norm.weight", "indexer.weights_proj.weight",
    }  # fmt: skip
    w = weights["layers.2.attn.wq_b.weight"]
    assert w.dtype == torch.float8_e4m3fn and tuple(w.shape) == (256, 64)
    assert tuple(weights["layers.2.attn.wq_b.scale"].shape) == (8, 2)


@dataclasses.dataclass
class _Ctx:
    step: object
    cache: dict = dataclasses.field(default_factory=dict)
    swa: object = None
    topk: object = None


class _Attention:
    def __init__(self, calls):
        self.calls = calls

    def _index_topk(self, ctx, x, qr, pos, w=None):
        self.calls.append(("index_topk", qr, dict(ctx.cache), ctx.swa, w))
        ctx.topk = f"picks{len(self.calls)}"

    def forward(self, x, ctx, x_mxfp8=None):
        ctx.cache["owners"], ctx.swa = "owner-plan", "swa-plan"
        self._index_topk(ctx, x, "packed-q", "pos", "side-w")
        self.calls.append(("forward", ctx.topk, x_mxfp8))
        return ("out", ctx.topk)


def _fake_handle(torch, calls, multi_stream, **tensors):
    class Core:
        @staticmethod
        def _uniform_rows(holder, n, L, dev, capturing, graph):
            calls.append(("uniform_rows", n, L, graph))
            r = torch.arange(n)
            return r // L, (r % L).to(torch.int32)

        @staticmethod
        def _step_ctx(holder, step, md, segs, paged):
            calls.append(("step_ctx", step.nreq, segs, paged))
            return _Ctx(step=step)

    @contextlib.contextmanager
    def with_multi_stream(enable):
        calls.append(("multi_stream", enable))
        yield

    modeling = types.SimpleNamespace(
        ModelingV2Core=Core,
        _Step=types.SimpleNamespace,
        _step_positions=lambda md, ids, n: torch.full((n,), 8191, dtype=torch.int32),
    )
    prod = types.SimpleNamespace(
        modeling=modeling, streams=types.SimpleNamespace(with_multi_stream=with_multi_stream)
    )
    handle = ModuleHandle(
        module=_Attention(calls),
        state={"prod": prod, "holder": object(), "multi_stream": multi_stream},
        introspection={},
    )
    md = types.SimpleNamespace(request_ids=list(range(4)))
    inputs = InputPack(
        tensors={"x": torch.zeros(4, 8), **tensors}, metadata={"attn_metadata": md}, seed=0
    )
    return handle, inputs


def test_chain_runs_the_production_forward_on_the_core_step_ctx():
    torch = pytest.importorskip("torch")
    calls = []
    handle, inputs = _fake_handle(torch, calls, multi_stream=True)
    out = recipe.chain(handle, inputs)()
    assert out == ("out", "picks4")
    assert calls[:3] == [
        ("multi_stream", True),
        ("uniform_rows", 4, 1, True),
        ("step_ctx", 4, [], True),
    ]
    assert [c[0] for c in calls[3:]] == ["index_topk", "forward"]
    assert calls[-1][2] is None


def test_chain_passes_the_boundary_mxfp8_copy_to_forward():
    torch = pytest.importorskip("torch")
    calls = []
    handle, inputs = _fake_handle(torch, calls, multi_stream=True, x_mxfp8="x-mx")
    recipe.chain(handle, inputs)()
    assert calls[-1] == ("forward", "picks4", "x-mx")


def test_stages_call_the_production_submethods_on_staged_intermediates():
    torch = pytest.importorskip("torch")
    calls = []
    handle, inputs = _fake_handle(torch, calls, multi_stream=False, x_mxfp8="x-mx")
    stages = recipe.stages(handle, inputs)
    assert tuple(s.name for s in stages) == recipe.RECIPE.stages
    assert "_index_topk" not in vars(handle.module)
    staged_topk = calls[-1][1]

    calls.clear()
    picks = stages[0].call()
    assert calls[-1] == ("index_topk", "packed-q", {"owners": "owner-plan"}, "swa-plan", "side-w")
    assert picks == "picks2"

    calls.clear()
    assert stages[1].call() == ("out", staged_topk)
    assert [c[0] for c in calls] == ["multi_stream", "uniform_rows", "step_ctx", "forward"]
    assert calls[-1][2] == "x-mx"
    assert "_index_topk" not in vars(handle.module)


class _Metadata:
    def __init__(self, calls, graph=False, **_):
        self.calls, self.is_cuda_graph = calls, graph

    def create_cuda_graph_metadata(self, batch, sub_cross, draft, buffers, **kw):
        self.calls.append(("create_cuda_graph_metadata", batch, sub_cross, draft))
        assert buffers is not None and kw["forward_scratch_buffers"] is not None
        return _Metadata(self.calls, graph=True)

    def prepare(self):
        self.calls.append(("prepare", self.is_cuda_graph, self.request_ids))


def _fake_trtllm(monkeypatch, torch, calls):
    class Manager:
        max_num_tokens = 8192
        _layer_roles = ()

        def __init__(self, **kw):
            calls.append(("manager", kw["max_batch_size"], kw["max_seq_len"]))

        def add_dummy_requests(self, ids, token_nums, is_gen):
            assert is_gen
            return [
                types.SimpleNamespace(py_request_id=i, py_prompt_len=n)
                for i, n in zip(ids, token_nums)
            ]

    def mod(name, **attrs):
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**attrs))

    any_ns = types.SimpleNamespace
    mod(
        "tensorrt_llm",
        bindings=any_ns(DataType=any_ns(FP8="fp8"), internal=any_ns(
            batch_manager=any_ns(CacheType=any_ns(SELFKONLY="selfk")))),
    )  # fmt: skip
    csa2 = "tensorrt_llm._torch.attention.backends.sparse.csa2"
    mod(f"{csa2}.cache_manager", CSA2CacheManager=Manager, CSA2CacheRole=None)
    mod(f"{csa2}.metadata", CSA2TrtllmMetadata=lambda **kw: _Metadata(calls, **kw))
    mod("tensorrt_llm._torch.memory_buffer_utils", Buffers=object)
    mod("tensorrt_llm._torch.metadata", KVCacheParams=any_ns)
    mod("tensorrt_llm.llmapi.llm_args", KvCacheConfig=any_ns)

    def quantize(x, swizzled):
        calls.append(("mxfp8_quantize", tuple(x.shape), swizzled))
        return ("data", "scales")

    monkeypatch.setattr(torch.ops, "trtllm", any_ns(mxfp8_quantize=quantize), raising=False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_: None)


@pytest.mark.parametrize(
    "batch, cuda_graph, expect_mx",
    [("32", "true", True), ("16", "true", False), ("32", "false", True)],
)
def test_make_inputs_prestages_mxfp8_and_graph_metadata(monkeypatch, batch, cuda_graph, expect_mx):
    torch = pytest.importorskip("torch")
    calls = []
    _fake_trtllm(monkeypatch, torch, calls)
    case = AttentionModuleAdapter().validate_row(_row(batch_size=batch, cuda_graph=cuda_graph))
    run = types.SimpleNamespace(case=case, candidate_id="test")
    handle = ModuleHandle(
        module=None,
        state={
            "cfg": types.SimpleNamespace(num_hidden_layers=40, head_dim=512, vocab_size=8, hidden_size=8),
            "device": torch.device("cpu"),
            "mapping": None,
            "multi_stream": cuda_graph == "true",
            "prod": types.SimpleNamespace(attention=types.SimpleNamespace(SMALL_M_ROWS=16)),
        },
        introspection={},
    )  # fmt: skip
    ctx = types.SimpleNamespace(device="cpu", random_seed=0, rank=0)
    inputs = recipe.make_inputs(run, handle, ctx)
    n = int(batch)
    assert ("x_mxfp8" in inputs.tensors) is expect_mx
    if expect_mx:
        assert inputs.tensors["x_mxfp8"] == ("data", "scales")
        assert ("mxfp8_quantize", (n, 8), True) in calls
    graph = cuda_graph == "true"
    assert (("create_cuda_graph_metadata", n, False, 0) in calls) is graph
    assert [c for c in calls if c[0] == "prepare"] == [("prepare", graph, list(range(n)))]
    assert inputs.metadata["attn_metadata"].is_cuda_graph is graph
