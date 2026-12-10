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
import types
from pathlib import Path

import pytest
from moduleperf.adapters.attention_subgraph import AttentionModuleAdapter
from moduleperf.adapters.base import InputPack, ModuleHandle
from moduleperf.recipes import subgraph
from moduleperf.recipes.production import deepseek_v41_attention as recipe
from moduleperf.runner.report import registered_stages

pytestmark = pytest.mark.cpu_only

_CSV = Path(__file__).resolve().parents[1] / "cases" / "production" / "deepseek_v41_attention.csv"


def _row(**overrides: str) -> dict[str, str]:
    with _CSV.open(newline="") as handle:
        (row,) = list(csv.DictReader(handle))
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
        self.calls.append(("index_topk", qr, dict(ctx.cache), ctx.swa))
        ctx.topk = f"picks{len(self.calls)}"

    def forward(self, x, ctx):
        ctx.cache["owners"], ctx.swa = "owner-plan", "swa-plan"
        self._index_topk(ctx, x, "packed-q", "pos", None)
        self.calls.append(("forward", ctx.topk))
        return ("out", ctx.topk)


def _fake_handle(torch, calls, multi_stream):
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
    inputs = InputPack(tensors={"x": torch.zeros(4, 8)}, metadata={"attn_metadata": md}, seed=0)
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


def test_stages_call_the_production_submethods_on_staged_intermediates():
    torch = pytest.importorskip("torch")
    calls = []
    handle, inputs = _fake_handle(torch, calls, multi_stream=False)
    stages = recipe.stages(handle, inputs)
    assert tuple(s.name for s in stages) == recipe.RECIPE.stages
    assert "_index_topk" not in vars(handle.module)
    staged_topk = calls[-1][1]

    calls.clear()
    picks = stages[0].call()
    assert calls[-1] == ("index_topk", "packed-q", {"owners": "owner-plan"}, "swa-plan")
    assert picks == "picks2"

    calls.clear()
    assert stages[1].call() == ("out", staged_topk)
    assert [c[0] for c in calls] == ["multi_stream", "uniform_rows", "step_ctx", "forward"]
    assert "_index_topk" not in vars(handle.module)
