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
"""CPU tests of the ``inkling2_attention_module`` production recipe and its rows."""

from __future__ import annotations

import contextlib
import csv
from pathlib import Path
from types import SimpleNamespace

import pytest
from moduleperf.adapters.attention_subgraph import AttentionModuleAdapter
from moduleperf.adapters.base import InputPack, ModuleHandle
from moduleperf.recipes import subgraph
from moduleperf.recipes.production import inkling2_attention as recipe
from moduleperf.runner.report import registered_stages

pytestmark = pytest.mark.cpu_only

CSV_PATH = Path(__file__).resolve().parents[1] / "cases" / "smoke_attention_module.csv"


def _rows() -> list[dict[str, str]]:
    with CSV_PATH.open(newline="") as handle:
        return [r for r in csv.DictReader(handle) if r["recipe"] == "inkling2_attention_module"]


def _row(kind: str, **overrides: str) -> dict[str, str]:
    row = dict(next(r for r in _rows() if f"inkling2_{kind}_decode" in r["case_id"]))
    row.update(overrides)
    return row


def test_header_matches_attention_schema():
    from moduleperf.specs import ATTENTION_CSV_COLUMNS

    with CSV_PATH.open(newline="") as handle:
        assert tuple(next(csv.reader(handle))) == tuple(ATTENTION_CSV_COLUMNS)


def test_recipe_is_discovered_as_v2_module():
    assert subgraph.recipes("attention")["inkling2_attention_module"] is recipe.RECIPE
    assert subgraph.load_impl("attention", "inkling2_attention_module") is recipe
    assert recipe.RECIPE.impl == "v2_module"
    assert recipe.RECIPE.weight_semantics == "production_transform_synthetic"
    assert "Inkling2SmallCore._attention" in recipe.RECIPE.weight_layout_source


def test_rows_cover_global_and_sliding_tp4_decode():
    rows = _rows()
    assert [r["case_id"] for r in rows] == [
        "attention__v2_module__inkling2_global_decode_b8_kv8k__generation__time",
        "attention__v2_module__inkling2_sliding_decode_b8_kv8k__generation__time",
    ]
    assert {(r["impl"], r["recipe"], r["world_size"]) for r in rows} == {
        ("v2_module", "inkling2_attention_module", "4")
    }


@pytest.mark.parametrize(
    "kind, layer, window, num_inputs",
    [("global", recipe.GLOBAL_LAYER, 0, 3), ("sliding", recipe.SLIDING_LAYER, 1024, 1)],
)
def test_rows_validate_and_plan_their_layer(kind, layer, window, num_inputs):
    case = AttentionModuleAdapter().validate_row(_row(kind))
    assert case.impl == "v2_module"
    assert registered_stages(case) == list(recipe.RECIPE.stages)
    plan = recipe.step_plan(case)
    assert (plan["layer"], plan["window"], plan["num_inputs"]) == (layer, window, num_inputs)
    assert (plan["batch"], plan["cached"], plan["kv_len"]) == (8, 8191, 8192)
    assert plan["max_seq_len"] % recipe.GEOMETRY["tokens_per_block"] == 0


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"world_size": "1"}, "world_size=4"),
        ({"num_heads": "48"}, "num_heads=12"),
        ({"num_kv_heads": "8"}, "num_kv_heads=2"),
        ({"attention_window_size": "512"}, "attention_window_size"),
        ({"kv_cache_dtype": "fp8"}, "BF16 KV cache"),
        ({"model": "other"}, "model="),
    ],
)
def test_validate_rejects_non_production_geometry(overrides, match):
    with pytest.raises(ValueError, match=match):
        AttentionModuleAdapter().validate_row(_row("global", **overrides))


def test_holder_config_has_one_sliding_and_one_global_layer():
    assert recipe.text_config_kwargs() == {"num_hidden_layers": 2, "local_layer_ids": [0]}
    tensors = recipe.quant_config_payload()["model"]["parameter_groups"][0]["tensors"]
    assert tensors == [f"model.llm.layers.{i}.mlp.experts.w13_weight" for i in range(2)]


def test_checkpoint_shapes_are_whole_model():
    dims = SimpleNamespace(
        hidden_size=4608,
        num_heads=48,
        num_kv_heads=8,
        head_dim=128,
        d_rel=16,
        conv_kernel_size=4,
        rel_extent_of=lambda layer: 1024,
    )
    p = "model.llm.layers.1."
    assert recipe.checkpoint_shape(p + "attn.wq_du.weight", dims, 1) == (6144, 4608)
    assert recipe.checkpoint_shape(p + "attn.wk_dv.weight", dims, 1) == (1024, 4608)
    assert recipe.checkpoint_shape(p + "attn.wo_ud.weight", dims, 1) == (4608, 6144)
    assert recipe.checkpoint_shape(p + "attn.rel_logits_proj.proj", dims, 1) == (16, 1024)
    with pytest.raises(KeyError):
        recipe.checkpoint_shape("model.llm.layers.0.attn.wq_du.weight", dims, 1)
    with pytest.raises(KeyError, match="no synthetic checkpoint shape"):
        recipe.checkpoint_shape(p + "mlp.experts.w13_weight", dims, 1)


def test_missing_attention_entry_fails_loudly():
    entries = [SimpleNamespace(name=n) for n in ("w_in", "wo")]
    core = SimpleNamespace(shares=None, dims=SimpleNamespace(is_global=lambda layer: False))
    weights_mod = SimpleNamespace(layer_entries=lambda shares, layer: entries)
    pytest.importorskip("torch")
    with pytest.raises(KeyError, match="no longer declares"):
        recipe.load_attention_weights(core, weights_mod, 0, 0, "cpu")


class _Core:
    """Records the production calls the recipe makes; ``_attention`` is the production method."""

    def __init__(self, torch, is_global, calls):
        self.calls = calls
        self.dims = SimpleNamespace(
            is_global=lambda layer: is_global,
            head_dim=4,
            d_rel=2,
            sliding_window=1024,
            qk_clip_threshold=1.0,
            rel_clip_threshold=1.0,
            rms_norm_eps=1e-6,
        )
        heads, kv_heads, d, d_rel, h = 2, 1, 4, 2, 8
        self.shares = SimpleNamespace(
            heads=heads,
            kv_heads=kv_heads,
            q_width=heads * d,
            kv_width=kv_heads * d,
            r_width=heads * d_rel,
        )
        q_out = 2 * heads * d + heads * d_rel + heads
        kv_out = kv_heads * d + kv_heads * 4
        w = SimpleNamespace(
            wo=torch.ones(h, heads * d),
            q_scale=None,
            r_scale=None,
            rel_proj=torch.ones(d_rel, 3),
            attn_conv="attn_conv",
            k_conv="k_conv",
            v_conv="v_conv",
        )
        if is_global:
            w.w_q, w.w_k, w.w_v = torch.ones(q_out, h), torch.ones(kv_out, h), torch.ones(kv_out, h)
        else:
            w.w_in = torch.ones(q_out + 2 * kv_heads * d, h)
        self._layers = {0: w, 1: w}

    def _conv(self, x, taps, state, step):
        self.calls.append(f"_conv:{taps}")
        return x

    def _all_reduce(self, x):
        self.calls.append("_all_reduce")
        return x

    def _attention(self, layer, inputs, step, md):
        self.calls.append(("_attention", layer, len(inputs), step, md))
        return "production-output"


def _fake_modeling(torch, calls):
    def cublas_mm(a, b):
        calls.append("cublas_mm")
        return torch.mm(a, b)

    def dynamic_conv(x, conv, taps, state, *args):
        calls.append(f"dynamic_short_conv:{conv}")
        return x

    def prologue(q, k, v, r, *args):
        calls.append("prologue")
        return q, k, v, r

    def paged(q, *args):
        calls.append(f"paged_attention:window={args[-2]}")
        return q

    return SimpleNamespace(
        cublas_mm=cublas_mm,
        inkling2_dynamic_short_conv=dynamic_conv,
        inkling2_attention_prologue=prologue,
        inkling2_paged_attention=paged,
        true_fp32_matmul=contextlib.nullcontext,
        SM_SCALE=1.0,
    )


def _state(torch, is_global, calls):
    core = _Core(torch, is_global, calls)
    manager = SimpleNamespace(
        conv_state=lambda layer: {"k": "k", "v": "v", "attn": "attn"},
        get_buffers=lambda layer, kv_layout: f"pool:{kv_layout}",
    )
    step = SimpleNamespace(
        num_tokens=3,
        conv_slots=None,
        query_start=None,
        has_state=None,
        token_request=None,
        tau="tau",
        page_tables={0: "pt0", 1: "pt1"},
        kv_len=None,
        tile_request=None,
        tile_start=None,
        block_t=1,
    )
    layer = recipe.GLOBAL_LAYER if is_global else recipe.SLIDING_LAYER
    inputs = [torch.ones(3, 8) for _ in range(3 if is_global else 1)]
    state = {
        "core": core,
        "layer": layer,
        "step": step,
        "metadata": SimpleNamespace(kv_cache_manager=manager),
        "modeling": _fake_modeling(torch, calls),
        "attention_inputs": inputs,
    }
    return state, InputPack(
        tensors={f"input{i}": x for i, x in enumerate(inputs)}, metadata={}, seed=0
    )


@pytest.mark.parametrize("is_global", [True, False], ids=["global", "sliding"])
def test_chain_calls_the_production_attention_method(is_global):
    torch = pytest.importorskip("torch")
    calls: list = []
    state, inputs = _state(torch, is_global, calls)
    handle = ModuleHandle(module=state["core"], state=state, introspection={})
    assert recipe.chain(handle, inputs)() == "production-output"
    assert calls == [
        ("_attention", state["layer"], 3 if is_global else 1, state["step"], state["metadata"])
    ]


@pytest.mark.parametrize(
    "is_global, expected",
    [
        (
            True,
            ["cublas_mm"] * 3
            + ["dynamic_short_conv:k_conv", "dynamic_short_conv:v_conv", "prologue"]
            + ["paged_attention:window=0", "cublas_mm", "_all_reduce", "_conv:attn_conv"],
        ),
        (
            False,
            ["cublas_mm", "_conv:k_conv", "_conv:v_conv", "prologue"]
            + ["paged_attention:window=1024", "cublas_mm", "_all_reduce", "_conv:attn_conv"],
        ),
    ],
    ids=["global", "sliding"],
)
def test_stages_cut_the_production_calls_in_order(is_global, expected):
    torch = pytest.importorskip("torch")
    calls: list = []
    state, inputs = _state(torch, is_global, calls)
    handle = ModuleHandle(module=state["core"], state=state, introspection={})
    staged = recipe.stages(handle, inputs)
    assert tuple(s.name for s in staged) == recipe.RECIPE.stages
    assert calls == expected
    calls.clear()
    for stage in staged:
        stage.call()
    assert calls == expected
