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

"""CPU tests of the ``ergo_attention_module`` production recipe (``impl=v2_module``)."""

from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import pytest
from moduleperf.adapters.attention_module import AttentionModuleAdapter
from moduleperf.adapters.base import InputPack, ModuleHandle
from moduleperf.recipes import subgraph
from moduleperf.recipes.production import ergo_attention as recipe
from moduleperf.runner.report import registered_stages

pytestmark = pytest.mark.cpu_only

CSV_PATH = Path(__file__).resolve().parents[1] / "cases" / "smoke_attention_module.csv"


def _rows() -> list[dict[str, str]]:
    with CSV_PATH.open(newline="") as handle:
        return [r for r in csv.DictReader(handle) if r["recipe"] == "ergo_attention_module"]


def _row(**overrides: str) -> dict[str, str]:
    row = dict(next(r for r in _rows() if "ergo_sliding_decode" in r["case_id"]))
    row.update(overrides)
    return row


def test_header_matches_attention_schema():
    from moduleperf.specs import ATTENTION_CSV_COLUMNS

    with CSV_PATH.open(newline="") as handle:
        assert tuple(next(csv.reader(handle))) == tuple(ATTENTION_CSV_COLUMNS)


def test_recipe_is_discovered_as_v2_module():
    assert subgraph.recipes("attention")["ergo_attention_module"] is recipe.RECIPE
    assert subgraph.load_impl("attention", "ergo_attention_module") is recipe
    assert recipe.RECIPE.impl == "v2_module"
    assert recipe.RECIPE.model_core == "ergo"
    assert recipe.RECIPE.weight_semantics == "production_loader_synthetic"
    assert "ErgoMxfp4DefaultModelingV2._Target.forward" in recipe.RECIPE.weight_layout_source


def test_rows_cover_sliding_tp4_decode():
    rows = _rows()
    assert [r["case_id"] for r in rows] == [
        "attention__v2_module__ergo_sliding_decode_b8_kv8k__generation__time",
    ]
    assert {(r["impl"], r["recipe"], r["world_size"]) for r in rows} == {
        ("v2_module", "ergo_attention_module", "4")
    }


def test_rows_validate_and_plan_their_layer():
    case = AttentionModuleAdapter().validate_row(_row())
    assert case.impl == "v2_module"
    assert registered_stages(case) == list(recipe.RECIPE.stages)
    plan = recipe.step_plan(case)
    assert (plan["layer"], plan["window"]) == (recipe.LAYER, recipe.GEOMETRY["sliding_window"])
    assert (plan["batch"], plan["cached"], plan["kv_len"]) == (8, 8191, 8192)
    assert plan["max_seq_len"] % recipe.GEOMETRY["tokens_per_block"] == 0


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"world_size": "1"}, "world_size=4"),
        ({"num_heads": "64"}, "num_heads=16"),
        ({"num_kv_heads": "8"}, "num_kv_heads=2"),
        ({"head_dim": "64"}, "head_dim=128"),
        ({"hidden_size": "4096"}, "hidden_size=8192"),
        ({"attention_window_size": "1024"}, "attention_window_size"),
        ({"kv_cache_dtype": "fp8"}, "BF16 KV cache"),
        ({"model": "other"}, "model="),
        ({"phase": "context"}, "generation"),
    ],
)
def test_validate_rejects_non_production_geometry(overrides, match):
    with pytest.raises(ValueError, match=match):
        AttentionModuleAdapter().validate_row(_row(**overrides))


def test_config_fields_state_production_schedule():
    cfg = recipe.config_fields()
    assert cfg["hidden_size"] == 8192
    assert cfg["num_attention_heads"] == 64
    assert cfg["num_key_value_heads"] == 8
    assert cfg["head_dim"] == 128
    assert cfg["local_attention_window"] == 512
    assert cfg["global_attention_every_n_layers"] == 4
    assert cfg["rope_theta"] == 1000000.0
    assert cfg["num_hidden_layers"] == 1
    assert cfg["num_dense_blocks"] == 1
    assert cfg["num_experts"] == 256
    assert cfg["num_experts_per_tok"] == 8
    assert cfg["first_dense_intermediate_size"] == 32768


_ATTENTION_SOURCE = """
def forward(self, attn_metadata, input_ids=None, position_ids=None, inputs_embeds=None):
    x = ergo_prenorm(h, self._layers[0].norm1, eps, dtype)
    qkv = ergo_qk_norm(
        ergo_mm(x, L.qkv, _SMALL_GEMM_ROWS, captured, pdl),
        self._qk_weight[i], eps, d.heads_q, d.heads_kv, head_dim,
    )
    if L.is_local:
        qkv = fused_qk_norm_rope(qkv, num_heads_q=d.heads_q, is_qk_norm=False)
    attn_out = thop_attention(q=qkv, output=attn_out, local_layer_idx=i, num_heads=d.heads_q)
    o = self._tp_sum(ergo_mm(attn_out, L.o, _SMALL_GEMM_ROWS, captured, pdl))
    h, x = ergo_gated_residual(o, h, L.post_attn_norm, L.attn_branch, L.attn_residual, L.norm2)
    up = ergo_relu2(ergo_mm(x, L.dense_up, _SMALL_GEMM_ROWS, captured, pdl))
    f = self._tp_sum(ergo_mm(up, L.dense_down, _SMALL_GEMM_ROWS, captured, pdl))
    h, x = ergo_gated_residual(f, h, L.post_ffn_norm, L.ffn_branch, L.ffn_residual, next_norm)
"""


def test_check_composition_accepts_production_shape():
    recipe.check_composition(_ATTENTION_SOURCE)


@pytest.mark.parametrize(
    "old, new, match",
    [
        ("ergo_prenorm(", "prenorm(", "ergo_prenorm"),
        ("ergo_qk_norm(", "ergo_norm(", "ergo_qk_norm"),
        ("fused_qk_norm_rope(", "fused_rope(", "fused_qk_norm_rope"),
        ("thop_attention(", "paged_attention(", "thop_attention"),
        ("ergo_relu2(", "relu2(", "ergo_relu2"),
    ],
)
def test_check_composition_fails_on_renamed_production_call(old, new, match):
    with pytest.raises(RuntimeError, match=match):
        recipe.check_composition(_ATTENTION_SOURCE.replace(old, new))


def _fake_modeling(torch, calls):
    def ergo_mm(x, w, small_rows, captured, pdl):
        calls.append("ergo_mm")
        return torch.mm(x, w)

    def ergo_prenorm(h, norm1, eps, dtype):
        calls.append("ergo_prenorm")
        return h

    def ergo_qk_norm(qkv, qk_weight, eps, heads_q, heads_kv, head_dim):
        calls.append("ergo_qk_norm")
        return qkv

    def fused_qk_norm_rope(qkv, **kwargs):
        calls.append("fused_qk_norm_rope")
        return qkv

    def thop_attention(**kwargs):
        calls.append("thop_attention")
        return kwargs["output"]

    def ergo_relu2(x):
        calls.append("ergo_relu2")
        return x

    def ergo_gated_residual(o, h, *args):
        calls.append("ergo_gated_residual")
        return o, h

    return SimpleNamespace(
        ergo_mm=ergo_mm,
        ergo_prenorm=ergo_prenorm,
        ergo_qk_norm=ergo_qk_norm,
        fused_qk_norm_rope=fused_qk_norm_rope,
        thop_attention=thop_attention,
        ergo_relu2=ergo_relu2,
        ergo_gated_residual=ergo_gated_residual,
        _SMALL_GEMM_ROWS=16,
        _CALL_CONSTANTS={},
    )


def _state(torch, calls):
    modeling = _fake_modeling(torch, calls)
    target = SimpleNamespace(
        _qk_weight={recipe.LAYER: torch.ones(2, 4)},
        _no_qk_norm=torch.zeros(4),
        _tp_sum=lambda x: calls.append("tp_sum") or x,
        _enable_pdl=False,
        _kv_scale_orig_quant=None,
        _kv_scale_quant_orig=None,
        _next_norm={recipe.LAYER: torch.ones(8)},
    )
    target.forward = lambda md, inputs_embeds=None, position_ids=None, **kw: (
        calls.append("target.forward") or inputs_embeds
    )
    core = SimpleNamespace(
        model_config=SimpleNamespace(
            pretrained_config=SimpleNamespace(head_dim=4, rms_norm_eps=1e-12)
        ),
        dims=SimpleNamespace(heads_q=2, heads_kv=1, q_width=8, dtype=torch.float32),
        theta=1_000_000.0,
        window=512,
        quant_mode=0,
    )
    layer = SimpleNamespace(
        is_local=True,
        norm1=torch.ones(8),
        qkv=torch.ones(8, 8),
        o=torch.ones(8, 8),
        post_attn_norm=torch.ones(8),
        attn_branch=torch.ones(8),
        attn_residual=torch.ones(8),
        norm2=torch.ones(8),
        post_ffn_norm=torch.ones(8),
        ffn_branch=torch.ones(8),
        ffn_residual=torch.ones(8),
        dense_up=torch.ones(8, 8),
        dense_down=torch.ones(8, 8),
    )
    state = {
        "recipe": recipe.RECIPE.name,
        "modeling": modeling,
        "target": target,
        "core": core,
        "layer_weights": layer,
        "step": {"max_seq_len": 8192},
        "captured": False,
        "pos": torch.full((3,), 8191, dtype=torch.int32),
        "metadata": object(),
    }
    embeds = torch.ones(3, 8)
    inputs = InputPack(tensors={"inputs_embeds": embeds}, metadata={}, seed=0)
    return state, inputs


#: The production calls ``stages()`` re-composes, in source order (``chain()`` makes none of
#: them: it calls ``_Target.forward``).
_EXPECTED_CALLS = [
    "ergo_prenorm",
    "ergo_mm",
    "ergo_qk_norm",
    "fused_qk_norm_rope",
    "thop_attention",
    "ergo_mm",
    "tp_sum",
    "ergo_gated_residual",
    "ergo_mm",
    "ergo_relu2",
    "ergo_mm",
    "tp_sum",
    "ergo_gated_residual",
]


def test_chain_calls_the_production_forward():
    torch = pytest.importorskip("torch")
    calls: list = []
    state, inputs = _state(torch, calls)
    handle = ModuleHandle(module=state["core"], state=state, introspection={})
    call = recipe.chain(handle, inputs)
    assert calls == []
    assert call() is not None
    assert calls == ["target.forward"]


def test_stages_cut_the_production_calls_in_order():
    torch = pytest.importorskip("torch")
    calls: list = []
    state, inputs = _state(torch, calls)
    handle = ModuleHandle(module=state["core"], state=state, introspection={})
    staged = recipe.stages(handle, inputs)
    assert tuple(s.name for s in staged) == recipe.RECIPE.stages
    assert calls == _EXPECTED_CALLS
    calls.clear()
    for stage in staged:
        stage.call()
    assert calls == _EXPECTED_CALLS