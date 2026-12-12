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
"""CPU-only tests for the Mistral Large 4 production MoE recipe (``impl=v2_module``)."""

from __future__ import annotations

import csv
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from moduleperf.adapters.base import InputPack, ModuleHandle
from moduleperf.adapters.moe_module import MoeV2ModuleAdapter
from moduleperf.recipes import subgraph
from moduleperf.recipes.production import mistral_large4_moe as recipe
from moduleperf.runner.report import registered_stages

torch = pytest.importorskip("torch", reason="moduleperf recipe construction requires CPU torch")

pytestmark = pytest.mark.cpu_only

_CSV = Path(__file__).resolve().parents[1] / "cases" / "smoke_moe_module.csv"


def _row(**overrides: str) -> dict[str, str]:
    with _CSV.open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["recipe"] == recipe.RECIPE_NAME]
    assert len(rows) == 1
    row = dict(rows[0])
    row.update(overrides)
    return row


def _case(**overrides: str):
    return MoeV2ModuleAdapter().validate_row(_row(**overrides))


# --------------------------------------------------------------------------- registration


def test_recipe_is_registered_as_a_v2_module():
    registered = subgraph.get_recipe("moe", recipe.RECIPE_NAME)
    assert registered is recipe.RECIPE
    assert registered.impl == "v2_module"
    assert registered.module == "moe"
    assert registered.model_core == "mistral_large4"
    assert registered.stages == ("router", "experts")
    assert registered.weight_semantics == "production_loader_synthetic"
    assert recipe.RECIPE_NAME in subgraph.recipes(module="moe")


def test_case_row_specializes_to_the_tp4_production_core():
    case = _case()
    assert case.impl == "v2_module"
    assert case.world_size == 4
    assert case.config["local_num_experts"] == 128
    assert case.config["local_intermediate_size"] == 1536
    assert case.config["shared_intermediate_size"] == 1536
    assert case.workload["num_tokens"] == 4
    assert case.workload["hidden_size"] == 6144
    assert (case.workload["num_experts"], case.workload["top_k"]) == (128, 4)
    assert case.timing["mode"] == "eager"
    assert registered_stages(case) == ["router", "experts"]
    chain = case.provenance["chain"]
    assert chain["chain"].endswith("PrefillTarget._mlp(o, L)")
    assert chain["includes_shared_expert"] is True
    assert "tp all_reduce" in chain["excluded"][0]
    assert case.provenance["recipe"]["weight_semantics"] == "production_loader_synthetic"


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"moe_ep_size": "4", "moe_tp_size": "1", "world_size": "4"}, "moe_ep_size must be 1"),
        ({"world_size": "8", "moe_ep_size": "1", "moe_tp_size": "8"}, "TP4"),
        ({"cuda_graph": "true"}, "eagerly"),
        ({"model": "mistral_large_4_nvfp4__sm_107__tep"}, "mistral_large_4"),
        ({"routing_mode": "uniform"}, "routing_mode=native"),
    ],
)
def test_rows_the_production_core_cannot_run_are_rejected(overrides, match):
    with pytest.raises(ValueError, match=match):
        _case(**overrides)


# --------------------------------------------------------------------------- composition guard

_ML4_MODELING = (
    "tensorrt_llm/_torch/modeling_v2/models/mistral_large4/"
    "mistral_large_4_nvfp4__sm_107__tp/modeling.py"
)


def test_production_moe_runs_the_calls_stages_recompose(production_source):
    assert recipe._MODELING.replace(".", "/") + ".py" == _ML4_MODELING
    assert recipe._WEIGHTS.replace(".", "/") + ".py" == _ML4_MODELING.replace(
        "/modeling.py", "/weights.py"
    )
    recipe.check_composition(production_source(_ML4_MODELING, "PrefillTarget._mlp"))


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("renorm_moe_routing_op(", "renorm_moe_routing_op_v2("),
        ("fp4_quantize(", "fp4_quantize_v2("),
        ("fp4_block_scale_moe_runner(", "fp4_block_scale_moe_runner_v2("),
        ("cublas_mm(", "cublas_mm_v2("),
    ],
)
def test_check_composition_fails_when_production_changes(production_source, old, new):
    source = production_source(_ML4_MODELING, "PrefillTarget._mlp")
    assert old in source
    with pytest.raises(RuntimeError, match="production PrefillTarget._mlp calls"):
        recipe.check_composition(source.replace(old, new, 1))


# --------------------------------------------------------------------------- call wiring


def _fake_modeling(events: list) -> types.ModuleType:
    m = types.ModuleType("fake_ml4_modeling")
    m._NVFP4_SF_VEC = 16
    m._NVFP4_SF_LINEAR = False
    m._MOE_ROUTING_METHOD = 1
    m._MOE_ACT_SWIGLU = 0

    def cublas_mm(x, weight, bias, dtype):
        events.append(("cublas_mm", dtype))
        return "logits"

    def renorm(logits, topk, out_dtype):
        events.append(("renorm", logits, topk, out_dtype))
        return "ids", "weights"

    def silu(x):
        events.append(("silu", x))
        return "act"

    def quantize(x, scale, vec, ue8m0, swizzled):
        events.append(("quantize", vec, ue8m0, swizzled))
        return torch.zeros(4, 16), torch.zeros(4, 4, dtype=torch.float8_e4m3fn)

    def runner(*args, topk_weights=None, topk_ids=None, **kwargs):
        events.append(("runner", topk_weights, topk_ids, kwargs["tune_max_num_tokens"]))
        return [torch.zeros(4, 16)]

    m.cublas_mm = cublas_mm
    m.renorm_moe_routing_op = renorm
    m.flashinfer_silu_and_mul = silu
    m.fp4_quantize = quantize
    m.fp4_block_scale_moe_runner = runner
    return m


def _fake_handle(events: list, modeling: types.ModuleType) -> tuple[ModuleHandle, InputPack]:
    class Target:
        def __init__(self):
            self.core = SimpleNamespace(
                topk=4,
                num_experts=128,
                moe_inter=1536,
                expert_offset=0,
                local_experts=128,
                max_num_tokens=32768,
            )

        def _linear_fp8(self, x, w, ws):
            events.append(("_linear_fp8", w))
            return torch.zeros(4, 16)

        def _mlp(self, x, layer):
            events.append(("_mlp", tuple(x.shape)))
            return torch.zeros(4, 16)

    target = Target()
    layer = SimpleNamespace(
        moe=SimpleNamespace(
            router="router",
            gscale="gscale",
            fc1_w="fc1_w",
            fc1_s="fc1_s",
            fc2_w="fc2_w",
            fc2_s="fc2_s",
            out1="out1",
            out1_gate="out1_gate",
            out2="out2",
        ),
        mlp_gu="mlp_gu",
        mlp_gu_s="mlp_gu_s",
        mlp_dn="mlp_dn",
        mlp_dn_s="mlp_dn_s",
    )
    handle = ModuleHandle(
        module=target,
        state={"target": target, "layer": layer, "core": target.core},
        introspection={"op_name": recipe.RECIPE_NAME},
    )
    x = torch.zeros(4, 16, dtype=torch.bfloat16)
    return handle, InputPack(tensors={"x": x}, metadata={}, seed=0)


def test_chain_is_the_production_mlp(monkeypatch):
    events: list = []
    modeling = _fake_modeling(events)
    monkeypatch.setitem(sys.modules, recipe._MODELING, modeling)
    handle, inputs = _fake_handle(events, modeling)
    call = recipe.chain(handle, inputs)
    assert events == []
    out = call()
    assert tuple(out.shape) == (4, 16)
    assert events == [("_mlp", (4, 16))]


def test_stages_call_the_production_steps_on_prestaged_router(monkeypatch):
    events: list = []
    modeling = _fake_modeling(events)
    monkeypatch.setitem(sys.modules, recipe._MODELING, modeling)
    handle, inputs = _fake_handle(events, modeling)
    staged = recipe.stages(handle, inputs)
    assert tuple(s.name for s in staged) == ("router", "experts")
    # Prestaged: the router GEMM and routing.
    assert events == [("cublas_mm", torch.float32), ("renorm", "logits", 4, torch.bfloat16)]
    events.clear()
    staged[0].call()
    assert events == [("cublas_mm", torch.float32), ("renorm", "logits", 4, torch.bfloat16)]
    events.clear()
    out = staged[1].call()
    assert tuple(out.shape) == (4, 16)
    assert [e[0] for e in events] == [
        "_linear_fp8",
        "silu",
        "_linear_fp8",
        "quantize",
        "runner",
    ]
    # The runner gets the prestaged routing and the production constants.
    assert events[3] == ("quantize", 16, False, False)
    assert events[4][1:] == ("weights", "ids", 32768)


# --------------------------------------------------------------------------- synthetic weights


def test_fill_moe_weights_feeds_the_production_layouts(monkeypatch):
    """``_fill_moe_weights`` fills the declared shapes and runs the production layout functions."""
    import torch.nn as nn

    calls: list = []

    wt = types.ModuleType("fake_ml4_weight_table")

    def layout(name):
        def fn(t):
            calls.append((name, tuple(t.shape)))
            return t

        return fn

    wt.fc1_codes = layout("fc1_codes")
    wt.fc1_scales = layout("fc1_scales")
    wt.fc2_codes = layout("fc2_codes")
    wt.fc2_scales = layout("fc2_scales")

    def block_sf(s, core):
        n, k = s.shape[0] * 128, s.shape[2] * 128
        calls.append(("block_sf", tuple(s.shape)))
        return torch.zeros(-(-k // 512), n, dtype=torch.int32)

    wt.block_sf = block_sf
    monkeypatch.setitem(sys.modules, recipe._WT, wt)

    E, inter, H = 1, 64, 128
    shared_inter = 128
    p = f"l{recipe.MOE_LAYER}_"
    core = SimpleNamespace(local_experts=E, moe_inter=inter, hidden=H)
    core.w = nn.ParameterDict(
        {
            p + "router": nn.Parameter(
                torch.empty(E, H, dtype=torch.bfloat16), requires_grad=False
            ),
            p + "fc1_w": nn.Parameter(
                torch.empty(E, 2 * inter, H // 2, dtype=torch.uint8), requires_grad=False
            ),
            p + "fc1_s": nn.Parameter(
                torch.empty(E, 2 * inter, H // 16, dtype=torch.float8_e4m3fn), requires_grad=False
            ),
            p + "fc2_w": nn.Parameter(
                torch.empty(E, H, inter // 2, dtype=torch.uint8), requires_grad=False
            ),
            p + "fc2_s": nn.Parameter(
                torch.empty(E, H, inter // 16, dtype=torch.float8_e4m3fn), requires_grad=False
            ),
            p + "isc1": nn.Parameter(torch.empty(1), requires_grad=False),
            p + "isc2": nn.Parameter(torch.empty(1), requires_grad=False),
            p + "ws2_13": nn.Parameter(torch.empty(E), requires_grad=False),
            p + "ws2_2": nn.Parameter(torch.empty(E), requires_grad=False),
            p + "mlp_gu": nn.Parameter(
                torch.empty(2 * shared_inter, H, dtype=torch.float8_e4m3fn), requires_grad=False
            ),
            p + "mlp_gu_s": nn.Parameter(
                torch.empty(1, 2 * shared_inter, dtype=torch.int32), requires_grad=False
            ),
            p + "mlp_dn": nn.Parameter(
                torch.empty(H, shared_inter, dtype=torch.float8_e4m3fn), requires_grad=False
            ),
            p + "mlp_dn_s": nn.Parameter(torch.empty(1, H, dtype=torch.int32), requires_grad=False),
        }
    )

    shapes = recipe._fill_moe_weights(core, recipe.MOE_LAYER, seed=7, device="cpu")

    assert shapes["router"] == (E, H)
    assert shapes["fc1_w"] == (E, 2 * inter, H // 2)
    assert shapes["fc2_s"] == (E, H, inter // 16)
    assert shapes["shared_intermediate_size"] == shared_inter
    assert [c[0] for c in calls] == [
        "fc1_codes",
        "fc1_scales",
        "fc2_codes",
        "fc2_scales",
        "block_sf",
        "block_sf",
    ]
    assert calls[0][1] == (2 * inter, H // 2)
    assert calls[1][1] == (2 * inter, H // 16)
    assert calls[2][1] == (H, inter // 2)
    assert calls[3][1] == (H, inter // 16)
    assert core.w[p + "router"].data.dtype == torch.bfloat16
    assert core.w[p + "mlp_gu"].data.dtype == torch.float8_e4m3fn
    assert core.w[p + "isc1"].data.dtype == torch.float32
