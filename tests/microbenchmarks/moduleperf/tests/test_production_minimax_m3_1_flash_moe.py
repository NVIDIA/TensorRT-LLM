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
"""CPU-only tests for the MiniMax-M3.1 Flash production-module MoE recipe (``impl=v2_module``)."""

from __future__ import annotations

import csv
import sys
import types
from pathlib import Path

import pytest
from moduleperf.adapters.base import InputPack, ModuleAdapterSkip, ModuleHandle
from moduleperf.adapters.moe_module import MoeV2ModuleAdapter
from moduleperf.adapters.registry import create_adapter_for_impl
from moduleperf.recipes.production import minimax_m3_1_flash_moe as recipe
from moduleperf.recipes.subgraph import ChainStage, get_recipe
from moduleperf.runner.report import registered_stages
from moduleperf.specs import RunContext

torch = pytest.importorskip("torch", reason="moduleperf recipe construction requires CPU torch")

pytestmark = pytest.mark.cpu_only

_CSV = Path(__file__).resolve().parents[1] / "cases" / "smoke_moe_module.csv"


def _row(**overrides: str) -> dict[str, str]:
    with _CSV.open(newline="") as handle:
        row = dict(
            next(
                r for r in csv.DictReader(handle) if r["recipe"] == "minimax_m3_1_flash_moe_module"
            )
        )
    row.update(overrides)
    return row


def test_recipe_is_registered_as_production_module():
    registered = get_recipe("moe", recipe.RECIPE_NAME)
    assert registered is recipe.RECIPE
    assert registered.impl == "v2_module"
    assert registered.module == "moe"
    assert registered.model_core == "minimax_m3"
    assert registered.weight_semantics == "production_loader_synthetic"
    assert registered.stages == ("engine",)
    assert recipe.QUANT == "NVFP4"


def test_production_row_validates_with_real_tp4_geometry():
    case = MoeV2ModuleAdapter().validate_row(_row())
    assert case.impl == "v2_module"
    assert case.world_size == 4
    assert case.config["local_intermediate_size"] == 768
    assert case.config["local_num_experts"] == 128
    assert case.workload["hidden_size"] == 6144 and case.workload["top_k"] == 4
    assert case.provenance["recipe"]["weight_semantics"] == "production_loader_synthetic"
    assert registered_stages(case) == ["engine"]


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"world_size": "1", "simulated_parallel": "true"}, "world_size=4"),
        ({"simulated_parallel": "true"}, "simulated_parallel"),
        ({"moe_ep_size": "2", "moe_tp_size": "2"}, "moe_ep_size must be 1"),
        ({"num_tokens": "9"}, "decode engine rows"),
        ({"routing_mode": "uniform"}, "routing_mode=native"),
    ],
)
def test_production_row_rejects_unsupported_layouts(overrides, match):
    with pytest.raises(ValueError, match=match):
        MoeV2ModuleAdapter().validate_row(_row(**overrides))


def _handle(events: list, x, engine="engine"):
    class FakeTarget:
        def _moe(self, i, h, *, return_parts, do_finalize=True, push=None):
            events.append(("moe", i, return_parts, push))
            assert h is x
            return torch.ones_like(h), None, False, False

    class FakeCore:
        def engine(self, i, rows, shared):
            events.append(("engine_lookup", i, rows, shared))
            return engine

    def m3_moe_engine(h, eng, residual, arp):
        events.append(("m3_moe_engine", eng, residual, arp))
        assert h is x
        return torch.zeros_like(h)

    module = types.SimpleNamespace(
        core=FakeCore(), target=FakeTarget(), layer=0, m3_moe_engine=m3_moe_engine
    )
    return ModuleHandle(module=module, state={}, introspection={}), InputPack(
        tensors={"x": x}, metadata={}, seed=0
    )


def test_chain_is_the_production_decode_moe_without_its_push():
    events: list = []
    x = torch.zeros(4, 6144, dtype=torch.bfloat16)
    handle, inputs = _handle(events, x)
    out = recipe.chain(handle, inputs)()
    assert events == [("moe", 0, False, None)]
    assert torch.equal(out, torch.ones_like(x))


def test_the_stage_is_the_production_engine_launch_the_chain_takes():
    events: list = []
    x = torch.zeros(4, 6144, dtype=torch.bfloat16)
    handle, inputs = _handle(events, x)
    stages = recipe.stages(handle, inputs)
    assert [s.name for s in stages] == list(recipe.RECIPE.stages) == ["engine"]
    assert all(isinstance(s, ChainStage) for s in stages)
    assert events == [("engine_lookup", 0, 4, True)], "stages() resolves the engine once"
    events.clear()
    stages[0].call()
    assert events == [("m3_moe_engine", "engine", None, None)]


def test_stages_fail_loudly_without_a_built_engine():
    x = torch.zeros(4, 6144, dtype=torch.bfloat16)
    handle, inputs = _handle([], x, engine=None)
    with pytest.raises(RuntimeError, match="no 4-row MoE engine"):
        recipe.stages(handle, inputs)


_M31_MODELING = (
    "tensorrt_llm/_torch/modeling_v2/models/minimax_m3/"
    "minimax_m3_1_flash_nvfp4__sm_107__tp4/modeling.py"
)


def test_production_moe_launches_the_engine_the_stage_times(production_source):
    recipe.check_composition(production_source(_M31_MODELING, "DecodeTarget._moe"))


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("folded = m3_moe_engine(", "folded = m31_moe_engine("),
        ("engine = core.engine(", "engine = core.moe_engine("),
    ],
)
def test_check_composition_fails_when_the_engine_path_changes(production_source, old, new):
    source = production_source(_M31_MODELING, "DecodeTarget._moe")
    assert old in source
    with pytest.raises(RuntimeError, match="production DecodeTarget._moe calls"):
        recipe.check_composition(source.replace(old, new, 1))


def _fake_cuda_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    mapping_mod = types.ModuleType("tensorrt_llm.mapping")
    mapping_mod.Mapping = lambda **kwargs: types.SimpleNamespace(**kwargs)
    monkeypatch.setitem(sys.modules, "tensorrt_llm", types.ModuleType("tensorrt_llm"))
    monkeypatch.setitem(sys.modules, "tensorrt_llm.mapping", mapping_mod)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)


def _fake_runtime(monkeypatch, engine):
    """Fake the CUDA calls, the TRT-LLM Mapping and the production modeling module of ``build``."""
    _fake_cuda_mapping(monkeypatch)
    built: list = []

    class FakeCore:
        moe_inter = 768

        def __init__(self, mapping):
            self.mapping = mapping
            self.moe_engines: dict = {}
            self.w = {"l0_router": torch.zeros(128, 6144)}

        def _build_engine_agreed(self, i, num_tokens):
            built.append((i, num_tokens))
            return engine

    holders: list = []

    def build_holder(*, mapping, device, seed):
        holders.append(FakeCore(mapping))
        return holders[-1]

    def decode_target(core):
        return ("target", core)

    decode_target._moe = lambda: None
    modeling = types.SimpleNamespace(
        DecodeTarget=decode_target,
        m3_moe_engine=object(),
        TP4_MOE_ENGINE_PATH="m31_tp4_moe_engine",
        MOE_ENGINE=types.SimpleNamespace(path="m3_moe"),
        m31_tp4_moe_engine=types.SimpleNamespace(is_engine=lambda e: False),
    )
    monkeypatch.setattr(recipe, "build_holder", build_holder)
    monkeypatch.setattr(recipe, "_import", lambda name: modeling)
    monkeypatch.setattr(recipe, "check_composition", lambda source: built.append("composition"))
    return built, holders


def _run(rank: int = 1):
    adapter = MoeV2ModuleAdapter()
    case = adapter.validate_row(_row())
    run = next(iter(adapter.expand(case)))
    ctx = types.SimpleNamespace(rank=rank, world_size=4, device="cpu", random_seed=3)
    return run, ctx


def test_build_agrees_the_production_engine_for_the_row_count(monkeypatch):
    engine = object()
    built, holders = _fake_runtime(monkeypatch, engine)
    run, ctx = _run(rank=1)
    handle = recipe.build(run, ctx)
    (core,) = holders
    assert built == [(recipe.LAYER, 4), "composition"]
    assert core.moe_engines[recipe.LAYER] == {(4, True, True): engine}
    assert core.mapping.tp_size == 4 and core.mapping.rank == 1 and core.mapping.moe_ep_size == 1
    assert handle.module.target == ("target", core)
    assert handle.introspection["engine"] == "m3_moe"
    assert handle.introspection["parallel_mapping"]["tp_rank"] == 1


def _adapter_build(impl: str) -> ModuleHandle:
    row = _row()
    if impl == "v2_faked":
        with (_CSV.parent / "faked" / "minimax_m3_1_flash_moe.csv").open(newline="") as handle:
            row = next(csv.DictReader(handle))
    adapter = create_adapter_for_impl("moe", impl)
    (run,) = adapter.expand(adapter.validate_row(row))
    ctx = RunContext(0, 4, "cpu", torch.bfloat16, 3, "subprocess", "", {})
    return adapter.build(run, ctx)


@pytest.mark.parametrize("missing", [recipe._MODELING, recipe._PKG], ids=["target", "parent"])
def test_missing_target_in_real_fixture_is_a_skip_for_both_adapters(
    monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    _fake_cuda_mapping(monkeypatch)

    def import_missing(name: str) -> types.ModuleType:
        assert name == recipe._MODELING
        raise ModuleNotFoundError(f"No module named {missing!r}", name=missing)

    monkeypatch.setattr(recipe, "_import", import_missing)
    for impl in ("v2_module", "v2_faked"):
        with pytest.raises(ModuleAdapterSkip, match="version_incompatible:ModuleNotFoundError"):
            _adapter_build(impl)


@pytest.mark.parametrize("missing_dependency", [False, True], ids=["seam", "dependency"])
def test_present_target_fixture_drift_fails_faked_adapter(
    monkeypatch: pytest.MonkeyPatch, missing_dependency: bool
) -> None:
    _fake_cuda_mapping(monkeypatch)

    def import_changed(name: str) -> types.ModuleType:
        module = types.ModuleType(name)
        if name == recipe._MODELING and missing_dependency:
            raise ModuleNotFoundError(
                "No module named 'native_dependency'", name="native_dependency"
            )
        if name == recipe._WEIGHTS:
            module.MODEL_WEIGHTS = object()
        return module  # Present modeling module no longer exports MiniMaxM3Tp4ModelingV2.

    monkeypatch.setattr(recipe, "_import", import_changed)
    detail = "native_dependency" if missing_dependency else "MiniMaxM3Tp4ModelingV2"
    with pytest.raises(
        RuntimeError, match=f"version_incompatible:CompositionMismatch:.*{detail}"
    ) as error:
        _adapter_build("v2_faked")
    assert not isinstance(error.value, ModuleAdapterSkip)


def test_build_fails_loudly_when_the_engine_is_not_built(monkeypatch):
    _fake_runtime(monkeypatch, None)
    run, ctx = _run()
    with pytest.raises(RuntimeError, match="failed to build"):
        recipe.build(run, ctx)


@pytest.mark.parametrize(
    ("leaf", "shape", "dtype"),
    [
        ("gate.weight", (128, 6144), torch.float32),
        ("e_score_correction_bias", (128,), torch.float32),
        ("shared_experts.gate_proj.weight", (3072, 6144), torch.float8_e4m3fn),
        ("shared_experts.gate_proj.weight_scale_inv", (3072, 192), torch.uint8),
        ("shared_experts.down_proj.weight", (6144, 3072), torch.float8_e4m3fn),
        ("shared_experts.down_proj.weight_scale_inv", (6144, 96), torch.uint8),
        ("experts.7.w1.weight_packed", (3072, 3072), torch.uint8),
        ("experts.7.w3.weight_scale", (3072, 384), torch.float8_e4m3fn),
        ("experts.7.w2.weight_packed", (6144, 1536), torch.uint8),
        ("experts.7.w2.weight_scale", (6144, 192), torch.float8_e4m3fn),
        ("experts.7.w1.input_global_scale", (), torch.float32),
        ("experts.7.w2.weight_global_scale", (), torch.float32),
    ],
)
def test_synthetic_checkpoint_tensors_have_the_hf_layout(leaf, shape, dtype):
    key = f"language_model.model.layers.0.block_sparse_moe.{leaf}"
    t = recipe._synthetic_tensor(key, 1, recipe.PRETRAINED_CONFIG, "cpu")
    assert tuple(t.shape) == shape and t.dtype == dtype
    assert torch.isfinite(t.float()).all()
    again = recipe._synthetic_tensor(key, 1, recipe.PRETRAINED_CONFIG, "cpu")
    assert torch.equal(t.float(), again.float())


def test_moe_entries_select_only_the_moe_layer():
    def moe_layers(d):
        return [0]

    def other_layers(d):
        return [0]

    family = types.SimpleNamespace(_moe_layers=moe_layers)
    entries = [
        types.SimpleNamespace(name="router", layers=moe_layers),
        types.SimpleNamespace(name="in_norm", layers=other_layers),
        types.SimpleNamespace(name="e_w31", layers=moe_layers),
    ]
    table = types.SimpleNamespace(
        WEIGHTS=entries, _targets=lambda entry, d: [(f"l0_{entry.name}", 0)]
    )
    keys = [key for key, _ in recipe._moe_entries(table, family, None)]
    assert keys == ["l0_router", "l0_e_w31"]
