# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only regression tests for the P0 V2 MoE recipes and adapters."""

from __future__ import annotations

import contextlib
import csv
import importlib.util
import sys
import types
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from moduleperf.adapters.moe_op import (
    MoeV2OpAdapter,
    _fallback_make_candidate_id,
    _fallback_requested_config_for_case,
    _fallback_short_config_hash,
    _fallback_stable_seed,
)
from moduleperf.adapters.moe_subgraph import MoeV2SubgraphAdapter
from moduleperf.recipes import moe_v1_models, v2_inkling2_moe, v2_moe_fp4

try:
    from moduleperf.inputs.synthetic import input_seed, stable_seed
    from moduleperf.specs import requested_config_for_case, short_config_hash
except ModuleNotFoundError as exc:
    if exc.name not in {"moduleperf.inputs", "moduleperf.inputs.synthetic", "moduleperf.specs"}:
        raise

    def input_seed(candidate_id, random_seed, *, rank=0):
        return _fallback_stable_seed("moduleperf-input", candidate_id, int(random_seed), int(rank))

    stable_seed = _fallback_stable_seed
    requested_config_for_case = _fallback_requested_config_for_case
    short_config_hash = _fallback_short_config_hash

torch = pytest.importorskip("torch", reason="moduleperf recipe construction requires CPU torch")

pytestmark = pytest.mark.cpu_only


_FP4_OP_MODULE = "tensorrt_llm._torch.modeling_v2.catalog.moe.fp4_block_scale_moe_runner"
_INKLING_EXPERTS_MODULE = (
    "tensorrt_llm._torch.modeling_v2.models.inkling2.ops.moe.inkling2_nvfp4_experts"
)
_INKLING_ROUTER_MODULE = "tensorrt_llm._torch.modeling_v2.models.inkling2.ops.moe.inkling2_router"


def _random_bytes(shape: tuple[int, ...], seed: int):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(0, 256, shape, dtype=torch.uint8, generator=generator)


def _smoke_rows() -> list[dict[str, str]]:
    path = Path(__file__).resolve().parents[1] / "cases" / "smoke_moe.csv"
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _small_fp4_row(**overrides: str) -> dict[str, str]:
    row = dict(_smoke_rows()[0])
    row.update(
        {
            "model": "fp4_block_scale_test_h256_i128_e8_k2",
            "num_tokens": "8",
            "expert_pattern": "random",
            "moe_ep_size": "4",
            "moe_tp_size": "1",
        }
    )
    row.update(overrides)
    return row


def _small_inkling_geometry() -> v2_inkling2_moe.Inkling2MoeGeometry:
    return v2_inkling2_moe.Inkling2MoeGeometry(
        key="inkling2_cpu_test_h128_i64_e4_k2",
        hidden_size=128,
        intermediate_size=64,
        num_experts=4,
        top_k=2,
        route_scale=8.0,
        gate_softcap=4.0,
        up_softcap=25.0,
        default_ep_size=4,
        geometry_source="CPU regression geometry satisfying inkling2_nvfp4/v1 alignments",
    )


def _small_inkling_row(**overrides: str) -> dict[str, str]:
    row = dict(
        next(
            row
            for row in _smoke_rows()
            if row["case_id"] == "moe__inkling2_router_experts_nvfp4__ep4_rank0_t64__moe__time"
        )
    )
    row.update(
        {
            "model": "inkling2_cpu_test_h128_i64_e4_k2",
            "num_tokens": "8",
            "moe_ep_size": "4",
            "moe_tp_size": "1",
        }
    )
    row.update(overrides)
    return row


def _ctx(random_seed: int) -> SimpleNamespace:
    return SimpleNamespace(rank=0, world_size=1, device="cpu", random_seed=random_seed)


def _install_fake_fp4_op(monkeypatch: pytest.MonkeyPatch, calls: list[dict]) -> None:
    module = types.ModuleType(_FP4_OP_MODULE)
    module.ACT_TYPE_SWIGLU = 0

    def fp4_block_scale_moe_runner(**kwargs):
        calls.append(kwargs)
        hidden = kwargs["hidden_states"]
        rows, packed_width = hidden.shape
        return [torch.zeros((rows, packed_width * 2), dtype=torch.bfloat16)]

    module.fp4_block_scale_moe_runner = fp4_block_scale_moe_runner
    monkeypatch.setitem(sys.modules, _FP4_OP_MODULE, module)


def _install_inkling2_layout_module(monkeypatch: pytest.MonkeyPatch):
    """Load the production Inkling2 experts file with only its catalog dependency stubbed."""
    catalog_name = "tensorrt_llm._torch.modeling_v2.catalog._op"
    catalog = types.ModuleType(catalog_name)

    class Arch:
        SM_103 = "sm103"

    class Cell:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class OpWrapper:
        pass

    catalog.Arch = Arch
    catalog.Cell = Cell
    catalog.OpWrapper = OpWrapper
    catalog.true_fp32_matmul = contextlib.nullcontext
    monkeypatch.setitem(sys.modules, catalog_name, catalog)

    path = (
        Path(__file__).resolve().parents[4]
        / "tensorrt_llm"
        / "_torch"
        / "modeling_v2"
        / "models"
        / "inkling2"
        / "ops"
        / "moe"
        / "inkling2_nvfp4_experts.py"
    )
    spec = importlib.util.spec_from_file_location(_INKLING_EXPERTS_MODULE, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, _INKLING_EXPERTS_MODULE, module)
    spec.loader.exec_module(module)
    return module


def _install_fake_inkling_router(monkeypatch: pytest.MonkeyPatch, router) -> None:
    module = types.ModuleType(_INKLING_ROUTER_MODULE)
    module.inkling2_router = router
    monkeypatch.setitem(sys.modules, _INKLING_ROUTER_MODULE, module)


def _install_fake_nvfp4_quantize(monkeypatch: pytest.MonkeyPatch, calls: list) -> None:
    module = types.ModuleType("flashinfer")

    class SfLayout:
        layout_linear = "linear"

    def nvfp4_quantize(*args, **kwargs):
        calls.append((args, kwargs))
        return "values", "scales", "per_token"

    module.SfLayout = SfLayout
    module.nvfp4_quantize = nvfp4_quantize
    monkeypatch.setitem(sys.modules, "flashinfer", module)


def _small_inkling_case(monkeypatch: pytest.MonkeyPatch):
    geometry = _small_inkling_geometry()
    monkeypatch.setitem(
        v2_inkling2_moe.INKLING2_MODEL_GEOMETRIES,
        geometry.key,
        geometry,
    )
    adapter = MoeV2SubgraphAdapter()
    case = adapter.validate_row(_small_inkling_row())
    run = next(iter(adapter.expand(case)))
    return adapter, case, run, geometry


def test_candidate_identity_ignores_harness_control_knobs():
    adapter = MoeV2OpAdapter()
    case = adapter.validate_row(_small_fp4_row())
    run = next(iter(adapter.expand(case)))

    changed = adapter.validate_row(
        _small_fp4_row(isolation="inproc", max_configs="9", time_budget_minutes="7.5")
    )
    changed_run = next(iter(adapter.expand(changed)))

    assert "isolation" not in run.requested_config
    assert "search" not in run.requested_config
    assert "max_configs" not in run.requested_config
    assert "time_budget_minutes" not in run.requested_config
    assert run.requested_config == requested_config_for_case(case)
    assert run.candidate_id == changed_run.candidate_id
    assert run.requested_config == changed_run.requested_config
    assert short_config_hash(run.requested_config) in run.candidate_id


def test_preintegration_fallback_matches_core_seed_and_id_contract():
    adapter = MoeV2OpAdapter()
    case = adapter.validate_row(_small_fp4_row())
    run = next(iter(adapter.expand(case)))

    assert _fallback_requested_config_for_case(case) == requested_config_for_case(case)
    identity_case = replace(case, model="fp4_block_scale_moe_runner")
    assert _fallback_make_candidate_id(identity_case, run.requested_config) == run.candidate_id
    assert _fallback_stable_seed("moduleperf-weight", run.candidate_id, 11, "fp4_weights") == (
        stable_seed("moduleperf-weight", run.candidate_id, 11, "fp4_weights")
    )
    assert _fallback_stable_seed("moduleperf-input", run.candidate_id, 11, 0) == input_seed(
        run.candidate_id, 11, rank=0
    )


def test_subgraph_candidate_identity_displays_measured_chain(monkeypatch):
    _, _, run, _ = _small_inkling_case(monkeypatch)
    assert run.candidate_id.startswith(
        "moe__v2_subgraph__inkling2_router_experts_nvfp4__ws1__tok8__"
    )
    assert run.candidate_id.endswith("__time")
    assert "isolation" not in run.requested_config


def test_fp4_permutation_and_scale_swizzle_placement():
    block = v2_moe_fp4.block32_perm_indices(32)
    assert block[:8] == [0, 4, 8, 12, 16, 20, 24, 28]
    assert block[8:16] == [1, 5, 9, 13, 17, 21, 25, 29]
    interleave = v2_moe_fp4.interleave_up_gate_perm_indices(4)
    assert interleave == [0, 2, 1, 3]
    interleave32 = v2_moe_fp4.interleave_up_gate_perm_indices(32)
    block32 = v2_moe_fp4.block32_perm_indices(32)
    assert v2_moe_fp4.fc1_perm_indices(32) == [interleave32[block32[row]] for row in range(32)]

    rows, cols = 128, 4
    linear = _random_bytes((1, rows, cols), seed=30)
    swizzled = v2_moe_fp4._swizzle_scales_torch(linear)
    flat = swizzled.reshape(-1)
    for row, col in ((0, 0), (1, 0), (31, 3), (32, 0), (127, 3)):
        index = v2_moe_fp4.swizzled_scale_flat_index(row, col, rows, cols)
        assert flat[index] == linear[0, row, col]


def test_fp4_prepare_fc1_fc2_gather_rows_before_scale_swizzle():
    rows = 128
    packed = _random_bytes((1, rows, 2), seed=31)
    scales = _random_bytes((1, rows, 4), seed=32)

    fc1_weights, fc1_scales = v2_moe_fp4.prepare_fc1(packed, scales)
    fc1_perm = torch.tensor(v2_moe_fp4.fc1_perm_indices(rows), dtype=torch.long)
    assert torch.equal(fc1_weights, torch.index_select(packed, 1, fc1_perm))
    gathered = torch.index_select(scales, 1, fc1_perm)
    assert torch.equal(
        fc1_scales.view(torch.uint8),
        v2_moe_fp4._swizzle_scales_torch(gathered),
    )

    fc2_weights, fc2_scales = v2_moe_fp4.prepare_fc2(packed, scales)
    fc2_perm = torch.tensor(v2_moe_fp4.block32_perm_indices(rows), dtype=torch.long)
    assert torch.equal(fc2_weights, torch.index_select(packed, 1, fc2_perm))
    gathered = torch.index_select(scales, 1, fc2_perm)
    assert torch.equal(
        fc2_scales.view(torch.uint8),
        v2_moe_fp4._swizzle_scales_torch(gathered),
    )


def test_fp4_weight_shapes_dtypes_contiguity_determinism_and_scalars():
    geometry = v2_moe_fp4.get_geometry("fp4_block_scale_test_h256_i128_e8_k2")
    kwargs = dict(
        geometry=geometry,
        local_num_experts=2,
        local_expert_offset=0,
        moe_tp_size=1,
        tp_rank=0,
        device="cpu",
    )
    first = v2_moe_fp4.build_weights(seed=123, **kwargs)
    second = v2_moe_fp4.build_weights(seed=123, **kwargs)
    different = v2_moe_fp4.build_weights(seed=124, **kwargs)

    assert first["gemm1_weights"].shape == (2, 256, 128)
    assert first["gemm1_weights_scale"].shape == (2, 256, 16)
    assert first["gemm2_weights"].shape == (2, 256, 64)
    assert first["gemm2_weights_scale"].shape == (2, 256, 8)
    assert first["gemm1_weights"].dtype == torch.uint8
    assert first["gemm2_weights"].dtype == torch.uint8
    assert first["gemm1_weights_scale"].dtype == torch.float8_e4m3fn
    assert first["gemm2_weights_scale"].dtype == torch.float8_e4m3fn
    for name in ("gemm1_weights", "gemm1_weights_scale", "gemm2_weights", "gemm2_weights_scale"):
        assert first[name].is_contiguous()
        assert torch.equal(first[name], second[name])
    assert not torch.equal(first["gemm1_weights"], different["gemm1_weights"])

    scalars = v2_moe_fp4.build_scalars(
        local_num_experts=2,
        activation_global_scale=8.0,
        fc2_global_scale=0.5,
        device="cpu",
    )
    assert [tensor.dtype for tensor in scalars] == [torch.float32] * 3
    assert scalars[0].tolist() == pytest.approx([0.0625, 0.0625])
    assert scalars[1].tolist() == pytest.approx([0.125, 0.125])
    assert scalars[2].tolist() == pytest.approx([2.0, 2.0])


def test_fp4_production_geometries_match_bench_presets_and_ep4_layout():
    ep4_windows = {
        "deepseek_v4_1_flash": 96,
        "kimi_k3_1_pro": 224,
        "glm_5_3_flash": 72,
    }
    for key, ep4_window in ep4_windows.items():
        preset = moe_v1_models.get_v1_model_info(key)
        geometry = v2_moe_fp4.get_geometry(key)
        assert geometry.hidden_size == preset.hidden_size
        assert geometry.intermediate_size == preset.intermediate_size
        assert geometry.num_experts == preset.num_experts
        assert geometry.top_k == preset.top_k
        assert geometry.num_experts % 4 == 0
        assert geometry.num_experts // 4 == ep4_window
        assert geometry.geometry_source.startswith("tests/microbenchmarks/bench_moe/specs.py:")
        v2_moe_fp4.validate_layout_geometry(geometry.hidden_size, geometry.intermediate_size)


def test_fp4_activation_topk_fixed_ids_and_determinism():
    hidden, scale = v2_moe_fp4.make_activation(num_tokens=4, hidden_size=256, seed=7, device="cpu")
    hidden_repeat, scale_repeat = v2_moe_fp4.make_activation(
        num_tokens=4, hidden_size=256, seed=7, device="cpu"
    )
    assert hidden.shape == (4, 128)
    assert scale.shape == (4 * 16,)
    assert hidden.dtype == torch.uint8
    assert scale.dtype == torch.float8_e4m3fn
    assert hidden.is_contiguous() and scale.is_contiguous()
    assert torch.equal(hidden, hidden_repeat)
    assert torch.equal(scale, scale_repeat)

    ids, weights = v2_moe_fp4.make_topk(
        num_tokens=4,
        num_experts=8,
        top_k=2,
        expert_pattern="fixed_ids",
        fixed_ids=[3, 1],
        seed=7,
        device="cpu",
    )
    assert ids.tolist() == [[3, 1]] * 4
    assert ids.dtype == torch.int32
    assert weights.dtype == torch.bfloat16
    assert ids.is_contiguous() and weights.is_contiguous()

    with pytest.raises(ValueError, match="duplicate"):
        v2_moe_fp4.make_topk(
            num_tokens=1,
            num_experts=8,
            top_k=2,
            expert_pattern="fixed_ids",
            fixed_ids=[3, 3],
            seed=7,
            device="cpu",
        )
    with pytest.raises(ValueError, match="outside"):
        v2_moe_fp4.make_topk(
            num_tokens=1,
            num_experts=8,
            top_k=2,
            expert_pattern="fixed_ids",
            fixed_ids=[3, 8],
            seed=7,
            device="cpu",
        )
    with pytest.raises(ValueError, match="recipe-level input distribution"):
        MoeV2OpAdapter().validate_row(_small_fp4_row(expert_pattern="fixed_ids"))


def _build_fp4(monkeypatch: pytest.MonkeyPatch, random_seed: int):
    calls: list[dict] = []
    _install_fake_fp4_op(monkeypatch, calls)
    adapter = MoeV2OpAdapter()
    case = adapter.validate_row(_small_fp4_row())
    run = next(iter(adapter.expand(case)))
    handle = adapter.build(run, _ctx(random_seed))
    inputs = adapter.make_inputs(run, handle, _ctx(random_seed))
    return run, handle, inputs, calls


def test_fp4_run_seed_makes_inputs_and_weights_deterministic(monkeypatch):
    run, handle, inputs, _ = _build_fp4(monkeypatch, 11)
    _, repeat_handle, repeat_inputs, _ = _build_fp4(monkeypatch, 11)
    _, different_handle, different_inputs, _ = _build_fp4(monkeypatch, 22)

    assert inputs.seed == input_seed(run.candidate_id, 11, rank=0)
    assert repeat_inputs.seed == inputs.seed
    assert different_inputs.seed != inputs.seed
    for name in ("hidden_states", "hidden_states_scale", "topk_ids", "topk_weights"):
        assert torch.equal(inputs.tensors[name], repeat_inputs.tensors[name])
    assert not torch.equal(
        inputs.tensors["hidden_states"], different_inputs.tensors["hidden_states"]
    )
    assert not torch.equal(inputs.tensors["topk_ids"], different_inputs.tensors["topk_ids"])
    assert torch.equal(handle.state["gemm1_weights"], repeat_handle.state["gemm1_weights"])
    assert not torch.equal(handle.state["gemm1_weights"], different_handle.state["gemm1_weights"])


def test_fp4_adapter_keyword_order_and_prerouted_contract(monkeypatch):
    run, handle, inputs, calls = _build_fp4(monkeypatch, 11)
    timed = MoeV2OpAdapter().run(handle, inputs)
    output = timed()
    assert output.shape == (8, 256)
    assert len(calls) == 1
    kwargs = calls[0]
    assert list(kwargs) == [
        "routing_logits",
        "routing_bias",
        "hidden_states",
        "hidden_states_scale",
        "gemm1_weights",
        "gemm1_weights_scale",
        "gemm1_bias",
        "gemm1_alpha",
        "gemm1_beta",
        "gemm1_clamp_limit",
        "gemm2_weights",
        "gemm2_weights_scale",
        "gemm2_bias",
        "output1_scale_scalar",
        "output1_scale_gate_scalar",
        "output2_scale_scalar",
        "num_experts",
        "top_k",
        "n_group",
        "topk_group",
        "intermediate_size",
        "local_expert_offset",
        "local_num_experts",
        "routed_scaling_factor",
        "routing_method_type",
        "do_finalize",
        "act_type",
        "topk_weights",
        "topk_ids",
        "tune_max_num_tokens",
        "use_dp",
    ]
    assert kwargs["routing_logits"] is None
    assert kwargs["routing_bias"] is None
    assert kwargs["routing_method_type"] == 1
    assert kwargs["do_finalize"] is True
    assert kwargs["act_type"] == 0
    assert kwargs["local_expert_offset"] == 0
    assert kwargs["local_num_experts"] == 2
    assert kwargs["topk_ids"].dtype == torch.int32
    assert kwargs["topk_weights"].dtype == torch.bfloat16


def test_inkling2_fc1_order_and_scale_swizzle_match_production(monkeypatch):
    production = _install_inkling2_layout_module(monkeypatch)
    order = production.fc1_row_order(64, torch.device("cpu")).tolist()
    assert order == v2_inkling2_moe.fc1_row_order_indices(64)
    assert order[:4] == [1, 3, 5, 7]
    assert order[64:68] == [0, 2, 4, 6]

    rows, cols = 128, 4
    linear = _random_bytes((1, rows, cols), seed=33)
    swizzled = production.swizzle_block_scales(linear)
    flat = swizzled.reshape(-1)
    for row, col in ((0, 0), (1, 0), (31, 3), (32, 0), (127, 3)):
        index = v2_inkling2_moe.swizzled_scale_flat_index(row, col, rows, cols)
        assert flat[index] == linear[0, row, col]
    assert torch.equal(production.unswizzle_block_scales(swizzled), linear)


def test_inkling2_weight_shapes_dtypes_contiguity_and_determinism(monkeypatch):
    _install_inkling2_layout_module(monkeypatch)
    geometry = _small_inkling_geometry()
    router_first = v2_inkling2_moe.build_router_weights(geometry=geometry, seed=5, device="cpu")
    router_repeat = v2_inkling2_moe.build_router_weights(geometry=geometry, seed=5, device="cpu")
    expert_first = v2_inkling2_moe.build_expert_weights(
        geometry=geometry,
        local_num_experts=1,
        local_expert_offset=0,
        seed=6,
        device="cpu",
    )
    expert_repeat = v2_inkling2_moe.build_expert_weights(
        geometry=geometry,
        local_num_experts=1,
        local_expert_offset=0,
        seed=6,
        device="cpu",
    )

    assert router_first["router_weight"].shape == (4, 128)
    assert router_first["router_weight"].dtype == torch.bfloat16
    assert router_first["router_bias"].shape == (4,)
    assert router_first["router_bias"].dtype == torch.float32
    assert expert_first["w13"].shape == (1, 128, 64)
    assert expert_first["w13_sf"].shape == (1, 128, 8)
    assert expert_first["w2"].shape == (1, 128, 32)
    assert expert_first["w2_sf"].shape == (1, 128, 4)
    assert expert_first["w13"].dtype == torch.uint8
    assert expert_first["w13_sf"].dtype == torch.uint8
    assert expert_first["w13_alpha"].dtype == torch.float32
    assert expert_first["w2_alpha"].dtype == torch.float32
    assert expert_first["fc2_scale"].shape == (1,)
    assert expert_first["fc2_scale"][0].item() == pytest.approx(1.0 / (6.0 * 256.0))
    activation_scale = expert_first["activation_global_scale"]
    assert activation_scale.shape == (1,)
    assert activation_scale.dtype == torch.float32
    assert activation_scale.device.type == "cpu"
    assert not activation_scale.is_inference()
    assert activation_scale[0].item() == pytest.approx(1.0 / (6.0 * 256.0))
    for mapping in (router_first, expert_first):
        for tensor in mapping.values():
            assert tensor.is_contiguous()
    for name in ("router_weight", "router_bias"):
        assert torch.equal(router_first[name], router_repeat[name])
    for name in (
        "w13",
        "w13_sf",
        "w13_alpha",
        "w2",
        "w2_sf",
        "w2_alpha",
        "fc2_scale",
        "activation_global_scale",
    ):
        assert torch.equal(expert_first[name], expert_repeat[name])


def test_inkling2_adapter_chain_order_inputs_and_scalar_order(monkeypatch):
    production = _install_inkling2_layout_module(monkeypatch)
    adapter, _, run, geometry = _small_inkling_case(monkeypatch)
    events: list[str] = []
    expert_calls: list[tuple] = []
    quantize_calls: list[tuple] = []
    scales_in_experts: list[object] = []
    _install_fake_nvfp4_quantize(monkeypatch, quantize_calls)
    recipe_marker = object()
    monkeypatch.setattr(production, "recipe", lambda: recipe_marker)
    original_quantize_activations = production.quantize_activations
    original_activation_scale = production.ACT_GLOBAL_SCALE
    routed_ids = torch.tensor([[0, 1]] * 8, dtype=torch.int32)
    routed_weights = torch.full((8, 2), 0.5, dtype=torch.float32)

    def router(x, weight, bias, top_k, route_scale):
        events.append("router")
        assert x.shape == (8, geometry.hidden_size)
        assert weight.shape == (geometry.num_experts, geometry.hidden_size)
        assert bias.shape == (geometry.num_experts,)
        assert top_k == geometry.top_k
        assert route_scale == geometry.route_scale
        return routed_ids, routed_weights

    def experts(*args):
        events.append("experts")
        expert_calls.append(args)
        scales_in_experts.append(production.ACT_GLOBAL_SCALE)
        production.quantize_activations(args[0])
        return torch.zeros_like(args[0])

    monkeypatch.setattr(production, "inkling2_nvfp4_experts", experts)
    _install_fake_inkling_router(monkeypatch, router)

    handle = adapter.build(run, _ctx(11))
    different_weight_handle = adapter.build(run, _ctx(22))
    assert handle.state["router_seed"] != different_weight_handle.state["router_seed"]
    assert handle.state["expert_seed"] != different_weight_handle.state["expert_seed"]
    assert not torch.equal(
        handle.state["router_weight"],
        different_weight_handle.state["router_weight"],
    )
    assert not torch.equal(handle.state["w13"], different_weight_handle.state["w13"])

    inputs = adapter.make_inputs(run, handle, _ctx(11))
    repeat_inputs = adapter.make_inputs(run, handle, _ctx(11))
    different_inputs = adapter.make_inputs(run, handle, _ctx(22))
    output = adapter.run(handle, inputs)()

    assert output.shape == inputs.tensors["x"].shape
    assert events == ["router", "experts"]
    assert len(expert_calls) == 1
    args = expert_calls[0]
    assert args[0] is inputs.tensors["x"]
    assert args[1] is routed_ids
    assert args[2] is routed_weights
    assert args[3] is handle.state["w13"]
    assert args[9] is handle.state["fc2_scale"]
    assert args[10:] == (4, 0, 4.0, 25.0)
    assert len(scales_in_experts) == 1
    assert scales_in_experts[0] is handle.state["activation_global_scale"]
    assert production.ACT_GLOBAL_SCALE is original_activation_scale
    assert production.quantize_activations is original_quantize_activations
    assert len(quantize_calls) == 1
    quantize_args, quantize_kwargs = quantize_calls[0]
    assert quantize_args[0] is inputs.tensors["x"]
    assert quantize_args[1] is handle.state["activation_global_scale"]
    assert quantize_kwargs == {
        "sfLayout": "linear",
        "per_token_activation": True,
        "backend": "cute-dsl",
        "nvfp4_4over6": recipe_marker,
    }
    assert inputs.seed == input_seed(run.candidate_id, 11, rank=0)
    assert torch.equal(inputs.tensors["x"], repeat_inputs.tensors["x"])
    assert not torch.equal(inputs.tensors["x"], different_inputs.tensors["x"])


def test_inkling2_stage_callables_time_router_and_experts_separately(monkeypatch):
    production = _install_inkling2_layout_module(monkeypatch)
    adapter, _, run, _ = _small_inkling_case(monkeypatch)
    events: list[str] = []
    routed = (torch.zeros((8, 2), dtype=torch.int32), torch.full((8, 2), 0.5))

    def router(*args):
        events.append("router")
        return routed

    def experts(*args):
        events.append("experts")
        assert args[1] is routed[0] and args[2] is routed[1]
        return torch.zeros_like(args[0])

    monkeypatch.setattr(production, "inkling2_nvfp4_experts", experts)
    _install_fake_inkling_router(monkeypatch, router)
    handle = adapter.build(run, _ctx(11))
    inputs = adapter.make_inputs(run, handle, _ctx(11))
    stages = adapter.stage_callables(handle, inputs)
    assert [stage.name for stage in stages] == list(v2_inkling2_moe.RECIPE.stages)
    assert events == ["router"]
    stages[1].call()
    assert events == ["router", "experts"]
    stages[0].call()
    assert events == ["router", "experts", "router"]
