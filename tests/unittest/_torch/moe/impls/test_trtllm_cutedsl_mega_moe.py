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

"""MegaMoE CuTe DSL weight loading, input staging, dispatch and tactics."""

from __future__ import annotations

import ast
import dataclasses
import functools
import inspect
import pickle
import sys
import traceback
import types
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Protocol
from unittest.mock import Mock, patch

import cloudpickle
import pytest
import torch
from _torch.moe.megamoe_live_rows_test_utils import (
    _DSV4_SHAPE,
    _FUSED_SHARED,
    _REAL_REQUESTS,
    _REQUESTS,
    _ROWS_PER_REQUEST,
    _SHAPE,
    _WORLD,
    _forward_kernels,
    _megamoe_layer,
    _published_counts,
    requires_blackwell,
)
from _torch.moe.megamoe_staging_test_utils import (
    _garbage,
    staging_backend,  # noqa: F401
)
from _torch.moe.megamoe_ugpu_test_utils import (
    _localized,
    _packed,
    ugpu_env,  # noqa: F401
)
from _torch.moe.quantize_utils import NVFP4QuantizeUtil
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.moe import live_rows
from tensorrt_llm._torch.moe.fused_moe import (
    RenormalizeMoeRoutingMethod,
    SwigluActivation,
    create_moe,
)
from tensorrt_llm._torch.moe.fused_moe.mega_moe import MegaMoECuteDsl
from tensorrt_llm._torch.moe.fused_moe.mega_moe import mega_moe_cute_dsl as mm
from tensorrt_llm._utils import get_sm_version, mpi_rank, mpi_world_size
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

if TYPE_CHECKING:
    from tensorrt_llm._torch.moe.fused_moe.interface import MoEWeightLoadingMode
    from tensorrt_llm._torch.moe.fused_moe.quantization import NVFP4MegaMoECuteDslMethod

needs_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="needs 1 CUDA GPU (initial-load sources are rematerialized on cuda)",
)

NUM_EXPERTS = 4
HIDDEN_SIZE = 256
INTERMEDIATE_SIZE = 64

_STREAMED_PARAMS = ("w3_w1_weight", "w3_w1_weight_scale", "w2_weight", "w2_weight_scale")


def _load_classes() -> tuple[type[MoEWeightLoadingMode], type[NVFP4MegaMoECuteDslMethod]]:
    from tensorrt_llm._torch.moe.fused_moe.interface import MoEWeightLoadingMode
    from tensorrt_llm._torch.moe.fused_moe.quantization import NVFP4MegaMoECuteDslMethod

    return MoEWeightLoadingMode, NVFP4MegaMoECuteDslMethod


class _StreamingMoEModule(nn.Module):
    """Minimal single-rank module for the quant-method load path."""

    def __init__(self, weight_loading_mode: MoEWeightLoadingMode, helper_slots: int = 0) -> None:
        from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

        super().__init__()
        self.quant_config = QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16)
        self.num_experts = NUM_EXPERTS
        self.layer_idx = 0
        self.hidden_size = HIDDEN_SIZE
        self.intermediate_size = INTERMEDIATE_SIZE
        self.is_gated_activation = True
        self.intermediate_size_per_partition = INTERMEDIATE_SIZE
        self.expand_intermediate_size_per_partition = 2 * INTERMEDIATE_SIZE
        self.expert_size_per_partition = NUM_EXPERTS
        self.helper_slots = int(helper_slots)
        self.initial_local_expert_ids = list(range(NUM_EXPERTS))
        self.tp_size = 1
        self.tp_rank = 0
        self.ep_size = 1
        self.ep_rank = 0
        self.dtype = torch.bfloat16
        self.bias = False
        self.weight_loading_mode = weight_loading_mode
        # No EPLB in this test: need_load_shared_weights() must be False.
        self.layer_load_balancer = None

    @property
    def compute_slot_count(self) -> int:
        return int(self.expert_size_per_partition) + self.helper_slots

    def _add_raw_shared_weights_for_unmap(self, weight_tensors: list[torch.Tensor]) -> None:
        # Only forwards to the dynamic load balancer in production; no-op here.
        del weight_tensors


class _SentinelAlphaMoEModule(_StreamingMoEModule):
    def __init__(self, weight_loading_mode: MoEWeightLoadingMode, helper_slots: int) -> None:
        super().__init__(weight_loading_mode, helper_slots)
        self.alpha_sentinels: dict[str, torch.Tensor] = {}

    def register_parameter(self, name, parameter):
        if (
            name in ("fc31_alpha", "fc2_alpha")
            and parameter is not None
            and tuple(parameter.shape) == (NUM_EXPERTS,)
            and name not in self.alpha_sentinels
        ):
            base = 11 if name == "fc31_alpha" else 21
            sentinel = torch.arange(
                NUM_EXPERTS,
                device=parameter.device,
                dtype=parameter.dtype,
            ).add_(base)
            parameter.data.copy_(sentinel)
            self.alpha_sentinels[name] = sentinel.clone()
        super().register_parameter(name, parameter)


def _w13_input_scale(expert_id: int) -> float:
    return 0.5 + 0.125 * expert_id


def _w2_input_scale(expert_id: int) -> float:
    return 0.25 + 0.0625 * expert_id


def _make_vanilla_weights(seed: int = 20260708) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def rand_u8(*shape: int) -> torch.Tensor:
        return torch.randint(0, 256, shape, dtype=torch.uint8, device="cuda", generator=gen)

    def rand_fp8(*shape: int) -> torch.Tensor:
        # Any byte payload works (pure moves/reinterprets); stay clear of the
        # 0x7f/0xff NaN encodings for hygiene.
        raw = torch.randint(1, 120, shape, dtype=torch.uint8, device="cuda", generator=gen)
        return raw.view(torch.float8_e4m3fn)

    weights = {}
    for e in range(NUM_EXPERTS):
        weights[f"{e}.w1.weight"] = rand_u8(INTERMEDIATE_SIZE, HIDDEN_SIZE // 2)
        weights[f"{e}.w3.weight"] = rand_u8(INTERMEDIATE_SIZE, HIDDEN_SIZE // 2)
        weights[f"{e}.w2.weight"] = rand_u8(HIDDEN_SIZE, INTERMEDIATE_SIZE // 2)
        weights[f"{e}.w1.weight_scale"] = rand_fp8(INTERMEDIATE_SIZE, HIDDEN_SIZE // 16)
        weights[f"{e}.w3.weight_scale"] = rand_fp8(INTERMEDIATE_SIZE, HIDDEN_SIZE // 16)
        weights[f"{e}.w2.weight_scale"] = rand_fp8(HIDDEN_SIZE, INTERMEDIATE_SIZE // 16)
        # w1/w3 input scales must match per expert (parent PWAL asserts).
        weights[f"{e}.w1.input_scale"] = torch.tensor(_w13_input_scale(e), dtype=torch.float32)
        weights[f"{e}.w3.input_scale"] = torch.tensor(_w13_input_scale(e), dtype=torch.float32)
        weights[f"{e}.w2.input_scale"] = torch.tensor(_w2_input_scale(e), dtype=torch.float32)
        # w1/w3 weight_scale_2 must match per expert (reconcile warns/maxes).
        ws13 = torch.tensor(0.01 * (e + 1), dtype=torch.float32)
        weights[f"{e}.w1.weight_scale_2"] = ws13
        weights[f"{e}.w3.weight_scale_2"] = ws13.clone()
        weights[f"{e}.w2.weight_scale_2"] = torch.tensor(0.02 * (e + 1), dtype=torch.float32)
    return weights


def _fresh(
    seed: int = 20260708,
) -> tuple[
    NVFP4MegaMoECuteDslMethod,
    _StreamingMoEModule,
    dict[str, torch.Tensor],
]:
    mode_cls, method_cls = _load_classes()
    module = _StreamingMoEModule(mode_cls.VANILLA)
    method = method_cls()
    with torch.device("cuda"):
        method.create_weights(module)
    return method, module, _make_vanilla_weights(seed)


def _load(
    method: NVFP4MegaMoECuteDslMethod,
    module: _StreamingMoEModule,
    bucket: dict[str, torch.Tensor],
    allow_partial_loading: bool,
) -> None:
    mode_cls, _ = _load_classes()
    method.load_weights(
        module, bucket, mode_cls.VANILLA, allow_partial_loading=allow_partial_loading
    )


def _streamed_numels(module: _StreamingMoEModule) -> dict[str, int]:
    return {name: getattr(module, name).data.numel() for name in _STREAMED_PARAMS}


def _assert_sources_freed(module: _StreamingMoEModule, context: str = "") -> None:
    numels = _streamed_numels(module)
    assert all(n == 0 for n in numels.values()), (
        f"streamed source params should be 0-element placeholders {context}: {numels}"
    )


def _expected_mega_fc2(weights: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.stack([weights[f"{e}.w2.weight"] for e in range(NUM_EXPERTS)])


def _expected_mega_fc1(weights: dict[str, torch.Tensor]) -> torch.Tensor:
    per_slot = []
    for e in range(NUM_EXPERTS):
        gate = weights[f"{e}.w1.weight"].view(INTERMEDIATE_SIZE // 16, 16, HIDDEN_SIZE // 2)
        up = weights[f"{e}.w3.weight"].view(INTERMEDIATE_SIZE // 16, 16, HIDDEN_SIZE // 2)
        per_slot.append(
            torch.stack([gate, up], dim=1).reshape(2 * INTERMEDIATE_SIZE, HIDDEN_SIZE // 2)
        )
    return torch.stack(per_slot)


def _expected_fc1_norm_const() -> torch.Tensor:
    return torch.tensor(
        [1.0 / _w2_input_scale(e) for e in range(NUM_EXPERTS)],
        dtype=torch.float32,
        device="cuda",
    )


@needs_cuda
def test_helper_slots_widen_only_seven_kernel_planes() -> None:
    mode_cls, method_cls = _load_classes()
    helper_slots = 2
    module = _SentinelAlphaMoEModule(mode_cls.VANILLA, helper_slots=helper_slots)
    method = method_cls()
    with torch.device("cuda"):
        method.create_weights(module)

    assert module.expert_size_per_partition == NUM_EXPERTS
    for name in _STREAMED_PARAMS:
        assert module.rebuild_tensor_metadata[name]["meta"].shape[0] == NUM_EXPERTS

    compute_slots = NUM_EXPERTS + helper_slots
    kernel_planes = (
        "mega_fc1_weight",
        "mega_fc1_weight_sf",
        "mega_fc2_weight",
        "mega_fc2_weight_sf",
        "fc31_alpha",
        "fc2_alpha",
        "fc1_norm_const",
    )
    assert all(getattr(module, name).shape[0] == compute_slots for name in kernel_planes)

    bundle = method.live_weight_plane_spec(module)
    for plane in bundle.planes:
        parameter = getattr(module, plane.name)
        shape, stride, dtype_name, element_size, pointer_alignment = plane.storage_metadata(
            compute_slots
        )
        assert tuple(parameter.shape) == shape
        assert tuple(parameter.stride()) == stride
        assert parameter.dtype == getattr(torch, dtype_name)
        assert parameter.element_size() == element_size
        assert parameter.data_ptr() % pointer_alignment == 0

        kernel_shape, kernel_stride, kernel_dtype, kernel_element_size, _ = plane.kernel_metadata(
            compute_slots
        )
        kernel_view = parameter.view(getattr(torch, kernel_dtype))
        if plane.name in ("mega_fc1_weight", "mega_fc2_weight"):
            kernel_view = kernel_view.transpose(1, 2)
        assert tuple(kernel_view.shape) == kernel_shape
        assert tuple(kernel_view.stride()) == kernel_stride
        assert kernel_view.dtype == getattr(torch, kernel_dtype)
        assert kernel_view.element_size() == kernel_element_size

    for name, sentinel in module.alpha_sentinels.items():
        actual = getattr(module, name)
        assert torch.equal(actual[:NUM_EXPERTS], sentinel)
        assert torch.equal(
            actual[NUM_EXPERTS:],
            torch.ones(helper_slots, dtype=actual.dtype, device=actual.device),
        )
    assert set(module.alpha_sentinels) == {"fc31_alpha", "fc2_alpha"}
    assert module.quant_scales.fc1_global is module.fc31_alpha
    assert module.quant_scales.fc2_global is module.fc2_alpha


@pytest.mark.parametrize("helper_slots", [0, 2])
@needs_cuda
def test_create_weights_supports_meta_init(helper_slots: int) -> None:
    """The model loader builds MoE layers under MetaInitMode.

    Any op that touches a meta tensor raises there and makes the loader rebuild
    the whole model on the host, so the large derived planes must stay meta.
    """
    from tensorrt_llm._torch.models.modeling_utils import MetaInitMode

    mode_cls, method_cls = _load_classes()
    module = _StreamingMoEModule(mode_cls.VANILLA, helper_slots=helper_slots)
    with MetaInitMode():
        method_cls().create_weights(module)

    for name in ("mega_fc1_weight", "mega_fc1_weight_sf", "mega_fc2_weight", "mega_fc2_weight_sf"):
        assert getattr(module, name).is_meta
    norm = module.fc1_norm_const
    assert not norm.is_meta
    assert norm.shape[0] == NUM_EXPERTS + helper_slots
    assert torch.equal(norm, torch.ones_like(norm))


@needs_cuda
def test_initial_streaming_load_layer_atomic() -> None:
    method, module, weights = _fresh()

    # create_weights replaces streamed sources with empty placeholders.
    _assert_sources_freed(module, "right after create_weights")

    _load(method, module, weights, allow_partial_loading=False)
    _assert_sources_freed(module, "after the initial eager load")

    assert torch.equal(module.mega_fc2_weight.data, _expected_mega_fc2(weights))
    assert torch.equal(module.mega_fc1_weight.data, _expected_mega_fc1(weights))
    assert torch.allclose(module.fc1_norm_const.data, _expected_fc1_norm_const())


@needs_cuda
def test_partial_load_rejected_before_source_materialization() -> None:
    method, module, weights = _fresh()
    _assert_sources_freed(module, "before partial load")

    with pytest.raises(NotImplementedError, match="only supports full initial weight loading"):
        _load(method, module, weights, allow_partial_loading=True)

    _assert_sources_freed(module, "after rejected partial load")


# Combine deduplication tactics


_ROOT = Path(__file__).resolve().parents[5]
_OP = _ROOT / "tensorrt_llm/_torch/moe/custom_ops/cute_dsl_megamoe_custom_op.py"

# A generic-bucket tactic that meets every tactic-local dedup condition.
_DEDUP = (
    [256, 256, 256],
    [4, 1, 1],
    None,
    ("phase_interleave", 4),
    "atomic_counter",
    "reuse_dispatch_warps",
    True,
    2,
    1,
    (1, 4),
    "expert",
    True,
)


class _KernelMetadata:
    def __init__(self, problem: dict | None = None, implementation: dict | None = None) -> None:
        self.problem = problem
        self.implementation = implementation

    def get_workspace_sizes(self) -> tuple[int, int]:
        return 384, 1024 if self.implementation.get("combine_dedup") else 768

    @classmethod
    def impl_desc_require(cls) -> dict:
        return {}


class _GenphaseMetadata(_KernelMetadata):
    @classmethod
    def problem_desc_require(cls) -> dict:
        return {}


class _GenericMetadata(_KernelMetadata):
    @classmethod
    def problem_desc_require(cls) -> dict:
        return {}


class _AdaptiveRouteMetadata(_GenericMetadata):
    """A kernel whose dispatch router has the adaptive route, as the Blackwell kernel's does."""

    token_comm: types.SimpleNamespace

    @classmethod
    def impl_desc_require(cls) -> dict:
        return {"adaptive_route_experts": int}


@pytest.fixture
def op(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """Load host definitions without importing TRT-LLM or any CUDA package."""
    tree = ast.parse(_OP.read_text())
    selected = (ast.Assign, ast.AnnAssign, ast.FunctionDef, ast.ClassDef)
    nodes = [ast.parse("from __future__ import annotations").body[0]]
    for node in tree.body:
        if isinstance(node, selected):
            nodes.append(node)
        elif (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "IS_MEGAMOE_OP_AVAILABLE"
        ):
            for child in node.body:
                # The torch op registration needs real torch; the host definitions do not.
                if isinstance(child, ast.Assign) and ast.unparse(child.value).startswith(
                    "torch.library."
                ):
                    continue
                if isinstance(child, selected):
                    if isinstance(child, ast.FunctionDef) and child.name == "_":
                        child.decorator_list = []
                    nodes.append(child)
    module = types.ModuleType("_megamoe_combine_dedup_cpu")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    module.__dict__.update(
        dataclasses=dataclasses,
        functools=functools,
        inspect=inspect,
        weakref=weakref,
        Protocol=Protocol,
        torch=SimpleNamespace(bfloat16="torch.bfloat16"),
        cutlass=SimpleNamespace(BFloat16="torch.bfloat16", Int32="int32", Int64="int64"),
        TunableRunner=object,
        logger=SimpleNamespace(debug=lambda *args: None),
        get_sm_version=lambda: 107,
        ceil_div=lambda a, b: (a + b - 1) // b,
        pad_up=lambda a, b: (a + b - 1) // b * b,
    )
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(_OP), "exec"), module.__dict__)
    module.IS_MEGAMOE_OP_AVAILABLE = True
    module.RubinInferenceGenphaseMegaMoE = _GenphaseMetadata
    module.RubinInferenceMegaMoE = _GenericMetadata
    monkeypatch.setattr(module, "_max_active_clusters", lambda *args: 46)
    package = "tensorrt_llm._torch.moe.kernels.cutedsl_megamoe"
    imports = {
        "cutlass.cute.nvgpu": {"OperandMajorMode": SimpleNamespace(K="K")},
        "tensorrt_llm._torch.moe.kernels.megamoe_kernels": {
            "BlackwellInferenceMegaMoE": _AdaptiveRouteMetadata,
            "RubinInferenceMegaMoE": _GenericMetadata,
            "RubinInferenceGenphaseMegaMoE": _GenphaseMetadata,
        },
        package + ".api": {"ImplDesc": dict, "ProblemDesc": dict},
        package + ".quant_def": {
            "CombineFormat": SimpleNamespace(parse=lambda value: value),
            "QuantKind": SimpleNamespace(nvfp4=SimpleNamespace(instruction_k=lambda mode: 128)),
        },
    }
    for name, values in imports.items():
        stub = types.ModuleType(name)
        stub.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, stub)
    return module


def _problem(**overrides: object) -> dict:
    values = dict(
        world_size=4,
        local_rank=0,
        num_topk=6,
        num_experts_per_rank=96,
        hidden_size=7168,
        intermediate_size_per_partition=3072,
        expand_intermediate_size_per_partition=6144,
        max_tokens_per_rank=8192,
        output_dtype="torch.bfloat16",
    )
    values.update(overrides)
    return values


@pytest.mark.cpu_only
def test_unpack_defaults_legacy_tactics_to_no_dedup(op: types.ModuleType) -> None:
    assert op._unpack_tactic(_DEDUP) == _DEDUP
    for length in (11, 10):
        assert op._unpack_tactic(_DEDUP[:length])[11] is False
    legacy = ([256, 128, 256], [2, 1, 1], 512, "static", "epi_warps", True, 1, (1, 1))
    assert op._unpack_tactic(legacy)[11] is False
    for tokens in (64, 4096, 16384):
        assert op.default_megamoe_tactic(tokens)[11] is False


@pytest.mark.cpu_only
def test_validation_rejects_tactics_dedup_cannot_run(op: types.ModuleType) -> None:
    op.validate_megamoe_tactic(_DEDUP, sm_version=107)
    for index, value, reason in (
        (5, "epi_warps", "token_back_mode='epi_warps'"),
        (10, "token_tile", "token_back_ready_granularity='token_tile'"),
        (11, 1, "combine_dedup must be bool"),
    ):
        tactic = list(_DEDUP)
        tactic[index] = value
        with pytest.raises(ValueError, match=reason):
            op.validate_megamoe_tactic(tuple(tactic), sm_version=107)
    no_bulk = list(_DEDUP)
    no_bulk[6], no_bulk[7] = False, None
    with pytest.raises(ValueError, match="use_bulk_fc2_store=False"):
        op.validate_megamoe_tactic(tuple(no_bulk), sm_version=107)
    with pytest.raises(ValueError, match="SM100"):
        op.validate_megamoe_tactic(_DEDUP, sm_version=100)


@pytest.mark.cpu_only
def test_query_and_runner_build_the_same_dedup_kernel(
    op: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    original = op._construct_megamoe_kernel

    def construct(**kwargs: object) -> tuple:
        calls.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(op, "_construct_megamoe_kernel", construct)
    problem = _problem()
    query = {
        key: value for key, value in problem.items() if key not in {"local_rank", "output_dtype"}
    }
    # The probe sizes the shared workspace from the dedup kernel itself.
    properties = op.query_megamoe_kernel_properties(**query, tactic=_DEDUP)
    assert properties.shared_workspace_bytes == 1024
    assert not properties.supports_direct_inputs
    runner = op.Sm100MegaMoENvfp4Runner(**problem)
    kernel = runner._build_kernel_once(_DEDUP)
    assert isinstance(kernel, _GenericMetadata)
    assert kernel.implementation["combine_dedup"] is True
    assert len(calls) == 2
    # The query leaves helper_expert_count and the fused shared expert to the constructor defaults.
    for call in calls:
        call["common"].setdefault("helper_expert_count", 0)
        call["common"].setdefault("shared_intermediate_size", None)
        call["common"].setdefault("shared_gate_up_clamp", None)
    assert calls[0] == calls[1]
    plain = (*_DEDUP[:11], False)
    assert "combine_dedup" not in runner._build_kernel_once(plain).implementation
    assert runner._tactic_cache_key(_DEDUP) != runner._tactic_cache_key(plain)


@pytest.mark.cpu_only
def test_runner_passes_an_adaptive_route_only_when_it_has_one(
    op: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A runner without an adaptive route builds its kernel from the same arguments as the
    properties query: it passes no adaptive_route_experts at all."""
    calls = []
    original = op._construct_megamoe_kernel
    monkeypatch.setattr(
        op, "_construct_megamoe_kernel", lambda **kw: calls.append(kw["common"]) or original(**kw)
    )
    # The generic kernel of this bucket stands in for one with the adaptive route.
    kernels = sys.modules["tensorrt_llm._torch.moe.kernels.megamoe_kernels"]
    monkeypatch.setattr(kernels, "RubinInferenceMegaMoE", _AdaptiveRouteMetadata)
    for experts in (0, 3):
        op.Sm100MegaMoENvfp4Runner(**_problem(), adaptive_route_experts=experts)._build_kernel_once(
            _DEDUP
        )
    assert "adaptive_route_experts" not in calls[0]
    assert calls[1].pop("adaptive_route_experts") == 3
    assert calls[0] == calls[1]


def _kernel_common(capacity: int, **options: object) -> dict:
    """The kernel builder's arguments of a bucket of ``capacity`` tokens per rank."""
    return dict(
        static_expert_shape=(96, 6144, 7168),
        world_size=4,
        num_topk=6,
        max_tokens_per_rank=capacity,
        apply_topk_in_fc1=True,
        gate_up_clamp=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        situ_beta=None,
        situ_linear_beta=None,
        mma_tiler_mnk=(256, 256, 256),
        cluster_shape_mnk=(4, 1, 1),
        use_2cta_instrs=True,
        schedule_policy=("phase_interleave", 4),
        token_padding_block=64,
        sf_padding_block=128,
        work_id_mode="atomic_counter",
        non_ubulk_fc2_store=False,
        epi_flag_batch=(1, 4),
        launch_cluster_count=46,
        fallback_cluster_shape_mn=(2, 1),
        preferred_cluster_count=44,
        fallback_cluster_count=4,
        flag_batch=1,
        token_back_mode="reuse_dispatch_warps",
        in_kernel_fc2_reduce=False,
        fc2_tma_stages=2,
        weight_evict_first=False,
        **options,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("sm_version, capacity", [(107, 256), (100, 8192)])
def test_dedup_never_reaches_a_kernel_without_the_option(
    op: types.ModuleType, sm_version: int, capacity: int
) -> None:
    common = _kernel_common(capacity, combine_dedup=True)
    # A gen-phase bucket and the Blackwell kernel would drop the undeclared option.
    with pytest.raises(ValueError, match="SM107 generic MegaMoE kernel only"):
        op._construct_megamoe_kernel(sm_version=sm_version, common=common, combine_format="bf16")


@pytest.mark.cpu_only
@pytest.mark.parametrize("capacity", [256, 8192], ids=["genphase", "generic"])
def test_an_adaptive_route_never_reaches_a_kernel_without_it(
    op: types.ModuleType, capacity: int
) -> None:
    """A kernel class that declares no adaptive route (the stubs here) may still forward the option
    to a router that then maps expert ids while the kernel passes it no route table, or refuse it
    in a gen-phase bucket, which would fall back to the generic kernel. Both are refused at
    construction."""
    common = _kernel_common(capacity, adaptive_route_experts=384)
    with pytest.raises(NotImplementedError, match="no adaptive route in its dispatch router"):
        op._construct_megamoe_kernel(sm_version=107, common=common, combine_format="bf16")
    kernel = op._construct_megamoe_kernel(sm_version=100, common=common, combine_format="bf16")
    assert kernel.implementation["adaptive_route_experts"] == 384


@pytest.mark.cpu_only
def test_a_built_kernel_routes_adaptively_only_through_a_router_that_declares_it(
    op: types.ModuleType,
) -> None:
    """A kernel class that declares the adaptive route still routes a bucket adaptively only when
    the router its token comm built for that bucket declares it too."""

    def built(router_cls):
        kernel = _AdaptiveRouteMetadata()
        kernel.token_comm = types.SimpleNamespace(_router=router_cls())
        return kernel

    class _Router:
        @classmethod
        def impl_desc_require(cls) -> dict:
            return {}

    class _AdaptiveRouter(_Router):
        @classmethod
        def impl_desc_require(cls) -> dict:
            return {"adaptive_route_experts": int}

    assert op.megamoe_kernel_routes_adaptive(_AdaptiveRouteMetadata)
    assert op.megamoe_kernel_routes_adaptive(built(_AdaptiveRouter))
    assert not op.megamoe_kernel_routes_adaptive(built(_Router))
    assert not any(map(op.megamoe_kernel_routes_adaptive, (_GenphaseMetadata, _GenericMetadata)))


@pytest.mark.cpu_only
def test_the_properties_tell_whether_a_bucket_routes_adaptively(op: types.ModuleType) -> None:
    query = _problem()
    for key in ("local_rank", "output_dtype"):
        query.pop(key)
    assert not op.query_megamoe_kernel_properties(**query).routes_adaptive
    kernels = sys.modules["tensorrt_llm._torch.moe.kernels.megamoe_kernels"]
    kernels.RubinInferenceMegaMoE = _AdaptiveRouteMetadata
    assert op.query_megamoe_kernel_properties(**query).routes_adaptive


@pytest.mark.cpu_only
def test_shape_defaults_and_autotune_space_never_select_dedup(op: types.ModuleType) -> None:
    for tokens in (32, 256, 1024, 4096, 8192, 16384):
        for in_kernel in (False, True):
            tactic = op._default_megamoe_tactic_for_problem(
                sm_version=107,
                max_tokens_per_rank=tokens,
                num_tokens=tokens,
                apply_topk_in_fc1=True,
                in_kernel_fc2_reduce=in_kernel,
                combine_format="bf16",
            )
            assert len(tactic) == 12 and tactic[11] is False
    for table in (op._SM107_DSV4_PRO_DEFAULT_TACTICS.values(), op._SM107_GENPHASE_TACTICS.values()):
        assert all(op._unpack_tactic(tactic)[11] is False for tactic in table)
    # The provider is sized for the default and its non-dedup base only, so the
    # tuning space never proposes any other dedup tactic.
    for sm_version in (100, 107):
        for tokens in (64, 4096, 16384):
            for load_balance in (False, True):
                candidates = op.enumerate_megamoe_candidate_tactics(
                    tokens, sm_version, load_balance=load_balance
                )
                assert candidates and all(len(t) == 12 and t[11] is False for t in candidates)


def _dedup_cells(op: types.ModuleType) -> list[tuple[int, int, int]]:
    return [
        (world, experts, tokens)
        for (world, experts), (low, high) in op._SM107_DSV4_PRO_COMBINE_DEDUP_TOKENS.items()
        for tokens in sorted({low, (low + high) // 2, high})
    ]


@pytest.mark.cpu_only
def test_default_turns_dedup_on_only_in_the_measured_ranges(op: types.ModuleType) -> None:
    on = set(_dedup_cells(op))
    assert on
    for world, experts in ((4, 96), (8, 48), (16, 24), (32, 12)):
        for tokens in (256, 1024, 2048, 4096, 6144, 8192, 12288, 16384, 32768):
            key = op._sm107_dsv4_pro_problem_key(world, experts, tokens)
            tactic = op._default_megamoe_tactic_for_key(key, num_tokens=tokens)
            low, high = op._SM107_DSV4_PRO_COMBINE_DEDUP_TOKENS.get((world, experts), (1, 0))
            assert tactic[11] is (low <= tokens <= high)
            base = op._default_megamoe_tactic_for_key(key, num_tokens=tokens, combine_dedup=False)
            assert base[11] is False
            if not tactic[11]:
                assert tactic == base
                continue
            op.validate_megamoe_tactic(tactic, sm_version=107)
            # Same tactic as the measured reuse + dedup arm: only the token-back fields move.
            assert tactic[0][1] == 256 and tactic[5:7] == ("reuse_dispatch_warps", True)
            assert tactic[8] == 1 and tactic[7] == (base[7] or 1)
            assert tactic[1:5] == base[1:5] and tactic[9:11] == base[9:11]
    assert all(world <= 32 and tokens > 1024 for world, _, tokens in on)
    # Pinned independently of the table: EP16 stays off for its +1.17 GB shared workspace.
    assert op._SM107_DSV4_PRO_COMBINE_DEDUP_TOKENS == {
        (4, 96): (8192, 32768),
        (8, 48): (4096, 16384),
    }


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "index, value",
    [
        (0, 100),  # SM100 kernel
        (2, 8),  # top-k
        (4, 4096),  # hidden size
        (9, False),  # top-k at FC2
        (10, None),  # gate/up clamp
        (13, True),  # in-kernel FC2 reduce
        (14, "32e4m3xe8m0"),  # quantized combine
        (17, 2),  # helper experts
    ],
)
def test_default_keeps_dedup_off_outside_the_measured_problem(
    op: types.ModuleType, index: int, value: object
) -> None:
    for world, experts, tokens in _dedup_cells(op):
        key = list(op._sm107_dsv4_pro_problem_key(world, experts, tokens))
        key[index] = value
        assert op._sm107_default_combine_dedup(tuple(key)) is False


@pytest.mark.cpu_only
def test_query_sizes_the_provider_for_dedup_and_its_base(
    op: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    def sizes(kernel: _KernelMetadata) -> tuple[int, int]:
        rows = kernel.problem["world_size"] if kernel.implementation.get("combine_dedup") else 6
        return 384, rows * 128

    monkeypatch.setattr(_KernelMetadata, "get_workspace_sizes", sizes)
    # The shape defaults launch [4, 1, 1] clusters with a [2, 1, 1] fallback.
    monkeypatch.setattr(op, "_max_active_clusters", lambda size, *args: 184 // size)
    for world, experts, tokens in _dedup_cells(op):
        query = dict(
            world_size=world,
            num_topk=6,
            num_experts_per_rank=experts,
            hidden_size=7168,
            intermediate_size_per_partition=3072,
            expand_intermediate_size_per_partition=6144,
            max_tokens_per_rank=tokens,
            gate_up_clamp=10.0,
        )
        properties = op.query_megamoe_kernel_properties(**query)
        assert properties.shared_workspace_bytes == max(world, 6) * 128
        assert not properties.supports_direct_inputs
        key = op._sm107_dsv4_pro_problem_key(world, experts, tokens)
        runner = op.Sm100MegaMoENvfp4Runner(**_problem(**query, output_dtype="torch.bfloat16"))
        assert runner.unique_id() == key
        default = op._default_megamoe_tactic_for_key(key, num_tokens=tokens)
        assert runner._build_kernel_once(default).implementation["combine_dedup"] is True
        inputs = [SimpleNamespace(shape=(tokens, 7168))]
        tactics = runner.get_valid_tactics(inputs, None)
        assert [t for t in tactics if op._unpack_tactic(t)[11]] == [default]


@pytest.mark.cpu_only
def test_legacy_default_reaches_the_runner_and_helper_candidates(
    op: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(op, "get_sm_version", lambda: 100)
    legacy = op._MEGAMOE_NONBULK_STANDALONE_TACTIC[:10]
    monkeypatch.setattr(op, "_default_megamoe_tactic_for_key", lambda key, *, num_tokens: legacy)
    for helpers in (0, 2):
        runner = op.Sm100MegaMoENvfp4Runner(**_problem(helper_expert_count=helpers))
        selected = runner._default_tactic(8192)
        assert selected == op._unpack_tactic(legacy)
        candidates = runner.get_valid_tactics([SimpleNamespace(shape=(8192, 7168))], None)
        assert selected in candidates
        if helpers:
            assert op._atomic_counter_twin(selected, 100) in candidates


@pytest.mark.cpu_only
def test_large_prefill_unmeasured_buckets(op: types.ModuleType) -> None:
    mini = op.Sm100MegaMoENvfp4Runner(
        **_problem(
            world_size=8,
            num_topk=4,
            num_experts_per_rank=16,
            hidden_size=6144,
            max_tokens_per_rank=32768,
            apply_topk_in_fc1=False,
            gate_up_clamp=7.0,
            swiglu_alpha=1.702,
            swiglu_beta=1.0,
        )
    )
    expected = op._unpack_tactic(op._SM107_LARGE_PREFILL_TACTIC)
    assert mini._default_tactic(32768) == expected
    for key in (
        op._sm107_dsv4_pro_problem_key(4, 100, 16384),
        op._sm107_dsv4_pro_problem_key(8, 48, 32768),
        op._sm107_dsv4_pro_problem_key(16, 24, 16384),
        op._sm107_dsv41_flash_problem_key(8, 12288, None),
        op._sm107_glm52_problem_key(16, 16, 16384),
    ):
        assert op._default_megamoe_tactic_for_key(key, num_tokens=key[7]) == expected


@pytest.mark.cpu_only
def test_large_prefill_preserves_measured_and_out_of_range_defaults(op: types.ModuleType) -> None:
    for capacity in (2048, 4096, 8192, 16384):
        for slots, helpers in ((56, 0), (58, 0), (58, 2)):
            key = (*op._sm107_kimi_k3_problem_key(16, capacity, slots)[:17], helpers)
            assert op._default_megamoe_tactic_for_key(
                key, num_tokens=capacity
            ) == op.default_megamoe_tactic(capacity)
    for capacity in (8192, 8193, 16384, 32768, 32769):
        key = op._sm107_dsv4_pro_problem_key(4, 128, capacity)
        selected = op._default_megamoe_tactic_for_key(key, num_tokens=capacity)
        if 8192 < capacity <= 32768:
            assert selected[3:8] == (
                ("phase_interleave", 4),
                "atomic_counter",
                "epi_warps",
                True,
                2,
            )
            assert not selected[11]
        else:
            assert selected == op.default_megamoe_tactic(capacity)
    flash = op._sm107_dsv41_flash_problem_key(16, 16384, None)
    assert op._default_megamoe_tactic_for_key(flash, num_tokens=16384) == op._unpack_tactic(
        op._SM107_DSV41_FLASH_DEFAULT_TACTICS[flash]
    )
    # A capacity between measured entries still uses the original dedup and plain pair.
    key = op._sm107_dsv4_pro_problem_key(4, 96, 12288)
    assert op._default_megamoe_tactic_for_key(
        key, num_tokens=12288, combine_dedup=False
    ) == op.default_megamoe_tactic(12288)


# Four-rank quantized combine defaults


_WORLD_SIZE = _WORLD
_NUM_EXPERTS = 384
_TOP_K = 6
_HIDDEN_SIZE = 5120
_INTERMEDIATE_SIZE = 2304

if torch.cuda.device_count() >= _WORLD:
    from _torch.moe.test_moe_module import moe_multi_gpu_executor  # noqa: F401
    from mpi4py import MPI
    from mpi4py.futures import MPIPoolExecutor

    cloudpickle.register_pickle_by_value(sys.modules[__name__])
    MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)


def _init_worker(paths: list[str]) -> None:
    sys.path[:] = paths


# (live tokens on rank 0, expected rung) of the quantized-combine check: the per-tile publish tactic
# and the bulk FC2 store from 2048 tokens per rank.
_COMBINE_RUNG_TOKENS = ((1000, 1024), (1664, 2048))


def _run_quantized_combine() -> None:
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    rank, world_size = mpi_rank(), mpi_world_size()
    torch.cuda.set_device(rank)
    mapping = Mapping(
        world_size=world_size,
        rank=rank,
        gpus_per_node=world_size,
        tp_size=world_size,
        moe_ep_size=world_size,
        moe_tp_size=1,
        enable_attention_dp=True,
    )
    quant_config = QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16)
    max_rung = max(rung for _, rung in _COMBINE_RUNG_TOKENS)
    model_config = ModelConfig(
        pretrained_config=PretrainedConfig(
            architectures=["DeepseekV41ForCausalLM"],
            hidden_size=_HIDDEN_SIZE,
            intermediate_size=_INTERMEDIATE_SIZE,
            num_experts=_NUM_EXPERTS,
            torch_dtype=torch.bfloat16,
        ),
        mapping=mapping,
        quant_config=quant_config,
        moe_backend="MEGAMOE_CUTEDSL",
        max_num_tokens=max_rung,
        moe_max_num_tokens=max_rung,
    )
    with (
        torch.device(f"cuda:{rank}"),
        torch.inference_mode(),
        pytest.MonkeyPatch.context() as env,
    ):
        env.setenv("MEGAMOE_COMBINE_FORMAT", "16e2m1xbf16")
        torch.manual_seed(1701)
        quantizer = NVFP4QuantizeUtil(
            num_experts=_NUM_EXPERTS,
            dtype=torch.bfloat16,
            intermediate_size=_INTERMEDIATE_SIZE,
            hidden_size=_HIDDEN_SIZE,
            quant_config=quant_config,
        )
        weights = quantizer.create_weights(x_sf_global=torch.tensor(448.0 * 6.0))
        with create_moe(
            routing_method=RenormalizeMoeRoutingMethod(top_k=_TOP_K),
            model_config=model_config,
            reduce_results=False,
            activation=SwigluActivation(clamp=10.0),
        ) as moe:
            assert moe.backend.combine_format == "16e2m1xbf16"
            moe.load_weights([weights])
            moe.post_load_weights()
            del weights
            for tokens, rung in _COMBINE_RUNG_TOKENS:
                assert rung in moe.backend._maxt_buckets, moe.backend._maxt_buckets
                torch.manual_seed(1702 + rank)
                x = torch.randn((tokens, _HIDDEN_SIZE), dtype=torch.bfloat16) * 0.2
                logits = torch.randn((tokens, _NUM_EXPERTS), dtype=torch.bfloat16)
                counts = [tokens] * world_size

                def run(tactic):
                    with pytest.MonkeyPatch.context() as patch:
                        patch.setattr(
                            op,
                            "_default_megamoe_tactic_for_key",
                            lambda key, *, num_tokens: tactic,
                        )
                        patch.setattr(op, "_megamoe_default_tactic_candidates", lambda t: (t,))
                        return moe(x, logits, all_rank_num_tokens=counts).clone()

                # The previous default publishes FC2 completions in batches of 4 tiles.
                reference = run(op._MEGAMOE_NONBULK_STANDALONE_TACTIC)
                assert torch.isfinite(reference).all()
                for tactic in (
                    op._MEGAMOE_QUANTIZED_COMBINE_TACTIC,
                    op._MEGAMOE_NVFP4_COMBINE_BULK_TACTIC,
                ):
                    torch.testing.assert_close(run(tactic), reference, rtol=0, atol=0)
                default = moe(x, logits, all_rank_num_tokens=counts).clone()
                torch.testing.assert_close(default, reference, rtol=0, atol=0)


@pytest.mark.threadleak(enabled=False)
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < _WORLD_SIZE,
    reason=f"Requires {_WORLD_SIZE} GPUs",
)
@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103),
    reason="MegaMoE CuteDSL on SM100/SM103",
)
def test_megamoe_quantized_combine_tactics_bitwise() -> None:
    if mpi_world_size() == _WORLD_SIZE:
        _run_quantized_combine()
        return
    if mpi_world_size() > 1:
        pytest.skip(f"Requires MPI world size {_WORLD_SIZE} or a single process")
    with MPIPoolExecutor(
        max_workers=_WORLD_SIZE, initializer=_init_worker, initargs=(sys.path,)
    ) as executor:
        results = [executor.submit(_run_quantized_combine) for _ in range(_WORLD_SIZE)]
        assert all(result.result() is None for result in results)


# Padding rows and published expert counts


# The top-k reduce has one store path per combine wire format; each must zero the dropped rows.
_COMBINE_FORMATS = ("bf16", "32e4m3xe8m0", "16e2m1xbf16")
_ROUTINGS = ("renormalize", "dsv4")
_CASES = [(f, r) for f in _COMBINE_FORMATS for r in _ROUTINGS] + [("bf16", _FUSED_SHARED)]


def _drop_worker(real_requests_by_rank: tuple, combine_format: str, routing: str) -> None:
    try:
        _drop_worker_impl(real_requests_by_rank, combine_format, routing)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        patch.stopall()  # the pool's workers serve the module's other cases


def _drop_worker_impl(real_requests_by_rank: tuple, combine_format: str, routing: str) -> None:
    from tensorrt_llm._torch.moe.fused_moe.mega_moe import mega_moe_cute_dsl
    from tensorrt_llm._torch.utils import model_extra_attrs

    rows = _REQUESTS * _ROWS_PER_REQUEST
    shared = routing == _FUSED_SHARED
    dsv4 = routing == "dsv4" or shared
    num_experts = (_DSV4_SHAPE if dsv4 else _SHAPE)[0]
    with _megamoe_layer(combine_format, routing) as (
        fused_moe,
        x,
        router_logits,
        routing_method,
        rank,
    ):
        word = live_rows.LiveRowWord()
        attrs = {live_rows.LIVE_ROW_WORD_ATTR: word}
        # The DeepSeek-V4 case must take the fused route+quant path, under the word.
        fused_words = []
        fused = mega_moe_cute_dsl.dsv4_route_nvfp4_quant

        def spy(*args, **kwargs):
            fused_words.append(kwargs.get("live_row_word"))
            return fused(*args, **kwargs)

        patcher = patch.object(mega_moe_cute_dsl, "dsv4_route_nvfp4_quant", spy)
        patcher.start()

        def forward(value: int) -> tuple:
            word.write(value)
            from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

            with (
                torch.inference_mode(),
                model_extra_attrs(attrs),
                _forward_kernels(op.Sm100MegaMoENvfp4Runner) as kernels,
            ):
                output = fused_moe.forward(
                    x, router_logits, all_rank_num_tokens=[rows] * _WORLD
                ).clone()
            torch.cuda.synchronize()
            return output, _published_counts(fused_moe, rank, rows, kernels)

        real = real_requests_by_rank[rank]
        requests = [SimpleNamespace(is_dummy=index >= real) for index in range(_REQUESTS)]
        value = live_rows.forward_word(
            requests,
            num_contexts=0,
            seq_lens=torch.full((_REQUESTS,), _ROWS_PER_REQUEST, dtype=torch.int32),
        )
        live = live_rows.live_row_count(value, rows)
        assert live == real * _ROWS_PER_REQUEST

        out_all, counts_all = forward(live_rows.ALL_ROWS)
        out_again, _ = forward(live_rows.ALL_ROWS)
        assert torch.equal(out_all, out_again), "two all-rows forwards differ"
        out_drop, counts_drop = forward(value)

        with torch.inference_mode():
            routes, _ = routing_method.apply(router_logits)
        routes = routes.long().cpu()
        histogram_all = torch.bincount(routes.flatten(), minlength=num_experts).to(torch.int32)
        histogram_live = torch.bincount(routes[:live].flatten(), minlength=num_experts).to(
            torch.int32
        )
        assert torch.equal(counts_all, histogram_all)
        assert torch.equal(counts_drop, histogram_live)
        assert torch.equal(out_drop[:live], out_all[:live])
        # The fused shared expert reads the same word: the dropped rows get no output of any expert.
        assert not out_drop[live:].any()
        if dsv4:
            assert fused_words and all(w is not None for w in fused_words), fused_words
        else:
            assert not fused_words


@requires_blackwell
@pytest.mark.skipif(torch.cuda.device_count() < _WORLD, reason=f"needs {_WORLD} GPUs")
@pytest.mark.threadleak(enabled=False)  # the pool's manager thread persists by design
@pytest.mark.parametrize("combine_format,routing", _CASES)
def test_megamoe_cutedsl_drops_padding_rows(
    moe_multi_gpu_executor, combine_format: str, routing: str
) -> None:
    results = list(
        moe_multi_gpu_executor.map(
            _drop_worker,
            [_REAL_REQUESTS] * _WORLD,
            [combine_format] * _WORLD,
            [routing] * _WORLD,
        )
    )
    assert results == [None] * _WORLD


# Fused BF16 preparation


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("rows,bucket", [(0, 16), (5, 16), (16, 16), (37, 64)])
def test_bf16_inputs_stage_in_one_launch_as_in_two(rows, bucket, monkeypatch):
    """The fused prepare (``_stage_bf16_inputs``), replayed from a CUDA graph over new inputs, stages
    the bucket byte for byte as ``fp4_quantize.into`` + ``megamoe_stage_routes``."""
    gen = torch.Generator().manual_seed(rows)
    shapes = dict(activation=(3584, torch.uint8), activation_sf=(448, torch.uint8))
    shapes.update(topk_idx_local=(_TOP_K, torch.int64), topk_weights=(_TOP_K, torch.float32))
    fused = SimpleNamespace(
        **{k: _garbage((bucket, n), t, gen, "cuda") for k, (n, t) in shapes.items()}
    )
    separate = SimpleNamespace(**{k: v.clone() for k, v in vars(fused).items()})
    scale = torch.tensor([448 * 6 / 7.5], device="cuda")
    moe = SimpleNamespace(
        fc31_input_scale=scale,
        _staging_of_next_run=lambda n, device: fused,
        _padding_drop_buckets={bucket},
        _shared_expert=None,
        _slot_of_expert=None,
        _prestaged=None,
    )
    moe._activation_to_quantize = MegaMoECuteDsl._activation_to_quantize.__get__(moe)
    moe._shared_activation_target = MegaMoECuteDsl._shared_activation_target.__get__(moe)
    x = torch.zeros(rows, 7168, dtype=torch.bfloat16, device="cuda")
    ids = torch.zeros(rows, _TOP_K, dtype=torch.int32, device="cuda")
    weights = torch.zeros(rows, _TOP_K, device="cuda")
    word = torch.tensor([live_rows.encode(0, 1)], dtype=torch.int32, device="cuda")
    monkeypatch.setattr(live_rows, "current_word", lambda device: word)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        MegaMoECuteDsl._stage_bf16_inputs(moe, x, ids, weights, None)
    for value in (live_rows.NO_ROWS, live_rows.ALL_ROWS):
        word.fill_(value)
        x.copy_(torch.randn(rows, 7168, generator=gen) * 3)
        ids.copy_(torch.randint(-1, 384, (rows, _TOP_K), generator=gen))
        weights.copy_(torch.rand(rows, _TOP_K, generator=gen))
        graph.replay()
        if rows:
            torch.ops.trtllm.fp4_quantize.into(
                x, scale, separate.activation[:rows], separate.activation_sf[:rows], False
            )
        torch.ops.trtllm.megamoe_stage_routes(
            ids, weights, separate.topk_idx_local, separate.topk_weights[:, :_TOP_K], word
        )
        for name, want in vars(separate).items():
            assert torch.equal(getattr(fused, name).view(torch.uint8), want.view(torch.uint8)), name


# Staging and launch order


IMPL = mm.TrtllmCutedslMegaMoeNvfp4Impl


@pytest.mark.parametrize("drops", [False, True])
@pytest.mark.parametrize("static_slots", [False, True])
@pytest.mark.cpu_only
def test_routes_replaced_after_the_fused_route_quant_are_staged_without_the_activation(
    preparation_backend, monkeypatch, static_slots, drops
):
    """Regression: routes replaced after the DSV4 fused route+quant (perfect router, calibrator
    replay) made run_moe raise; it now keeps the staged activation and stages only the routes."""
    from tensorrt_llm._torch.moe.fused_moe.impl_contract import MoERunContext

    rows, top_k, experts = 3, 2, 4
    backend = preparation_backend
    backend._fuses_route_quant = True
    backend.routing_method = SimpleNamespace(
        experts_per_token=top_k,
        top_k=top_k,
        e_score_correction_bias=torch.zeros(experts),
        routed_scaling_factor=1.0,
    )
    if static_slots:
        backend._slot_of_expert = torch.tensor([3, 2, 1, 0], dtype=torch.int32)
    # A bucket whose kernel drops masked routes: the fused launch stages it under the word.
    backend._padding_drop_buckets = {8} if drops else set()
    word = torch.tensor([1], dtype=torch.int32)
    monkeypatch.setattr(mm.live_rows, "current_word", lambda device: word)
    words = []

    def route_quant(logits, bias, x, scale, k, scaling, dtype, *, staged, slot_of_expert, **kw):
        assert kw["native_sm103"] is False
        words.append(kw.get("live_row_word"))
        ids_out, weights_out, x_out, sf_out = staged
        ids = torch.zeros(rows, k, dtype=torch.int32)
        ids_out[:rows] = ids if slot_of_expert is None else slot_of_expert[ids.long()]
        ids_out[rows:] = -1
        weights_out[:rows] = 1.0
        weights_out[rows:] = 0.0
        x_out[:rows] = 7
        sf_out[:rows] = 5
        return ids, weights_out[:rows], x_out[:rows], sf_out[:rows], None

    staged_routes, stage_activation = [], []
    monkeypatch.setattr(mm, "dsv4_route_nvfp4_quant", route_quant, raising=False)
    monkeypatch.setattr(
        torch.ops.trtllm,
        "megamoe_stage_routes",
        lambda ids, *args: staged_routes.append(ids.clone()),
        raising=False,
    )
    del backend._stage_inputs  # the real staging, down to the route op
    stage = backend._stage_inputs
    backend._stage_inputs = lambda **kw: (
        stage_activation.append(kw["stage_activation"]) or stage(**kw)
    )
    x = torch.zeros(rows, 64, dtype=torch.bfloat16)

    def forward(routes=None):
        backend.set_adaptive_launch_tokens(8, output_dtype=torch.bfloat16)
        fused = backend.try_fused_route_quant(x, torch.zeros(rows, experts))
        context = MoERunContext(
            x=fused.x,
            x_sf=fused.x_sf,
            token_selected_experts=fused.token_selected_experts if routes is None else routes,
            token_final_scales=fused.token_final_scales,
            output_dtype=torch.bfloat16,
        )
        backend.run_moe(context)

    forward()
    assert not staged_routes and not stage_activation  # The fused launch staged the bucket.
    assert len(words) == 1 and words[0] is (word if drops else None)
    replaced = torch.tensor([[1, 2], [3, 0], [2, 1]], dtype=torch.int32)
    forward(replaced)
    assert stage_activation == [False]
    expected = backend.slots_of_experts(replaced) if static_slots else replaced
    assert len(staged_routes) == 1 and torch.equal(staged_routes[0], expected)
    assert backend._quantized_into is None and backend._prestaged is None


@pytest.mark.parametrize("drop", [True, False])
@pytest.mark.parametrize("failure", [None, "route", "quantize", "vote"])
@pytest.mark.cpu_only
def test_a_failed_calibration_launch_leaves_the_next_forward_its_own_routes(
    preparation_backend, monkeypatch, failure, drop
):
    """Regression: a calibration launch that raised after ``route_staging`` (its route op, its
    quantization, or the vote on a peer's failure) kept the route hand-out, so the next forward
    with routes of its own raised at the staging identity check: a recoverable calibration error
    stopped serving. ``drop=False`` is the launch without the fix's cleanup. A peer's failure is
    voted at the kernel's enqueue, after ``run_moe`` took the hand-out: it leaves none."""
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op
    from tensorrt_llm._torch.moe.fused_moe.impl_contract import MoERunContext

    backend, rows, cpu = preparation_backend, 8, torch.device("cpu")
    launches = []

    def kernel(**kw):  # the op, whose runner calls the enqueue hook right before the kernel
        op.megamoe_reached_enqueue()
        launches.append(kw)
        return kw["combine_output"]

    backend._launch_megamoe_kernel = kernel
    if not drop:
        backend._drop_launch_preparation = lambda: None
    x, scales = torch.zeros(rows, 64, dtype=torch.bfloat16), torch.full((rows, 2), 0.5)
    errors = dict(route=RuntimeError("route op"), quantize=MemoryError("quantize"))

    def step():  # the route op of a fixed-cost design, writing the hinted bucket's staging
        staging = backend.route_staging(rows, 2, cpu)
        assert staging is not None
        if failure == "route":
            raise errors["route"]
        staging.topk_idx[:rows] = 1
        staging.topk_weights[:rows] = 0.5
        return staging.topk_idx[:rows]

    votes = []

    def agree(error):
        votes.append(error)
        if error is not None or failure == "vote":
            raise RuntimeError("the peer could not stage its launch")

    if failure == "quantize":
        backend.quantize_input = lambda x: (_ for _ in ()).throw(errors["quantize"])
    launch = IMPL._calibration_launch
    if failure is None:
        launch(backend, rows, x, scales, torch.bfloat16, step, agree)
        assert votes == [None] and len(launches) == 1
        launches.clear()
    else:
        with pytest.raises(RuntimeError, match="route op|could not stage"):
            launch(backend, rows, x, scales, torch.bfloat16, step, agree)
        assert votes == [errors.get(failure)] and not launches  # no rank entered the kernel
    if failure == "quantize":
        del backend.quantize_input
    # The next forward: the bucket hint, its quantization, then routes of its own.
    backend.set_adaptive_launch_tokens(rows, output_dtype=torch.bfloat16)
    quantized, sf = backend.quantize_input(x)
    context = MoERunContext(
        torch.zeros(rows, 2, dtype=torch.int32), scales, quantized, sf, output_dtype=torch.bfloat16
    )
    if failure in ("route", "quantize") and not drop:
        with pytest.raises(ValueError, match="row-view identity"):
            backend.run_moe(context)
        return
    backend.run_moe(context)
    assert len(launches) == 1 and backend._handed_out_route_staging is None
    # The staging checks hold as before: routes found in the staging without a hand-out.
    bufs = launches[0]
    backend.set_adaptive_launch_tokens(rows, output_dtype=torch.bfloat16)
    quantized, sf = backend.quantize_input(x)
    staged = MoERunContext(
        bufs["topk_idx"][:rows], scales, quantized, sf, output_dtype=torch.bfloat16
    )
    with pytest.raises(ValueError, match="must come from route_staging"):
        backend.run_moe(staged)


@pytest.mark.parametrize("failure", [None, 1])  # the rank whose fused output cannot be allocated
@pytest.mark.cpu_only
def test_a_fused_shared_expert_launch_allocates_its_output_before_the_vote(
    preparation_backend, monkeypatch, failure
):
    """Regression: with the FP8 shared expert fused, a calibration launch allocated the kernel's
    output after its vote, so a rank failing there left its peer in the kernel's exchange alone. The
    output is allocated in the voted host part now, and the launch writes into it."""
    import copy
    import threading

    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op
    from tensorrt_llm._torch.utils import ActivationType

    tokens, empty, local = 5, torch.empty, threading.local()
    exchange, vote, votes = threading.Barrier(2, timeout=5), threading.Barrier(2, timeout=5), {}
    shared = {
        f"shared_{n}": torch.zeros(1)
        for n in ("fc1_weight", "fc1_weight_sf", "fc2_weight", "fc2_weight_sf")
    }
    del preparation_backend._launch_megamoe_kernel  # the real launch, with the op replaced
    for name, value in dict(
        _shared_expert=dict(intermediate_size=64, gate_up_clamp=None),
        _shared_quantized=None,
        _prepared_shared_output=None,
        _ugpu_weight_layout="none",
        _home_slots=None,
        expert_size_per_partition=2,
        _profiling_scratch_provider_ref=None,
        _profiling_scratch_kwargs=None,
        _pending_unreduced_slot=None,
        _adaptive_route_launch=None,
        _cute_weight_cache=None,
        combine_format="bf16",
        apply_topk_in_fc1=False,
        intermediate_size_per_partition=64,
        intermediate_size_expand_ratio=2,
        act_clamp=None,
        activation_type=ActivationType.Swiglu,
        act_alpha=None,
        act_beta=None,
        **shared,
    ).items():
        setattr(preparation_backend, name, value)
    preparation_backend._build_weight_view = lambda: SimpleNamespace(
        **{
            n: torch.zeros(2, 32, dtype=torch.uint8)
            for n in ("fc1_weight", "fc1_weight_sf", "fc2_weight", "fc2_weight_sf")
        },
        fc31_alpha=torch.ones(2),
        fc2_alpha=torch.ones(2),
        fc1_norm_const=torch.ones(2),
    )
    backends = [preparation_backend, copy.deepcopy(preparation_backend)]
    events = [[], []]

    def quantize(backend):
        def quantize_input(x):
            backend._shared_quantized = (8, len(x))
            return torch.zeros(len(x), 32, dtype=torch.uint8), torch.zeros(
                len(x), 4, dtype=torch.uint8
            )

        return quantize_input

    for backend in backends:
        backend.quantize_input = quantize(backend)

    def allocate(*shape, **kwargs):  # the fused output is the only (8, 1, 64) tensor
        if tuple(shape[0] if len(shape) == 1 else shape) == (8, 1, 64):
            events[local.rank].append("allocate")
            if local.rank == failure:
                raise MemoryError("fused shared expert output")
        return empty(*shape, **kwargs)

    def kernel(**kwargs):  # the op: its runner calls the enqueue hook right before the kernel
        op.megamoe_reached_enqueue()
        events[local.rank].append("kernel")
        exchange.wait()
        events[local.rank].append(kwargs["combine_output"].shape)

    def agree(error):
        events[local.rank].append("vote")
        votes[local.rank] = error
        vote.wait()
        if any(votes.values()):
            raise RuntimeError(f"AgreedFailure: {votes}")

    monkeypatch.setattr(mm, "get_sm_version", lambda: 100)
    monkeypatch.setattr(torch, "empty", allocate)
    monkeypatch.setattr(op, "run_cute_dsl_megamoe_nvfp4_blackwell", kernel, raising=False)
    results = [None, None]

    def run(rank):
        local.rank = rank
        x, ids = (
            torch.zeros(tokens, 64, dtype=torch.bfloat16),
            torch.ones(tokens, 2, dtype=torch.int32),
        )
        try:
            IMPL._calibration_launch(
                backends[rank],
                tokens,
                x,
                torch.full((tokens, 2), 0.5),
                torch.bfloat16,
                lambda: ids,
                agree,
            )
            results[rank] = "ok"
        except Exception as error:  # noqa: BLE001 - compared across the ranks
            results[rank] = f"{type(error).__name__}: {error}"

    threads = [threading.Thread(target=run, args=(rank,)) for rank in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not exchange.broken, results  # no rank waited in the exchange alone
    if failure is None:
        assert results == ["ok", "ok"]
        assert events == [["allocate", "vote", "kernel", (8, 1, 64)]] * 2  # the prepared output
    else:
        assert results[0] == results[1] and results[0].startswith("RuntimeError: AgreedFailure")
        assert events == [["allocate", "vote"]] * 2
    assert all(backend._prepared_shared_output is None for backend in backends)


@pytest.mark.parametrize("failure", [None, 1])  # the rank whose int32 slot ids cannot be made
@pytest.mark.cpu_only
def test_a_calibration_launch_votes_after_run_moes_host_work_right_before_the_kernel(
    preparation_backend, monkeypatch, failure
):
    """Regression: the forced-route timer's slot ids come in the backend's slot dtype (int64 on
    SM100/103), and ``run_moe`` converted them to a new int32 tensor after the host part's vote, so a
    rank failing there left its peer in the kernel's exchange alone. Every rank now votes at the
    launch's last host step before the enqueue (the op's runner calls ``megamoe_reached_enqueue``),
    after ``run_moe``'s staging, conversions and allocations."""
    import copy
    import threading

    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    tokens, local = 5, threading.local()
    exchange, vote, votes = threading.Barrier(2, timeout=5), threading.Barrier(2, timeout=5), {}
    events = [[], []]
    to = torch.Tensor.to

    def convert(self, *args, **kwargs):
        if self.dtype == torch.int64 and args[:1] == (torch.int32,):
            events[local.rank].append("convert")
            if local.rank == failure:
                raise MemoryError("int32 slot ids")
        return to(self, *args, **kwargs)

    def kernel(**kwargs):  # the op: its runner calls the enqueue hook right before the kernel
        op.megamoe_reached_enqueue()
        events[local.rank].append("kernel")
        exchange.wait()
        return kwargs["combine_output"]

    def agree(error):
        events[local.rank].append("vote")
        votes[local.rank] = error
        vote.wait()
        if any(votes.values()):
            raise RuntimeError(f"AgreedFailure: {votes}")

    preparation_backend._launch_megamoe_kernel = kernel
    backends = [preparation_backend, copy.deepcopy(preparation_backend)]
    assert backends[0].slot_id_dtype == torch.int64  # SM100/103's, as LiveTimer._ids makes them
    monkeypatch.setattr(torch.Tensor, "to", convert)
    results = [None, None]

    def run(rank):
        local.rank = rank
        ids = torch.ones(tokens, 2, dtype=backends[rank].slot_id_dtype)
        try:
            IMPL._calibration_launch(
                backends[rank],
                tokens,
                torch.zeros(tokens, 64, dtype=torch.bfloat16),
                torch.full((tokens, 2), 0.5),
                torch.bfloat16,
                lambda: ids,
                agree,
            )
            results[rank] = "ok"
        except Exception as error:  # noqa: BLE001 - compared across the ranks
            results[rank] = f"{type(error).__name__}: {error}"

    threads = [threading.Thread(target=run, args=(rank,)) for rank in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not exchange.broken, results  # no rank waited in the exchange alone
    if failure is None:
        assert results == ["ok", "ok"] and events == [["convert", "vote", "kernel"]] * 2
    else:
        assert results[0] == results[1] and results[0].startswith("RuntimeError: AgreedFailure")
        assert events == [["convert", "vote"]] * 2


# 1: the rank whose local workspace cannot be made; "sync": rank 1's first host sync of the fence
# raises a device error of earlier work.
@pytest.mark.parametrize("failure", [None, 1, "sync"])
@pytest.mark.cpu_only
def test_a_fresh_workspace_pairing_votes_before_the_barrier_fence(monkeypatch, failure):
    """Regression: the first launch of a (local, shared) workspace pairing runs a barrier-reset fence,
    a host sync and WORLD barriers. A cold calibration reaches one for an eager-only bucket, the
    autotuner having evicted the local workspaces before the first capture. The fence came before
    the enqueue hook, so a rank whose local workspace could not be allocated voted its failure while
    its peer waited in the fence's barrier alone. ``Sm100MegaMoENvfp4Runner.forward`` (run here with
    the kernel, its compile and the collectives replaced) now runs every host step and the fence's
    first host sync (where a device error of earlier work surfaces), then the hook, then the fence's
    barriers and the kernel; the pairing's next launch, warmed, runs no fence."""
    import threading

    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    local, events, votes = threading.local(), [[], []], {}
    fence, consensus, exchange, vote = (threading.Barrier(2, timeout=5) for _ in range(4))
    workspaces = [torch.zeros(64, dtype=torch.uint8) for _ in range(2)]
    shared = [torch.zeros(64, dtype=torch.uint8) for _ in range(2)]

    def allocate(kernel, cache_key, device, latch_in_tuning_mode=True):
        events[local.rank].append("allocate")
        if local.rank == failure:
            raise MemoryError("local workspace")
        return workspaces[local.rank]

    def barrier(*args, **kwargs):  # the fence's WORLD barrier
        events[local.rank].append("fence")
        fence.wait()

    def compile_kernel(kernel, **kwargs):
        def compiled(**launch):  # the kernel's exchange
            events[local.rank].append("kernel")
            exchange.wait()

        return compiled

    def agree(error):
        events[local.rank].append("vote")
        votes[local.rank] = error
        vote.wait()
        if any(votes.values()):
            raise RuntimeError(f"AgreedFailure: {votes}")

    cute = SimpleNamespace(compile=compile_kernel)
    monkeypatch.setattr(op, "_get_or_alloc_local_workspace", allocate)
    monkeypatch.setattr(op, "_require_megamoe_shared_workspace", lambda *args: None)
    monkeypatch.setattr(op, "_megamoe_barrier_reset_slices", lambda kernel: (0, 8, 0, 8, "test"))
    monkeypatch.setattr(
        op, "_verify_megamoe_barrier_protocol_consensus", lambda *args, **kwargs: consensus.wait()
    )
    monkeypatch.setattr(op, "_MEGAMOE_FENCED_KEYS", set())
    monkeypatch.setattr(op, "_MEGAMOE_FENCED_KEY_WS_REFS", {})
    monkeypatch.setattr(op, "_MEGAMOE_CAPTURED_SHARED_PTRS", set())
    monkeypatch.setattr(op, "_ACTIVE_MEGAMOE_CUTE_WEIGHT_CACHE", None)
    monkeypatch.setattr(op, "_ACTIVE_MEGAMOE_CUTE_BUFFER_CACHE", None)
    monkeypatch.setattr(op, "_MEGAMOE_RECORDING_LAUNCHES", False)
    # The real AutoTuner reads the device when it is first made.
    tuner = SimpleNamespace(is_tuning_mode=False)
    monkeypatch.setattr(op, "AutoTuner", SimpleNamespace(get=lambda: tuner))
    monkeypatch.setattr(
        op, "_cute_launch_helpers", lambda: (lambda t, *a, **k: t, None, dict, cute)
    )
    monkeypatch.setattr(op, "_to_cute_ptr_cached", lambda t, *args, **kwargs: t)
    monkeypatch.setattr(op, "_current_cu_stream", lambda: 0)
    monkeypatch.setattr(op.Sm100MegaMoENvfp4Runner, "kernel_cache", {})
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def synchronize():
        if failure == "sync" and local.rank == 1:
            raise RuntimeError("CUDA error: an illegal memory access was encountered")

    stream = SimpleNamespace(synchronize=synchronize)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: stream)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda *args: 2)
    monkeypatch.setattr(torch.distributed, "barrier", barrier)
    runners = []
    for rank in range(2):
        runner = op.Sm100MegaMoENvfp4Runner.__new__(op.Sm100MegaMoENvfp4Runner)
        runner.__dict__.update(
            ugpu_weight_layout="none",
            world_size=2,
            local_rank=rank,
            num_experts_per_rank=2,
            num_topk=2,
            hidden_size=64,
            adaptive_route_experts=0,
            shared_intermediate_size=None,
            helper_expert_count=0,
            tactic_autotune=False,
            ready_generation_from_device=False,
            _profiling_scratch=None,
            _resolve_kernel_descriptor=lambda tactic, allow_fallback: (SimpleNamespace(), tactic),
            _tactic_cache_key=lambda tactic: ("fresh pairing",),
        )
        runners.append(runner)
    tokens = 4
    inputs = [torch.zeros(tokens, 32, dtype=torch.uint8), torch.zeros(tokens, 4, dtype=torch.uint8)]
    inputs += [torch.zeros(tokens, 2, dtype=torch.int32), torch.zeros(tokens, 2)]
    inputs += [
        torch.zeros(2, 64, 32, dtype=torch.uint8),
        torch.zeros(2, 64, 4, dtype=torch.uint8),
    ] * 2
    inputs += [torch.ones(2)] * 3 + [torch.zeros(tokens, 1, 64, dtype=torch.bfloat16)]
    results = [None, None]

    def launch(rank):  # one calibration launch, voted as _calibration_launch votes it
        local.rank, voted = rank, []

        def vote_once(error):
            if not voted:
                voted.append(error)
                agree(error)

        try:
            with op.megamoe_before_enqueue(lambda: vote_once(None)):
                runners[rank].forward(
                    inputs, tactic=("t",), peer_offsets=[0, 0], shared_workspace=shared[rank]
                )
            results[rank] = "ok"
        except Exception as error:  # noqa: BLE001 - compared across the ranks
            try:
                vote_once(error)
            except Exception as agreed:  # noqa: BLE001 - the vote raises on every rank
                error = agreed
            results[rank] = f"{type(error).__name__}: {error}"

    for _ in range(1 if failure else 2):  # a fresh pairing, then (no failure) the warmed one
        threads = [threading.Thread(target=launch, args=(rank,)) for rank in (0, 1)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert not consensus.broken and not fence.broken and not exchange.broken, (results, events)
    if failure is None:
        assert results == ["ok", "ok"]
        cold, warm = (
            ["allocate", "vote", "fence", "fence", "kernel"],
            ["allocate", "vote", "kernel"],
        )
        assert events == [cold + warm] * 2
    else:
        assert results[0] == results[1] and results[0].startswith("RuntimeError: AgreedFailure")
        assert events == [["allocate", "vote"]] * 2  # neither rank entered the fence


@pytest.mark.cpu_only
def test_the_enqueue_hook_runs_only_inside_its_scope_and_thread():
    import threading

    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    calls = []
    op.megamoe_reached_enqueue()  # no hook: nothing
    with op.megamoe_before_enqueue(lambda: calls.append("outer")):
        op.megamoe_reached_enqueue()
        with op.megamoe_before_enqueue(lambda: calls.append("inner")):
            op.megamoe_reached_enqueue()
        op.megamoe_reached_enqueue()
        other = threading.Thread(target=op.megamoe_reached_enqueue)  # another thread's launch
        other.start()
        other.join()
    op.megamoe_reached_enqueue()
    assert calls == ["outer", "inner", "outer"] and not op._MEGAMOE_BEFORE_ENQUEUE


@pytest.mark.cpu_only
def test_the_megamoe_runner_calls_the_enqueue_hook_right_before_its_kernel():
    """The hook is the launch's last host step: ``Sm100MegaMoENvfp4Runner.forward`` calls
    ``megamoe_reached_enqueue()`` right before ``self._launch_compiled(...)`` (whose body ends with
    ``compiled(**runtime_kwargs)``), after the runner build and the compile on a cache miss, with
    only the barrier-reset fence of a fresh workspace pairing (``if _fence:``, the launch's other
    collective) between them (read from the source: the op needs a GPU)."""
    import ast
    from pathlib import Path

    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    tree = ast.parse(Path(op.__file__).read_text())
    runner = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.ClassDef) and n.name == "Sm100MegaMoENvfp4Runner"
    )
    forward = next(n for n in runner.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    launch = next(
        n for n in runner.body if isinstance(n, ast.FunctionDef) and n.name == "_launch_compiled"
    )
    assert ast.unparse(launch.body[-1]) == "compiled(**runtime_kwargs)"
    blocks = [
        getattr(node, field)
        for node in ast.walk(forward)
        for field in ("body", "orelse", "finalbody")
        if isinstance(getattr(node, field, None), list)
    ]

    def is_launch(statement: ast.stmt) -> bool:
        return ast.unparse(statement).startswith("self._launch_compiled(")

    before = [
        [ast.unparse(s).split("\n")[0] for s in block[max(i - 2, 0) : i]]
        for block in blocks
        for i, statement in enumerate(block)
        if is_launch(statement)
    ]
    assert before == [["megamoe_reached_enqueue()", "if _fence:"]]
    # The fence's barriers are its only collective, and they come after the hook.
    barriers = [
        n
        for n in ast.walk(forward)
        if isinstance(n, ast.Call) and ast.unparse(n) == "_dist.barrier()"
    ]
    fence = next(b[i - 1] for b in blocks for i, s in enumerate(b) if is_launch(s))
    assert len(barriers) == 2 and all(b in list(ast.walk(fence)) for b in barriers)


# uGPU layout dispatch


@pytest.mark.cpu_only
def test_layout_reaches_query_and_provider(env, monkeypatch) -> None:
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op_module

    query = Mock(return_value=op_module.MegaMoeKernelProperties(128, True, False))
    provider = Mock(side_effect=lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(op_module, "query_megamoe_kernel_properties", query, raising=False)
    monkeypatch.setattr(op_module, "get_megamoe_symm_provider", provider, raising=False)
    backend = _localized(env)
    backend._ep_pg = object()
    backend._alloc_symm_provider()
    assert query.call_count == provider.call_count == len(backend._maxt_buckets)
    for call in (*query.call_args_list, *provider.call_args_list):
        assert call.kwargs["ugpu_weight_layout"] == "n_split"


def _launch(backend: MegaMoECuteDsl, capacity: int, tokens: int) -> torch.Tensor:
    return backend._launch_megamoe_kernel(
        activation=torch.empty((capacity, 128), dtype=torch.uint8),
        activation_sf=torch.empty((capacity, 16), dtype=torch.uint8),
        topk_idx=torch.zeros((capacity, 2), dtype=torch.int32),
        topk_weights=torch.ones((capacity, 2)),
        weight_view=backend._build_weight_view(),
        combine_output=torch.zeros((capacity, 1, 256), dtype=torch.bfloat16),
        shared_workspace=torch.zeros(128, dtype=torch.uint8),
        world_size=2,
        local_rank=0,
        top_k=2,
        hidden=256,
        peer_offsets=[0, 0],
        num_tokens=tokens,
        output_dtype=torch.bfloat16,
        launch_max_T=capacity,
    )


@pytest.mark.cpu_only
def test_installed_bank_and_table_reach_the_op(env, monkeypatch) -> None:
    backend = _localized(env)
    _packed(backend)
    with pytest.raises(RuntimeError, match="before its weights were installed"):
        backend._run_moe(
            x=None,
            x_sf=None,
            topk_idx=None,
            topk_weights=None,
            weight_view=None,
            num_tokens=0,
            top_k=2,
            hidden=256,
            device=torch.device("cpu"),
            output_dtype=torch.bfloat16,
        )
    backend.post_load_weights()
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op_module

    launch = Mock()
    # Eager launches call the implementation directly; traced code uses the registered op.
    monkeypatch.setattr(op_module, "run_cute_dsl_megamoe_nvfp4_blackwell", launch, raising=False)
    monkeypatch.setattr(torch.ops.trtllm, "cute_dsl_megamoe_nvfp4_blackwell", launch, raising=False)
    for capacity, tokens in ((64, 4), (1024, 0), (1025, 4)):
        launch.reset_mock()
        _launch(backend, capacity, tokens)
        launch.assert_called_once()
        call = launch.call_args.kwargs
        assert call["ugpu_weight_layout"] == "n_split"
        assert call["fc1_weight"].data_ptr() == backend._ugpu_weight_owner.fc1_weight.data_ptr()
    backend.release_ugpu_localized_weights()
    env.driver.assert_empty()


class _UgpuKernelMetadata:
    def __init__(self, problem: dict | None = None, implementation: dict | None = None) -> None:
        self.problem = problem
        self.implementation = implementation


class _UgpuGenphaseMetadata(_UgpuKernelMetadata):
    @classmethod
    def impl_desc_require(cls) -> dict:
        return {"die_aware": str}

    @property
    def token_comm(self) -> SimpleNamespace:
        # Compact rows, as the backend stages them; the construction check compares these.
        hidden = int(self.problem["hidden_size"])
        return SimpleNamespace(
            plain_activation_row_elements=hidden,
            plain_activation_sf_row_elements=-(-hidden // 64) * 4,
        )

    def get_workspace_sizes(self) -> tuple[int, int]:
        return 256, 512


class _UgpuGenericMetadata(_UgpuKernelMetadata):
    @classmethod
    def impl_desc_require(cls) -> dict:
        return {"weight_layout": str}

    def get_workspace_sizes(self) -> tuple[int, int]:
        return 384, 1024


@pytest.fixture
def ugpu_op(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """Load host definitions without importing TRT-LLM or any CUDA package."""
    tree = ast.parse(_OP.read_text())
    selected = (ast.Assign, ast.AnnAssign, ast.FunctionDef, ast.ClassDef)
    nodes = [ast.parse("from __future__ import annotations").body[0]]
    for node in tree.body:
        if isinstance(node, selected):
            nodes.append(node)
        elif (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "IS_MEGAMOE_OP_AVAILABLE"
        ):
            for child in node.body:
                # The torch op registration needs real torch; the host definitions do not.
                if isinstance(child, ast.Assign) and ast.unparse(child.value).startswith(
                    "torch.library."
                ):
                    continue
                if isinstance(child, selected):
                    if isinstance(child, ast.FunctionDef) and child.name in (
                        "cute_dsl_megamoe_nvfp4_blackwell",
                        "_",
                    ):
                        child.decorator_list = []
                    nodes.append(child)
    module = types.ModuleType("_megamoe_kernel_port_cpu")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    module.__dict__.update(
        dataclasses=dataclasses,
        functools=functools,
        inspect=inspect,
        weakref=weakref,
        Protocol=Protocol,
        torch=SimpleNamespace(bfloat16="torch.bfloat16"),
        cutlass=SimpleNamespace(BFloat16="torch.bfloat16", Int32="int32", Int64="int64"),
        TunableRunner=object,
        logger=SimpleNamespace(debug=lambda *args: None),
        get_sm_version=lambda: 107,
        ceil_div=lambda a, b: (a + b - 1) // b,
        pad_up=lambda a, b: (a + b - 1) // b * b,
    )
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(_OP), "exec"), module.__dict__)
    module.IS_MEGAMOE_OP_AVAILABLE = True
    module.RubinInferenceGenphaseMegaMoE = _UgpuGenphaseMetadata
    module.RubinInferenceMegaMoE = _UgpuGenericMetadata
    monkeypatch.setattr(module, "_max_active_clusters", lambda *args: 46)
    return module


def _ugpu_problem(**overrides: object) -> dict:
    values = dict(
        world_size=4,
        local_rank=0,
        num_topk=2,
        num_experts_per_rank=2,
        hidden_size=1024,
        intermediate_size_per_partition=512,
        expand_intermediate_size_per_partition=1024,
        max_tokens_per_rank=64,
        output_dtype="torch.bfloat16",
        ugpu_weight_layout="none",
    )
    values.update(overrides)
    return values


# None: the CuTe DSL reads the die itself; a mask: the SM-to-die map for older DSL builds.
@pytest.mark.parametrize("die_smid_mask", [None, (0xC, 0, 1 << 63, 3)])
@pytest.mark.parametrize("layout", ["expert_half", "n_split"])
@pytest.mark.parametrize("capacity", [64, 2048])
@pytest.mark.cpu_only
def test_bf16_localized_query_and_runner_share_consumer(
    ugpu_op: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    layout: str,
    capacity: int,
    die_smid_mask: tuple | None,
) -> None:
    package = "tensorrt_llm._torch.moe.kernels.cutedsl_megamoe"
    imports = {
        "cutlass.cute.nvgpu": {"OperandMajorMode": SimpleNamespace(K="K")},
        "tensorrt_llm._torch.moe.kernels.megamoe_kernels": {
            "BlackwellInferenceMegaMoE": _UgpuGenericMetadata,
            "RubinInferenceMegaMoE": _UgpuGenericMetadata,
            "RubinInferenceGenphaseMegaMoE": _UgpuGenphaseMetadata,
        },
        package + ".api": {"ImplDesc": dict, "ProblemDesc": dict},
        package + ".quant_def": {
            "CombineFormat": SimpleNamespace(parse=lambda value: value),
            "QuantKind": SimpleNamespace(nvfp4=SimpleNamespace(instruction_k=lambda mode: 128)),
        },
    }
    for name, values in imports.items():
        module = types.ModuleType(name)
        module.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, module)
    calls = []
    original = ugpu_op._construct_megamoe_kernel

    def construct(**kwargs: object) -> tuple:
        calls.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(ugpu_op, "_construct_megamoe_kernel", construct)
    monkeypatch.setattr(ugpu_op, "_megamoe_ugpu_die_smid_mask", lambda: die_smid_mask)
    problem = _ugpu_problem(ugpu_weight_layout=layout, max_tokens_per_rank=capacity)
    query = {
        key: value for key, value in problem.items() if key not in {"local_rank", "output_dtype"}
    }
    properties = ugpu_op.query_megamoe_kernel_properties(**query)
    assert (properties.shared_workspace_bytes, properties.supports_direct_inputs) == (
        (512, True) if capacity <= 1024 else (1024, False)
    )
    runner = ugpu_op.Sm100MegaMoENvfp4Runner(**problem)
    # Generic (prefill) buckets keep the baseline's default tactic; only genphase pins one.
    tactic = (
        ugpu_op._megamoe_ugpu_tactic()
        if capacity <= 1024
        else ugpu_op._default_megamoe_tactic_for_key(
            runner._tactic_lookup_key(), num_tokens=capacity
        )
    )
    assert (tactic == ugpu_op._megamoe_ugpu_tactic()) == (capacity <= 1024)
    kernel = runner._build_kernel_once(tactic)
    assert kernel.problem["expert_count"] == 8
    assert kernel.problem["hidden_size"] == kernel.problem["intermediate_gateup_size"] == 1024
    if capacity <= 1024:
        assert isinstance(kernel, _UgpuGenphaseMetadata)
        assert kernel.implementation["die_aware"] == (
            "on" if layout == "n_split" else "expert_half"
        )
        assert kernel.implementation.get("die_smid_mask") == die_smid_mask
    else:
        assert isinstance(kernel, _UgpuGenericMetadata)
        assert kernel.implementation["weight_layout"] == (
            "n_split" if layout == "n_split" else "standard"
        )
    assert len(calls) == 2
    # The query leaves helper_expert_count and the fused shared expert to the constructor defaults.
    for call in calls:
        call["common"].setdefault("helper_expert_count", 0)
        call["common"].setdefault("shared_intermediate_size", None)
        call["common"].setdefault("shared_gate_up_clamp", None)
    assert calls[0] == calls[1]
    assert calls[0]["ugpu_weight_layout"] == layout
    ordinary = ugpu_op.Sm100MegaMoENvfp4Runner(**{**problem, "ugpu_weight_layout": "none"})
    assert runner.unique_id() != ordinary.unique_id()
    # Default tactic tables are keyed without the layout.
    assert runner._tactic_lookup_key() == ordinary._tactic_lookup_key()
    # A device whose dies map differently keeps the rank-identical unique_id() but gets its own
    # kernel, descriptor and workspace cache entries; the default path never reads the mask.
    key, ordinary_key = runner._tactic_cache_key(tactic), ordinary._tactic_cache_key(tactic)
    monkeypatch.setattr(ugpu_op, "_megamoe_ugpu_die_smid_mask", lambda: (3, 0, 0, 0))
    assert ugpu_op.Sm100MegaMoENvfp4Runner(**problem).unique_id() == runner.unique_id()
    assert runner._tactic_cache_key(tactic) != key
    assert ordinary._tactic_cache_key(tactic) == ordinary_key
