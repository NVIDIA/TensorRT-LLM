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

"""MegaMoE CuTe DSL CPU tests for weight creation, tactics, staging and uGPU dispatch."""

from __future__ import annotations

import ast
import dataclasses
import functools
import inspect
import sys
import types
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol
from unittest.mock import Mock

import pytest
import torch
from _torch.moe.impls.trtllm_cutedsl_mega_moe._weight_loading import (
    NUM_EXPERTS,
    _StreamingMoEModule,
)
from _torch.moe.megamoe_staging_test_utils import preparation_backend
from _torch.moe.megamoe_ugpu_test_utils import _localized, _packed, env

from tensorrt_llm._torch.moe.fused_moe.interface import MoEWeightLoadingMode
from tensorrt_llm._torch.moe.fused_moe.mega_moe import MegaMoECuteDsl
from tensorrt_llm._torch.moe.fused_moe.mega_moe import mega_moe_cute_dsl as mm
from tensorrt_llm._torch.moe.fused_moe.quantization import NVFP4MegaMoECuteDslMethod

__all__ = ["env", "preparation_backend"]

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("helper_slots", [0, 2])
def test_create_weights_supports_meta_init(helper_slots: int) -> None:
    """The model loader builds MoE layers under MetaInitMode.

    Any op that touches a meta tensor raises there and makes the loader rebuild
    the whole model on the host, so the large derived planes must stay meta.
    """
    from tensorrt_llm._torch.models.modeling_utils import MetaInitMode

    module = _StreamingMoEModule(MoEWeightLoadingMode.VANILLA, helper_slots=helper_slots)
    with MetaInitMode():
        NVFP4MegaMoECuteDslMethod().create_weights(module)

    for name in ("mega_fc1_weight", "mega_fc1_weight_sf", "mega_fc2_weight", "mega_fc2_weight_sf"):
        assert getattr(module, name).is_meta
    norm = module.fc1_norm_const
    assert not norm.is_meta
    assert norm.shape[0] == NUM_EXPERTS + helper_slots
    assert torch.equal(norm, torch.ones_like(norm))


# Combine deduplication tactics


_ROOT = Path(__file__).resolve().parents[6]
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


def test_unpack_defaults_legacy_tactics_to_no_dedup(op: types.ModuleType) -> None:
    assert op._unpack_tactic(_DEDUP) == _DEDUP
    for length in (11, 10):
        assert op._unpack_tactic(_DEDUP[:length])[11] is False
    legacy = ([256, 128, 256], [2, 1, 1], 512, "static", "epi_warps", True, 1, (1, 1))
    assert op._unpack_tactic(legacy)[11] is False
    for tokens in (64, 4096, 16384):
        assert op.default_megamoe_tactic(tokens)[11] is False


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


@pytest.mark.parametrize("sm_version, capacity", [(107, 256), (100, 8192)])
def test_dedup_never_reaches_a_kernel_without_the_option(
    op: types.ModuleType, sm_version: int, capacity: int
) -> None:
    common = _kernel_common(capacity, combine_dedup=True)
    # A gen-phase bucket and SM100 do not support the undeclared option.
    with pytest.raises(ValueError, match="SM103 or SM107 generic MegaMoE kernel"):
        op._construct_megamoe_kernel(sm_version=sm_version, common=common, combine_format="bf16")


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


def test_the_properties_tell_whether_a_bucket_routes_adaptively(op: types.ModuleType) -> None:
    query = _problem()
    for key in ("local_rank", "output_dtype"):
        query.pop(key)
    assert not op.query_megamoe_kernel_properties(**query).routes_adaptive
    kernels = sys.modules["tensorrt_llm._torch.moe.kernels.megamoe_kernels"]
    kernels.RubinInferenceMegaMoE = _AdaptiveRouteMetadata
    assert op.query_megamoe_kernel_properties(**query).routes_adaptive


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
    # The launch capacity determines dedup eligibility even when fewer rows are live.
    key = op._sm107_dsv4_pro_problem_key(4, 96, 8192)
    assert op._default_megamoe_tactic_for_key(key, num_tokens=8191)[11] is True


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


def test_sm103_flash_dedup_candidate_and_workspace(
    op: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(op, "get_sm_version", lambda: 103)
    monkeypatch.setattr(op, "_max_active_clusters", lambda size, *args: 148 // size)
    problem = _problem(
        hidden_size=5120,
        intermediate_size_per_partition=2304,
        expand_intermediate_size_per_partition=4608,
        max_tokens_per_rank=768,
        gate_up_clamp=10.0,
    )
    inputs = [SimpleNamespace(shape=(768, 5120))]
    runner = op.Sm100MegaMoENvfp4Runner(**problem)
    baseline, dedup = runner.get_valid_tactics(inputs, None)
    assert baseline == runner._default_tactic(768)
    assert not runner._build_kernel_once(baseline).implementation["sm103_flash"]
    sweep = op.Sm100MegaMoENvfp4Runner(**problem, tactic_autotune=True)
    assert sweep.tactic_space_key() != runner.tactic_space_key()
    assert dedup not in sweep.get_valid_tactics(inputs, None)
    kernel = runner._build_kernel_once(dedup)
    assert kernel.implementation["combine_dedup"]
    assert not kernel.implementation["sm103_flash"]
    key = runner._tactic_lookup_key()
    query = {k: v for k, v in problem.items() if k not in {"local_rank", "output_dtype"}}
    props = op.query_megamoe_kernel_properties(**query)
    assert props.supports_sm103_combine_tuning and props.shared_workspace_bytes == 1024
    for rows in (511, 512, 1536, 1537):
        assert bool(op._sm103_schedules((*key[:7], rows, *key[8:]))) == (512 <= rows <= 1536)
    mid = problem | dict(world_size=32, num_experts_per_rank=13, max_tokens_per_rank=256)
    fused = op.Sm100MegaMoENvfp4Runner(**mid, shared_intermediate_size=2304)
    a, b = fused.get_valid_tactics(inputs, None)
    assert fused._tactic_cache_key(a) != fused._tactic_cache_key(b)
    assert not fused._build_kernel_once(a).implementation["sm103_flash"]
    assert fused._build_kernel_once(b).implementation["sm103_flash"]
    restored = (*b[:3], list(b[3]), *b[4:])
    assert fused._build_kernel_once(restored).implementation["sm103_flash"]
    for ep in (4, 16, 32):
        high = (103, ep, 6, 384 // ep, *key[4:])
        assert op._sm103_schedules(high, shared=True) is None
        assert op._sm103_schedules(high) == (baseline, dedup)
    for rows in (1024, 1536):
        assert op._sm103_schedules((103, 16, 6, 27, *key[4:7], rows, *key[8:])) is None
    with pytest.raises(ValueError, match="eligible Flash bucket"):
        runner._build_kernel_once(b)
    for option in (
        dict(num_experts_per_rank=97),
        dict(shared_intermediate_size=2304),
        dict(adaptive_route_experts=384),
        dict(helper_expert_count=1),
        dict(max_tokens_per_rank=256),
        dict(max_tokens_per_rank=2048),
    ):
        other = op.Sm100MegaMoENvfp4Runner(**(problem | option))
        assert not any(op._unpack_tactic(t)[11] for t in other.get_valid_tactics(inputs, None))

    for option in (dict(helper_expert_count=1), dict(in_kernel_fc2_reduce=True)):
        with pytest.raises(ValueError, match="separate reduction and no helpers"):
            op.Sm100MegaMoENvfp4Runner(**problem, **option)._build_kernel_once(dedup)

    # A stale or externally selected tactic must also fail at construction.
    for conflict in (dict(shared_intermediate_size=2304), dict(adaptive_route_experts=384)):
        with pytest.raises(ValueError, match="cannot fuse shared experts or adaptive routing"):
            op.Sm100MegaMoENvfp4Runner(**problem, **conflict)._build_kernel_once(dedup)


# Staging and launch order


IMPL = mm.TrtllmCutedslMegaMoeNvfp4Impl


@pytest.mark.parametrize("drops", [False, True])
@pytest.mark.parametrize("static_slots", [False, True])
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
    word = torch.tensor([mm.live_rows.encode(1, 3)], dtype=torch.int32)
    monkeypatch.setattr(mm.live_rows, "current_word", lambda device: word)

    def route_quant(logits, bias, x, scale, k, scaling, dtype, *, staged, slot_of_expert, **kw):
        assert kw["native_sm103"] is False
        assert kw["live_row_word"] is (word if drops else None)
        ids_out, weights_out, x_out, sf_out = staged
        ids = torch.zeros(rows, k, dtype=torch.int32)
        slots = ids if slot_of_expert is None else slot_of_expert[ids.long()]
        torch.ops.trtllm.megamoe_stage_routes(
            slots, torch.ones(rows, k), ids_out, weights_out, kw["live_row_word"]
        )
        x_out[:rows] = 7
        sf_out[:rows] = 5
        return ids, weights_out[:rows], x_out[:rows], sf_out[:rows], None

    monkeypatch.setattr(mm, "dsv4_route_nvfp4_quant", route_quant, raising=False)
    del backend._stage_inputs  # the real staging, down to the route op
    backend._stage_inputs = Mock(wraps=backend._stage_inputs)
    backend._launch_megamoe_kernel = Mock(wraps=backend._launch_megamoe_kernel)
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
    backend._stage_inputs.assert_not_called()
    backend._launch_megamoe_kernel.assert_called_once()
    replaced = torch.tensor([[1, 2], [3, 0], [2, 1]], dtype=torch.int32)
    forward(replaced)
    backend._stage_inputs.assert_called_once()
    staged = backend._stage_inputs.call_args.kwargs
    assert not staged["stage_activation"]
    assert staged["live_row_word"] is (word if drops else None)
    assert backend._launch_megamoe_kernel.call_count == 2
    launch = backend._launch_megamoe_kernel.call_args.kwargs
    live = 1 if drops else rows
    expected = 3 - replaced if static_slots else replaced
    assert torch.equal(staged["topk_idx"], expected)
    assert torch.equal(launch["topk_idx"][:live], expected[:live])
    assert (launch["topk_weights"][:live] == 1).all()
    assert (launch["topk_idx"][live:] == -1).all() and (launch["topk_weights"][live:] == 0).all()
    assert (launch["activation"][:rows] == 7).all() and (launch["activation_sf"][:rows] == 5).all()
    assert backend._quantized_into is None and backend._prestaged is None


@pytest.mark.parametrize("drop", [True, False])
@pytest.mark.parametrize("failure", [None, "route", "quantize", "vote"])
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
    preparation_backend._build_weight_view = lambda: mm.MegaMoECuteDslWeightView(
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
    prepared_storage = {}
    kernel_ptrs = {}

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
            output = empty(*shape, **kwargs)
            # Keep the storage alive so a second allocation cannot reuse its address.
            prepared_storage[local.rank] = output.untyped_storage()
            return output
        return empty(*shape, **kwargs)

    def kernel(**kwargs):  # the op: its runner calls the enqueue hook right before the kernel
        op.megamoe_reached_enqueue()
        events[local.rank].append("kernel")
        exchange.wait()
        output = kwargs["combine_output"]
        events[local.rank].append(output.shape)
        kernel_ptrs[local.rank] = output.untyped_storage().data_ptr()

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
        assert events == [["allocate", "vote", "kernel", (8, 1, 64)]] * 2
        for rank in (0, 1):
            assert kernel_ptrs[rank] == prepared_storage[rank].data_ptr()
    else:
        assert results[0] == results[1] and results[0].startswith("RuntimeError: AgreedFailure")
        assert events == [["allocate", "vote"]] * 2
    assert all(backend._prepared_shared_output is None for backend in backends)


@pytest.mark.parametrize("failure", [None, 1])  # the rank whose int32 slot ids cannot be made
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
        events[local.rank].append("sync")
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
            ["allocate", "sync", "vote", "fence", "sync", "fence", "kernel"],
            ["allocate", "vote", "kernel"],
        )
        assert events == [cold + warm] * 2
    else:
        assert results[0] == results[1] and results[0].startswith("RuntimeError: AgreedFailure")
        for rank in (0, 1):
            expected = ["allocate", "vote"] if rank == failure else ["allocate", "sync", "vote"]
            assert events[rank] == expected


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


def test_the_megamoe_runner_calls_the_enqueue_hook_right_before_its_kernel():
    """Calibration fences after the hook. Coordinated profiling also votes before launch."""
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

    [(hook, fence, vote)] = [
        block[i - 3 : i]
        for block in blocks
        for i, statement in enumerate(block)
        if is_launch(statement)
    ]
    assert ast.unparse(hook) == "megamoe_reached_enqueue()"
    assert isinstance(fence, ast.If) and ast.unparse(fence.test) == "_fence"
    assert ast.unparse(vote) == "if profile_vote:\n    profile_vote('enqueue')"
    # Only the uncoordinated fence uses process-group barriers.
    barriers = [
        n
        for n in ast.walk(forward)
        if isinstance(n, ast.Call) and ast.unparse(n) == "_dist.barrier()"
    ]
    assert len(barriers) == 2 and all(b in list(ast.walk(fence)) for b in barriers)


def test_fused_comm_rank_plan_preserves_idle_launches_and_skips_padding():
    from tensorrt_llm._torch.moe.core.mega_moe.workspace import FusedCommChunk, plan_fused_comm

    # The largest rank fills three chunks. Even rank 2's two empty tails take part.
    counts = [7, 0, 1, 5]
    plans = [plan_fused_comm(7, counts, ep_size=4, ep_rank=rank, max_tokens=3) for rank in range(4)]
    for plan, sizes in zip(plans, ((3, 2, 2), (0, 0, 0), (1, 0, 0), (2, 2, 1)), strict=True):
        assert plan == tuple(
            FusedCommChunk(sum(sizes[:i]), sizes[i], largest) for i, largest in enumerate((3, 2, 2))
        )
    for local, rows in ((None, 3), ([2], 2)):
        assert plan_fused_comm(3, local, ep_size=4, ep_rank=3, max_tokens=3) == (
            FusedCommChunk(0, rows, None),
        )
    for invalid, reason in (
        ([2, 1], "per EP rank"),
        ([2, -1, 2, 2], "counts"),
        ([4] * 4, "counts"),
    ):
        with pytest.raises(ValueError, match=reason):
            plan_fused_comm(3, invalid, ep_size=4, ep_rank=0, max_tokens=3)


def test_symmetric_workspace_primes_only_the_other_buckets_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Priming must leave the live bucket intact and use the sizes from the kernel probes."""
    from tensorrt_llm._torch.moe.core.mega_moe import workspace
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    mapping = SimpleNamespace(moe_ep_size=2, moe_ep_rank=0, moe_tp_size=1, moe_cluster_size=1)
    problem = workspace.MegaMoeProblem(
        world_size=2,
        local_rank=0,
        top_k=2,
        hidden=64,
        intermediate=32,
        local_experts=2,
        apply_topk_in_fc1=True,
    )
    launches = []
    monkeypatch.setattr(op, "IS_MEGAMOE_OP_AVAILABLE", True)
    monkeypatch.setattr(workspace, "_ep_group", lambda m: SimpleNamespace(group_name="ep"))

    def provider(*, max_tokens_per_rank, shared_workspace_bytes, **kwargs):
        cap = max_tokens_per_rank
        regions = SimpleNamespace(
            activation=torch.zeros(cap, 32, dtype=torch.uint8),
            activation_sf=torch.zeros(cap, 4, dtype=torch.uint8),
            topk_weights=torch.ones(cap, 2),
            combine_output=torch.empty(cap, 1, 64, dtype=torch.bfloat16),
            shared_workspace=torch.empty(shared_workspace_bytes, dtype=torch.uint8),
            peer_offsets=(0, 4096),
        )
        return SimpleNamespace(get_regions=lambda: regions, primed_ladders=set(), cute_views={})

    def bind(problem, capacity, reduce):
        props = op.MegaMoeKernelProperties(capacity * 16, True, False)
        return workspace.MegaMoeKernel(problem, capacity, reduce, props, launch)

    def launch(kernel, bufs, weights, rows, deferred):
        assert bufs.shared_workspace.numel() == kernel.properties.shared_workspace_bytes
        assert (bufs.topk_idx_local == -1).all() and (bufs.topk_weights == 0).all()
        launches.append((kernel.capacity, rows))

    monkeypatch.setattr(op, "get_megamoe_symm_provider", provider, raising=False)
    for name in ("set_active_megamoe_cute_weight_cache", "set_active_megamoe_cute_buffer_cache"):
        monkeypatch.setattr(op, name, lambda cache: None, raising=False)
    ws = workspace.SymmWorkspace(
        mapping, problem=problem, max_num_tokens=128, sm=107, bind_kernel=bind
    )
    live = ws.select_bucket(37)
    assert live.kernel.capacity == 64
    assert ws.select_bucket(None).kernel.capacity == 128
    with pytest.raises(RuntimeError, match="exceeds"):
        ws.select_bucket(129)
    live.bufs.topk_idx_local.fill_(3)
    ws.prime(live, object())
    ws.prime(live, object())
    assert launches == [(32, 0), (128, 0)]
    assert (live.bufs.topk_idx_local == 3).all() and (live.bufs.topk_weights == 1).all()
    ws.close()
    with pytest.raises(RuntimeError, match="closed"):
        ws.select_bucket(37)


@pytest.fixture
def symmetric_providers(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    if not op.IS_MEGAMOE_OP_AVAILABLE:
        pytest.skip(op.MEGAMOE_OP_UNAVAILABLE_REASON)

    monkeypatch.setattr(
        op,
        "dist",
        SimpleNamespace(
            is_available=lambda: True,
            is_initialized=lambda: True,
            ReduceOp=torch.distributed.ReduceOp,
            # Both simulated ranks use the same barrier protocol, so MAX preserves the probe.
            all_reduce=lambda tensor, *, op, group: None,
        ),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(op, "get_sm_version", lambda: 107)
    monkeypatch.setattr(op.torch_symm_mem, "enable_symm_mem_for_group", lambda name: None)
    monkeypatch.setattr(
        op.torch_symm_mem, "empty", lambda n, **kw: torch.empty(n, dtype=kw["dtype"])
    )
    rendezvous: list[str] = []

    def map_peers(buffer: torch.Tensor, name: str) -> SimpleNamespace:
        rendezvous.append(name)
        return SimpleNamespace(buffer_ptrs=[buffer.data_ptr(), buffer.data_ptr() + 4096])

    monkeypatch.setattr(op.torch_symm_mem, "rendezvous", map_peers)
    monkeypatch.setattr(op, "_MEGAMOE_SYMM_PROVIDER_CACHE", {})
    layout = dict(
        process_group=SimpleNamespace(group_name="ep"),
        world_size=2,
        rank=0,
        hidden_size=128,
        num_topk=2,
        output_dtype=torch.bfloat16,
        combine_format="bf16",
    )
    return SimpleNamespace(op=op, layout=layout, rendezvous=rendezvous)


@pytest.mark.parametrize("failure", ["local", "peer"])
def test_allocation_failure_stops_rendezvous(
    symmetric_providers: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    op = symmetric_providers.op
    args = dict(symmetric_providers.layout, max_tokens_per_rank=4, shared_workspace_bytes=128)
    empty = op.torch_symm_mem.empty
    attempted = False
    notified = False

    def allocate(n: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        nonlocal attempted
        attempted = True
        if failure == "local":
            raise torch.OutOfMemoryError("local OOM")
        return empty(n, device=device, dtype=dtype)

    def reduce(tensor: torch.Tensor, *, op: object, group: object) -> None:
        nonlocal notified
        assert group is args["process_group"]
        if attempted:
            notified = True
            assert bool(tensor[0]) == (failure == "local")
            if failure == "peer":
                tensor.fill_(1)

    with monkeypatch.context() as patch:
        patch.setattr(op.torch_symm_mem, "empty", allocate)
        patch.setattr(op.dist, "all_reduce", reduce)
        with pytest.raises(RuntimeError, match="local OOM" if failure == "local" else "peer"):
            op.get_megamoe_symm_provider(**args)
    assert notified
    assert not symmetric_providers.rendezvous
    assert not op._MEGAMOE_SYMM_PROVIDER_CACHE

    op.get_megamoe_symm_provider(**args)
    assert len(symmetric_providers.rendezvous) == 1


@pytest.mark.parametrize("failure", ["local", "peer"])
def test_failed_bucket_batch_keeps_only_existing_providers(
    symmetric_providers: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    op = symmetric_providers.op
    layout = symmetric_providers.layout
    first = op.get_megamoe_symm_provider(
        max_tokens_per_rank=4, shared_workspace_bytes=128, **layout
    )
    empty = op.torch_symm_mem.empty
    attempts = 0

    def allocate(n: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        nonlocal attempts
        attempts += 1
        if attempts == 2 and failure == "local":
            raise torch.OutOfMemoryError("second allocation failed")
        return empty(n, device=device, dtype=dtype)

    def reduce(tensor: torch.Tensor, *, op: object, group: object) -> None:
        if attempts == 2 and failure == "peer":
            tensor.fill_(1)

    # Capacity 4 belongs to a previous layer. Capacity 8 succeeds, then 16 fails.
    sizes = {4: 128, 8: 256, 16: 512}
    with monkeypatch.context() as patch:
        patch.setattr(op.torch_symm_mem, "empty", allocate)
        patch.setattr(op.dist, "all_reduce", reduce)
        with pytest.raises(RuntimeError, match="second allocation failed|A peer failed"):
            op.get_megamoe_symm_providers(sizes, **layout)

    assert attempts == 2
    assert list(op._MEGAMOE_SYMM_PROVIDER_CACHE.values()) == [first]
    before_retry = len(symmetric_providers.rendezvous)
    providers = op.get_megamoe_symm_providers(sizes, **layout)
    assert providers[4] is first
    assert len(symmetric_providers.rendezvous) == before_retry + 2
    assert op.get_megamoe_symm_providers(sizes, **layout) == providers
    assert len(symmetric_providers.rendezvous) == before_retry + 2


def test_symmetric_workspaces_share_storage_but_close_independently(
    symmetric_providers: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tensorrt_llm._torch.moe.core.mega_moe import workspace
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
    from tensorrt_llm.llmapi.llm_args import SleepConfig

    op = symmetric_providers.op
    group = symmetric_providers.layout["process_group"]
    monkeypatch.setattr(workspace, "_ep_group", lambda mapping: group)
    monkeypatch.setattr(
        op,
        "query_megamoe_kernel_properties",
        lambda **kw: op.MegaMoeKernelProperties(128, True, False),
    )
    launch = Mock()
    monkeypatch.setattr(workspace, "run_cutedsl_megamoe_nvfp4", launch)
    mapping = SimpleNamespace(moe_ep_size=2, moe_ep_rank=0, moe_tp_size=1, moe_cluster_size=1)
    problem = workspace.MegaMoeProblem(
        world_size=2,
        local_rank=0,
        top_k=2,
        hidden=128,
        intermediate=64,
        local_experts=2,
        apply_topk_in_fc1=True,
    )
    first = workspace.SymmWorkspace(mapping, problem=problem, max_num_tokens=64, sm=107)
    second = workspace.SymmWorkspace(mapping, problem=problem, max_num_tokens=64, sm=107)
    live = first.select_bucket(37)
    first.prime(live, object())
    launch.assert_called_once()
    live.bufs.shared_workspace.fill_(17)
    first.close()
    with pytest.raises(RuntimeError, match="closed"):
        first.select_bucket(37)

    # Resolve the sibling's views only after the first layer has dropped its own.
    sibling = second.select_bucket(37)
    assert sibling.bufs.shared_workspace.data_ptr() == live.bufs.shared_workspace.data_ptr()
    assert (sibling.bufs.shared_workspace == 17).all()
    assert sibling.bufs.topk_idx_local.data_ptr() != live.bufs.topk_idx_local.data_ptr()
    second.prime(sibling, object())
    launch.assert_called_once()

    model = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
    model[0].workspace, model[1].workspace = first, second
    executor = object.__new__(PyExecutor)
    executor.model_engine = SimpleNamespace(model=model)
    executor.draft_model_engine = None
    executor.llm_args = SimpleNamespace(sleep_config=SleepConfig())
    with pytest.raises(ValueError, match="sleep_config.*MegaMoE symmetric workspace"):
        executor._validate_moe_a2a_checkpoint_support()
    second.close()
    executor._validate_moe_a2a_checkpoint_support()


# uGPU layout dispatch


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
def test_bf16_localized_query_and_runner_share_consumer(
    op: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    layout: str,
    capacity: int,
    die_smid_mask: tuple | None,
) -> None:
    kernels = sys.modules["tensorrt_llm._torch.moe.kernels.megamoe_kernels"]
    for name, metadata in (
        ("BlackwellInferenceMegaMoE", _UgpuGenericMetadata),
        ("RubinInferenceMegaMoE", _UgpuGenericMetadata),
        ("RubinInferenceGenphaseMegaMoE", _UgpuGenphaseMetadata),
    ):
        monkeypatch.setattr(kernels, name, metadata)
        monkeypatch.setattr(op, name, metadata, raising=False)
    calls = []
    original = op._construct_megamoe_kernel

    def construct(**kwargs: object) -> tuple:
        calls.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(op, "_construct_megamoe_kernel", construct)
    monkeypatch.setattr(op, "_megamoe_ugpu_die_smid_mask", lambda: die_smid_mask)
    problem = _ugpu_problem(ugpu_weight_layout=layout, max_tokens_per_rank=capacity)
    query = {
        key: value for key, value in problem.items() if key not in {"local_rank", "output_dtype"}
    }
    properties = op.query_megamoe_kernel_properties(**query)
    assert (properties.shared_workspace_bytes, properties.supports_direct_inputs) == (
        (512, True) if capacity <= 1024 else (1024, False)
    )
    runner = op.Sm100MegaMoENvfp4Runner(**problem)
    # Generic (prefill) buckets keep the baseline's default tactic; only genphase pins one.
    tactic = (
        op._megamoe_ugpu_tactic()
        if capacity <= 1024
        else op._default_megamoe_tactic_for_key(runner._tactic_lookup_key(), num_tokens=capacity)
    )
    assert (tactic == op._megamoe_ugpu_tactic()) == (capacity <= 1024)
    resolve = Mock(side_effect=RuntimeError("stop before launch"))
    monkeypatch.setattr(runner, "_resolve_kernel_descriptor", resolve)
    with pytest.raises(RuntimeError, match="stop before launch"):
        runner.forward(
            [SimpleNamespace(shape=(capacity,))] * 12, peer_offsets=[0] * runner.world_size
        )
    resolve.assert_called_once_with(tactic, allow_fallback=False)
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
    ordinary = op.Sm100MegaMoENvfp4Runner(**{**problem, "ugpu_weight_layout": "none"})
    assert runner.unique_id() != ordinary.unique_id()
    # Default tactic tables are keyed without the layout.
    assert runner._tactic_lookup_key() == ordinary._tactic_lookup_key()
    # A device whose dies map differently keeps the rank-identical unique_id() but gets its own
    # kernel, descriptor and workspace cache entries; the default path never reads the mask.
    key, ordinary_key = runner._tactic_cache_key(tactic), ordinary._tactic_cache_key(tactic)
    monkeypatch.setattr(op, "_megamoe_ugpu_die_smid_mask", lambda: (3, 0, 0, 0))
    assert op.Sm100MegaMoENvfp4Runner(**problem).unique_id() == runner.unique_id()
    assert runner._tactic_cache_key(tactic) != key
    assert ordinary._tactic_cache_key(tactic) == ordinary_key


def test_megamoe_streamed_coverage_survives_per_expert_drain() -> None:
    """MegaMoE's coverage check must not be defeated by draining the stashes.

    ``finalize_streamed_expert`` drains each slot's staged w3_w1 halves as soon
    as it lands, so the second copy of the routed-expert weights stays bounded
    by the experts in flight. That is what makes EP8 fit: at EP16 the unbounded
    staging survived on 56 rank-local experts, at EP8 it is 112 and the DEP8
    disagg gen worker OOM'd inside setup_engine with the whole card free
    beforehand.

    The drain was previously blocked because ``_streamed_coverage`` decided
    which slots a load had populated by COUNTING staged dict entries -- so
    draining would report 0/N and turn a complete load into a spurious
    "partially covered" error. This asserts the two are now disentangled:
    coverage comes from ``_streamed_expert_slots`` for a streamed load, which
    records the same fact and survives draining.

    Pure bookkeeping, so it needs no GPU and no EP rendezvous.
    """
    from tensorrt_llm._torch.moe.fused_moe.quantization import NVFP4MegaMoECuteDslMethod

    n_slots = 4
    method = NVFP4MegaMoECuteDslMethod.__new__(NVFP4MegaMoECuteDslMethod)

    def _fake_module() -> SimpleNamespace:
        m = SimpleNamespace()
        m.w3_w1_weight = SimpleNamespace(data=torch.zeros(n_slots, 8, 4, dtype=torch.uint8))
        m.w3_w1_weight_scale = SimpleNamespace(data=torch.zeros(n_slots, 8, 4, dtype=torch.uint8))
        m.w2_weight = SimpleNamespace(data=torch.zeros(n_slots, 4, 4, dtype=torch.uint8))
        m.w2_weight_scale = SimpleNamespace(data=torch.zeros(n_slots, 4, 4, dtype=torch.uint8))
        # w2 is written through directly; its coverage is row-pointer based and
        # is unaffected by this change. Mark every row covered.
        m._streamed_w2_covered = {m.w2_weight.data[i].data_ptr() for i in range(n_slots)}
        m._streamed_w2_scale_covered = {
            m.w2_weight_scale.data[i].data_ptr() for i in range(n_slots)
        }
        return m

    # ---- streamed load, stashes fully drained: must report FULL coverage.
    drained = _fake_module()
    drained.tmp_cutlass_w3_w1_weights = {}
    drained.tmp_cutlass_w3_w1_weight_scales = {}
    drained._streamed_expert_slots = set(range(n_slots))
    cov = method._streamed_coverage(drained)
    assert cov == {
        "w3_w1_weight": n_slots,
        "w3_w1_weight_scale": n_slots,
        "w2_weight": n_slots,
        "w2_weight_scale": n_slots,
    }, f"drained streamed load must read as fully covered, got {cov}"

    # ---- a genuinely partial streamed load must still read as partial, so the
    # drain does not turn the check into a rubber stamp.
    partial = _fake_module()
    partial.tmp_cutlass_w3_w1_weights = {}
    partial.tmp_cutlass_w3_w1_weight_scales = {}
    partial._streamed_expert_slots = {0, 1}
    cov = method._streamed_coverage(partial)
    assert cov["w3_w1_weight"] == 2 and cov["w3_w1_weight_scale"] == 2, cov

    # ---- whole-checkpoint load (never streams, never drains): the stash count
    # is still the source of truth, and a half-staged entry still does not count.
    whole = _fake_module()
    whole._streamed_expert_slots = set()
    wbase = whole.w3_w1_weight.data.storage().data_ptr()
    sbase = whole.w3_w1_weight_scale.data.storage().data_ptr()
    whole.tmp_cutlass_w3_w1_weights = {
        (wbase, i): {"w1": 1, "w3": 1, "dst": None} for i in range(n_slots)
    }
    whole.tmp_cutlass_w3_w1_weight_scales = {
        (sbase, i): {"w1": 1, "w3": 1, "dst": None} for i in range(n_slots - 1)
    }
    whole.tmp_cutlass_w3_w1_weight_scales[(sbase, n_slots - 1)] = {"w1": 1, "dst": None}
    cov = method._streamed_coverage(whole)
    assert cov["w3_w1_weight"] == n_slots, cov
    assert cov["w3_w1_weight_scale"] == n_slots - 1, (
        "a stash entry missing its w3 half must not count as covered",
        cov,
    )


def test_megamoe_overrides_finalize_streamed_expert() -> None:
    """MegaMoE must actually drain, and must not interleave when it does.

    Two things a reader could get wrong by copying the Cutlass sibling: it is a
    SIBLING, not a parent, so nothing is inherited; and its scale resolver must
    NOT call block_scale_interleave -- MegaMoE's kernel does its own 16-atom
    gate/up interleave and to_blocked swizzle in _build_mega_format_weights, so
    interleaving here would apply it twice.
    """
    import inspect

    from tensorrt_llm._torch.moe.fused_moe.quantization import (
        NVFP4CutlassFusedMoEMethod,
        NVFP4FusedMoEMethod,
    )
    from tensorrt_llm._torch.moe.fused_moe.quantization import NVFP4MegaMoECuteDslMethod as MegaMoE

    assert not issubclass(MegaMoE, NVFP4CutlassFusedMoEMethod), (
        "MegaMoE is a sibling of the Cutlass method, not a child; if this ever "
        "changes, re-check which staging behaviour it inherits"
    )
    assert issubclass(MegaMoE, NVFP4FusedMoEMethod)
    assert "_finalize_staged_w3_w1_expert" in NVFP4FusedMoEMethod.__dict__

    for name in (
        "finalize_streamed_expert",
        "_resolve_staged_w3_w1_weight",
        "_resolve_staged_w3_w1_weight_scale",
    ):
        assert name in MegaMoE.__dict__, f"MegaMoE must define its own {name}"

    for method in (NVFP4CutlassFusedMoEMethod, MegaMoE):
        finalize_src = inspect.getsource(method.finalize_streamed_expert)
        assert "self._finalize_staged_w3_w1_expert" in finalize_src, (
            f"{method.__name__} must delegate staged draining to the shared helper"
        )

    scale_src = inspect.getsource(MegaMoE._resolve_staged_w3_w1_weight_scale)
    assert "_interleave_w3_w1_weight_scale" not in scale_src, (
        "MegaMoE's scale resolver must not interleave; the kernel does that itself"
    )
    # The Cutlass sibling's does, which is what makes the distinction load-bearing.
    assert "_interleave_w3_w1_weight_scale" in inspect.getsource(
        NVFP4CutlassFusedMoEMethod._resolve_staged_w3_w1_weight_scale
    )
