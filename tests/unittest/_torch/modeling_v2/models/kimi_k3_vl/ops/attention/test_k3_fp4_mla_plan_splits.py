# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""K3's generation KV update plans the FP4 MLA backend's packed split plan with the decode's 8 KV splits.

The first FP4 MLA kernel of a generation step (``kernels/k3r_fp4_mla/fp4_mla_kv_append``) writes the
backend's packed split plan fused with the generation lengths. K3's packed decode always runs 8 task slots
per request (``ops/attention/_fp4_mla_decode._SPLITS``), the backend's plan with
``TRTLLM_FP4_MLA_SPLIT_KV=8``. The KV update takes the plan geometry from the
family (``_fp4_mla_decode.backend_plan_geometry``): the backend's geometry with the count fixed, so no
environment variable decides it and the backend's ``packed_plan`` stays as it is. Host side, with the kernel
modules stubbed.
"""

import importlib
import inspect
import sys
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.cpu_only

_FAMILY = "tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl"
_REDUCE = "tensorrt_llm._torch.attention.backends.fp4_mla.fp4_mla_packed_reduce"
_FAMILY_REDUCE = f"{_FAMILY}.kernels.k3r_fp4_mla.fp4_mla_packed_reduce"
_SPLIT_KV_ENV = "TRTLLM_FP4_MLA_SPLIT_KV"
_SM_COUNT = 212


def _rows_per_seq(heads, query_len):
    return 0 if heads * query_len > 1024 else -(-heads * query_len // 128) * 128


def _modules(monkeypatch):
    """The backend's packed_plan and the family decode, with the kernel modules and the device stubbed."""
    from tensorrt_llm._torch.attention.backends.fp4_mla import packed_plan

    decode = importlib.import_module(f"{_FAMILY}.ops.attention._fp4_mla_decode")
    kernel = SimpleNamespace(_select_runtime_kv_profile=lambda kv: 1 << (kv - 1).bit_length())
    reduce = SimpleNamespace(packed_plan_length=lambda requests, tasks: 3 + requests + 3 * tasks)
    for module in (packed_plan, decode):
        monkeypatch.setattr(module, "_fp4_mla_cutedsl_kernel_module", lambda: kernel)
        monkeypatch.setattr(module, "_get_sm_count", lambda device: _SM_COUNT)
        monkeypatch.setattr(module, "_fp4_mla_packed_rows_per_seq", _rows_per_seq)
    monkeypatch.setattr(decode, "_reduce_module", lambda: reduce)
    monkeypatch.setitem(sys.modules, _REDUCE, reduce)
    # The workspace helper asks whether a CUDA graph is being captured; CPU nodes have no device.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return packed_plan, decode


def _metadata(num_requests, is_cuda_graph=True):
    state = SimpleNamespace(
        device_page_table=True,
        page_table_stride=3904,
        generation_kv_lens=torch.zeros(num_requests, dtype=torch.int32),
        workspaces={"_fp4_mla_packed_plan": torch.empty(1 << 16, dtype=torch.int32)},
        packed_split=None,
    )
    return SimpleNamespace(page_size=128, is_cuda_graph=is_cuda_graph, fp4_mla_state=state)


def _geometry(fn, metadata, num_requests, num_heads, query_len):
    return fn(
        metadata,
        num_heads=num_heads,
        query_len=query_len,
        num_requests=num_requests,
        device=torch.device("cpu"),
        helix_kv_bounds=None,
    )


# (requests, heads, query length): helix8 MTP7 (96 heads x 8), dep16 MTP5 (6 heads x 6) at its batch sizes.
_SHAPES = [(1, 96, 8), (2, 96, 8), (4, 96, 8), (16, 96, 8), (1, 6, 6), (8, 6, 6), (16, 6, 6)]


@pytest.mark.parametrize("is_cuda_graph", [True, False])
@pytest.mark.parametrize("env", [None, "auto", "3"])
def test_family_geometry_is_the_backend_geometry_planned_with_8(monkeypatch, env, is_cuda_graph):
    """Under any environment the family's geometry equals the backend's with
    ``TRTLLM_FP4_MLA_SPLIT_KV=8``: same splits, task-length cap, KV profile, capacity, plan buffer and key."""
    packed_plan, decode = _modules(monkeypatch)
    for shape in _SHAPES:
        metadata = _metadata(shape[0], is_cuda_graph)
        if env is None:
            monkeypatch.delenv(_SPLIT_KV_ENV, raising=False)
        else:
            monkeypatch.setenv(_SPLIT_KV_ENV, env)
        family = _geometry(decode.backend_plan_geometry, metadata, *shape)
        monkeypatch.setenv(_SPLIT_KV_ENV, "8")
        backend = _geometry(packed_plan._fp4_mla_packed_plan_geometry, metadata, *shape)
        assert isinstance(family, packed_plan._PackedPlanGeometry), shape
        assert family.splits == decode._SPLITS == 8, shape
        assert family._replace(plan=None) == backend._replace(plan=None), shape
        # The same workspace buffer (the workspace hands out a fresh view per call).
        assert family.plan.data_ptr() == backend.plan.data_ptr(), shape
        assert family.plan.shape == backend.plan.shape, shape


def test_without_the_fixed_count_the_selection_is_not_always_8(monkeypatch):
    """What the K3 generation servers would plan with the backend's own selection: fixing the count matters."""
    packed_plan, _ = _modules(monkeypatch)
    monkeypatch.delenv(_SPLIT_KV_ENV, raising=False)
    selected = {
        shape: _geometry(
            packed_plan._fp4_mla_packed_plan_geometry, _metadata(shape[0]), *shape
        ).splits
        for shape in _SHAPES
    }
    assert any(n != 8 for n in selected.values()), selected


def test_no_packed_geometry_without_packed_rows(monkeypatch):
    _, decode = _modules(monkeypatch)
    assert (
        _geometry(decode.backend_plan_geometry, _metadata(4), 4, 96, 16) is None
    )  # 1536 rows > 1024


@pytest.mark.parametrize(
    ("num_requests", "is_cuda_graph", "expected_capacity"),
    [(1, True, 8), (1, False, 32), (4, True, 32)],
)
def test_ull_plan_uses_its_metadata_workspace(
    monkeypatch, num_requests, is_cuda_graph, expected_capacity
):
    decode = importlib.import_module(f"{_FAMILY}.ops.attention._fp4_mla_decode_ull")
    kernel = SimpleNamespace(
        SMEM_P4_PAGE_PLAN_PROFILE_KV=4096,
        _select_runtime_kv_profile=lambda kv: 1 << (kv - 1).bit_length(),
    )
    seen_capacity = []

    def packed_plan_length(requests, tasks):
        seen_capacity.append(tasks)
        return 3 + requests + 3 * tasks

    reduce = SimpleNamespace(packed_plan_length=packed_plan_length)
    monkeypatch.setattr(decode, "cutedsl_backend", lambda: True)
    monkeypatch.setattr(decode, "_kernel_module", lambda: kernel)
    monkeypatch.setattr(decode, "_reduce_module", lambda: reduce)
    monkeypatch.setattr(decode, "_packed_wave_tasks", lambda device, m_tiles: _SM_COUNT // 2)
    monkeypatch.setattr(decode, "_get_sm_count", lambda device: _SM_COUNT)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: is_cuda_graph)

    metadata = _metadata(num_requests, is_cuda_graph)
    plan = _geometry(decode.packed_plan_geometry, metadata, num_requests, 96, 8)
    assert plan is not None and plan.splits == 8
    assert seen_capacity == [expected_capacity]
    assert plan.plan.data_ptr() == metadata.fp4_mla_state.workspaces[decode._PLAN_WS].data_ptr()


def test_ull_run_packed_decode_uses_metadata_workspaces(monkeypatch) -> None:
    decode = importlib.import_module(f"{_FAMILY}.ops.attention._fp4_mla_decode_ull")
    seen: dict[str, tuple[torch.Tensor, ...]] = {}

    def fake_decode(*args, split_kv_buffers, **kwargs) -> None:
        seen["buffers"] = split_kv_buffers

    def fake_reduce(partial, maxima, sums, *args, **kwargs) -> None:
        seen["reduced"] = (partial, maxima, sums)

    module = SimpleNamespace(
        packed_query_rows=lambda heads, qlen: (heads * qlen, 128),
        FP4_MLA_P_GLOBAL_SCALE=1.0,
        LAUNCH_DEPENDENTS_EPILOGUE=False,
        SPLIT_PARTIAL_DTYPES=(),
        run_trtllm_fp4_mla_decode_packed=fake_decode,
    )
    reduce = SimpleNamespace(
        UllDeferredPackedReduce=SimpleNamespace(active=lambda: None),
        reduce_packed_splits=fake_reduce,
    )
    monkeypatch.setattr(decode, "_reduce_module", lambda: reduce)
    monkeypatch.setattr(decode, "_get_sm_count", lambda device: _SM_COUNT)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    metadata = _metadata(1, is_cuda_graph=True)
    metadata.forward_scratch_buffers = {}
    metadata.get_empty = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("packed decode workspaces must stay metadata-owned (shared=False)")
    )
    plan = torch.zeros(32, dtype=torch.int32)
    plan_geometry = decode.PackedPlanGeometry(
        num_requests=1,
        query_len=1,
        splits=2,
        wave_tasks=4,
        profile_tiles=1,
        task_capacity=4,
        split_kv_len=128,
        helix_kv_bounds=None,
        plan=plan,
        key=("matched",),
        lpt_m_tiles=0,
        lpt_wave_clusters=0,
        wave_plan=False,
    )
    metadata.fp4_mla_state.packed_plan_key = plan_geometry.key
    empty = torch.empty(1, dtype=torch.float32)
    output = torch.empty((1, 8, 512), dtype=torch.bfloat16)

    decode._run_packed_decode(
        module,
        metadata,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        output,
        num_heads=8,
        query_len=1,
        num_requests=1,
        rows_per_seq=128,
        sm_scale=1.0,
        v_page_offset=0,
        helix_kv_bounds=None,
        softmax_stats_tensor=None,
        plan_geometry=plan_geometry,
        metadata_launches=0,
    )

    partial, maxima, sums = seen["buffers"]
    assert seen["reduced"] == seen["buffers"]
    ws = metadata.fp4_mla_state.workspaces
    assert partial.data_ptr() == ws[decode._PARTIAL_WS].data_ptr()
    assert maxima.data_ptr() == ws[decode._MAXIMA_WS].data_ptr()
    assert sums.data_ptr() == ws[decode._SUMS_WS].data_ptr()


def test_kv_update_plans_with_the_family_geometry():
    decode = importlib.import_module(f"{_FAMILY}.ops.attention._fp4_mla_decode")
    append = importlib.import_module(f"{_FAMILY}.kernels.k3r_fp4_mla.fp4_mla_kv_append")
    assert decode._SPLITS == 8
    assert append.backend_plan_geometry is decode.backend_plan_geometry
    source = inspect.getsource(append._scatter_generation_kv_only_2d)
    assert source.count("backend_plan_geometry(") == 1
    assert "_fp4_mla_packed_plan_geometry" not in inspect.getsource(append)


def test_ull_v_packed_page_offsets_read_fp4_mla_cache_layout():
    """Both ULL FP4 MLA cache update and decode look up V-packed/V-scale layer offsets through
    ``fp4_mla_cache_layout(kv_cache_manager)``, matching the V2 hybrid cache manager layout."""
    for mod_name, attrs in (
        ("ops.attention._fp4_mla_cache_update", ("get_mla_v_packed_page_offset",)),
        (
            "ops.attention._fp4_mla_decode_ull",
            ("get_mla_v_packed_page_offset", "get_mla_v_scale_page_offset"),
        ),
    ):
        source = inspect.getsource(importlib.import_module(f"{_FAMILY}.{mod_name}"))
        assert "fp4_mla_cache_layout(" in source, mod_name
        for attr in attrs:
            assert attr in source, (mod_name, attr)
            assert f'getattr(kv_cache_manager, "{attr}"' not in source, (mod_name, attr)
            assert f'getattr(metadata.kv_cache_manager, "{attr}"' not in source, (mod_name, attr)
