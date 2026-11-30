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
"""CPU contracts for the MegaMoE shared tmp buffer.

The generic kernels' per-launch data comes from one buffer per device that every bucket, tactic and
layer shares, instead of a tail on each local workspace. Workspaces live on the meta device here:
only sizes, sharing and the growth rules are checked, never contents.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from _torch.moe.moe_test_utils import MoeBackendType

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_utils import MetaInitMode
from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op_module
from tensorrt_llm._torch.moe.fused_moe import RenormalizeMoeRoutingMethod
from tensorrt_llm._torch.moe.fused_moe.mega_moe import MegaMoECuteDsl
from tensorrt_llm._torch.moe.fused_moe.mega_moe import mega_moe_cute_dsl as backend_module
from tensorrt_llm.mapping import Mapping

pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.skipif(
        not op_module.IS_MEGAMOE_OP_AVAILABLE, reason="Requires the MegaMoE CuTe DSL op"
    ),
]

META = torch.device("meta")


def _kernel(local_bytes: int, tmp_bytes: int = 0):
    """A kernel's workspace interface; ``tmp_bytes=0`` is a kernel without a tmp buffer."""
    kernel = SimpleNamespace(
        get_workspace_sizes=lambda: (local_bytes, 4096),
        require_zero_workspace_leading_bytes=(64, 64),
    )
    if tmp_bytes:
        kernel.get_tmp_buffer_bytes = lambda: tmp_bytes
    return kernel


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(op_module, "_MEGAMOE_TMP_ARENA", {})
    monkeypatch.setattr(op_module, "_MEGAMOE_TMP_ARENA_BYTES", {})
    monkeypatch.setattr(op_module, "_MEGAMOE_LOCAL_WORKSPACE_CACHE", {})
    monkeypatch.setattr(op_module, "_MEGAMOE_TUNING_WORKSPACE_KEYS", set())
    monkeypatch.setattr(op_module, "_MEGAMOE_GRAPH_CAPTURE_SEEN", False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    _tuning(monkeypatch, False)


def _tuning(monkeypatch: pytest.MonkeyPatch, on: bool) -> None:
    tuner = SimpleNamespace(is_tuning_mode=on)
    monkeypatch.setattr(op_module, "AutoTuner", SimpleNamespace(get=lambda: tuner))


def _workspace(kernel, key, latch: bool = False) -> torch.Tensor:
    return op_module._get_or_alloc_local_workspace(
        kernel, cache_key=key, device=META, latch_in_tuning_mode=latch
    )


def test_buckets_share_one_tmp_buffer_sized_for_the_largest() -> None:
    small, large = _kernel(1024, 3 << 20), _kernel(2048, 10 << 20)
    small_ws, large_ws = _workspace(small, "small"), _workspace(large, "large")
    # The local workspaces keep only the kernel state; their tmp data is one shared buffer.
    assert small_ws.numel() == 1024 and large_ws.numel() == 2048
    tmp = op_module._megamoe_tmp_view(small_ws, small)
    assert tmp is op_module._megamoe_tmp_view(large_ws, large)
    assert tmp.numel() == 10 << 20


def test_the_first_launch_allocates_the_noted_size_once() -> None:
    op_module.note_megamoe_tmp_arena_bytes(10 << 20, META)
    op_module.note_megamoe_tmp_arena_bytes(4 << 20, META)
    assert not op_module._MEGAMOE_TMP_ARENA
    kernels = [_kernel(512 * i, (i + 1) << 20) for i in range(1, 6)]
    views = [op_module._megamoe_tmp_view(_workspace(k, i), k) for i, k in enumerate(kernels)]
    assert all(view is views[0] for view in views) and views[0].numel() == 10 << 20
    assert op_module._MEGAMOE_TMP_ARENA == {"meta": views[0]}


def test_a_buffer_on_another_device_does_not_count() -> None:
    """A meta tensor made under MetaInitMode has address 0 and must never reach a launch."""
    op_module._MEGAMOE_TMP_ARENA["cpu"] = torch.empty(4 << 20, dtype=torch.uint8, device=META)
    arena = op_module.reserve_megamoe_tmp_arena(1 << 20, torch.device("cpu"))
    assert arena.device == torch.device("cpu") and arena.numel() == 1 << 20
    assert op_module._MEGAMOE_TMP_ARENA == {"cpu": arena}


def test_growing_the_buffer_waits_for_the_launches_using_it(monkeypatch) -> None:
    """Earlier launches may still use the outgrown buffer, on another stream than the one that
    grows it, so it is dropped only after every launch has finished."""
    cuda0 = torch.device("cuda", 0)
    smaller = Mock(spec=torch.Tensor, is_cuda=True, device=cuda0)
    smaller.numel.return_value = 1 << 20
    op_module._MEGAMOE_TMP_ARENA["cuda:0"] = smaller
    waited = []
    monkeypatch.setattr(
        torch.cuda,
        "synchronize",
        lambda device: waited.append((device, op_module._MEGAMOE_TMP_ARENA["cuda:0"] is smaller)),
    )
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda n, dtype, device: empty(n, dtype=dtype, device=META))
    grown = op_module.reserve_megamoe_tmp_arena(2 << 20, cuda0)
    assert waited == [(cuda0, True)]
    assert op_module._MEGAMOE_TMP_ARENA == {"cuda:0": grown} and grown.numel() == 2 << 20


def test_kernels_without_a_tmp_buffer_are_unchanged() -> None:
    kernel = _kernel(4096)
    workspace = _workspace(kernel, "genphase")
    assert workspace.numel() == 4096
    assert op_module._megamoe_tmp_view(workspace, kernel) is None
    assert not op_module._MEGAMOE_TMP_ARENA


@pytest.mark.parametrize("fits", [True, False])
def test_tuning_candidates_use_the_buffer_but_never_grow_it(monkeypatch, fits) -> None:
    """A candidate's workspace is freed with it, so it may use the shared buffer but not grow it."""
    arena = op_module.reserve_megamoe_tmp_arena(4 << 20, META)
    _tuning(monkeypatch, True)
    kernel = _kernel(1000, (4 if fits else 6) << 20)
    workspace = _workspace(kernel, "candidate", latch=True)
    offset, nbytes = op_module._megamoe_tmp_buffer_span(kernel)
    if fits:
        assert workspace.numel() == 1000
        assert op_module._megamoe_tmp_view(workspace, kernel) is arena
    else:
        assert workspace.numel() == offset + nbytes
        assert op_module._megamoe_tmp_view(workspace, kernel).numel() == nbytes
    assert op_module._MEGAMOE_TMP_ARENA["meta"] is arena and arena.numel() == 4 << 20
    assert "candidate" in op_module._MEGAMOE_TUNING_WORKSPACE_KEYS


def test_the_buffer_never_moves_after_a_capture(monkeypatch) -> None:
    arena = op_module.reserve_megamoe_tmp_arena(1 << 20, META)
    monkeypatch.setattr(op_module, "_MEGAMOE_GRAPH_CAPTURE_SEEN", True)
    assert op_module.reserve_megamoe_tmp_arena(1 << 20, META) is arena
    assert op_module.reserve_megamoe_tmp_arena(2 << 20, META) is None
    # A launch that needs more after a capture gets a tail of its own; the buffer stays put.
    kernel = _kernel(1000, 2 << 20)
    workspace = _workspace(kernel, "late")
    offset, nbytes = op_module._megamoe_tmp_buffer_span(kernel)
    assert workspace.numel() == offset + nbytes
    assert op_module._MEGAMOE_TMP_ARENA["meta"] is arena


def _backend(monkeypatch: pytest.MonkeyPatch, ep_size: int) -> MegaMoECuteDsl:
    """A Rubin backend without weights, at ``ep_size`` with a placeholder EP group."""
    monkeypatch.delenv("MEGAMOE_UGPU_LAYOUT", raising=False)
    monkeypatch.delenv("MEGAMOE_COMBINE_FORMAT", raising=False)
    monkeypatch.setattr(backend_module, "get_sm_version", lambda: 107)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    backend = MegaMoECuteDsl(
        routing_method=RenormalizeMoeRoutingMethod(top_k=2),
        num_experts=8,
        hidden_size=512,
        intermediate_size=512,
        dtype=torch.bfloat16,
        model_config=ModelConfig(
            mapping=Mapping(world_size=1, rank=0, tp_size=1, moe_tp_size=1, moe_ep_size=1),
            moe_backend=MoeBackendType.MEGAMOE_CUTEDSL.value,
            skip_create_weights_in_init=True,
        ),
        init_load_balancer=False,
    )
    backend.ep_size = ep_size
    backend._ep_pg = object()
    return backend


def test_the_backend_notes_the_largest_bucket_and_allocates_nothing(monkeypatch) -> None:
    """The model loader builds the model inside MetaInitMode, which turns empty() into a meta tensor
    (address 0) and afterwards materializes only module parameters and buffers."""
    backend = _backend(monkeypatch, ep_size=4)
    tmp_by_bucket = {1024: 0, 4096: 3 << 20, 32768: 10 << 20}
    backend._maxt_buckets = sorted(tmp_by_bucket)
    query = Mock(
        side_effect=lambda **kw: op_module.MegaMoeKernelProperties(
            128, False, False, tmp_by_bucket[kw["max_tokens_per_rank"]]
        )
    )
    monkeypatch.setattr(op_module, "query_megamoe_kernel_properties", query)
    monkeypatch.setattr(op_module, "get_megamoe_symm_provider", Mock())
    with MetaInitMode():
        backend._alloc_symm_provider()
    assert [call.kwargs["max_tokens_per_rank"] for call in query.call_args_list] == [
        1024,
        4096,
        32768,
    ]
    assert not op_module._MEGAMOE_TMP_ARENA
    assert op_module._MEGAMOE_TMP_ARENA_BYTES == {"cuda:0": 10 << 20}


class _Scratch:
    """A profiling scratch provider; the backend holds it by weak reference."""


@pytest.mark.parametrize("tactic_autotune", [True, False])
def test_the_backend_allocates_one_profiling_scratch_at_build(monkeypatch, tactic_autotune) -> None:
    """With the autotune opt-in one symmetric profiling scratch serves every bucket: the largest
    bucket's rows and the largest shared workspace, allocated at build, where its rendezvous is a
    collective every rank reaches (MOE_DEVELOPER_GUIDE.md: no symmetric allocation from run_moe)."""
    backend = _backend(monkeypatch, ep_size=4)
    backend.tactic_autotune = tactic_autotune
    shared_by_bucket = {1024: 300, 4096: 200, 32768: 100}
    backend._maxt_buckets = sorted(shared_by_bucket)
    query = Mock(
        side_effect=lambda **kw: op_module.MegaMoeKernelProperties(
            shared_by_bucket[kw["max_tokens_per_rank"]], False, False
        )
    )
    allocated = []

    def allocate(**kwargs):
        allocated.append((kwargs, _Scratch()))
        return allocated[-1][1]

    monkeypatch.setattr(op_module, "query_megamoe_kernel_properties", query)
    monkeypatch.setattr(op_module, "get_megamoe_symm_provider", Mock())
    monkeypatch.setattr(op_module, "get_megamoe_profiling_scratch", allocate)
    with MetaInitMode():
        backend._alloc_symm_provider()
    if tactic_autotune:
        assert [kwargs["max_tokens_per_rank"] for kwargs, _ in allocated] == [32768]
        assert allocated[0][0]["shared_workspace_bytes"] == 300
        assert backend._profiling_scratch_provider_ref() is allocated[0][1]
    else:
        assert not allocated and backend._profiling_scratch_kwargs is None


@pytest.mark.parametrize("rung_tmp_mib", [21, 6])
def test_a_rung_that_would_grow_the_tmp_buffer_is_dropped(monkeypatch, rung_tmp_mib) -> None:
    """A rung whose launches take more tmp buffer than the cap's (21 vs 12) leaves the ladder at
    build; one that fits (6) stays."""
    backend = _backend(monkeypatch, ep_size=16)
    tmp_by_bucket = {1024: 0, 4096: 5 << 20, 16384: rung_tmp_mib << 20, 32768: 12 << 20}
    backend._maxt_buckets = sorted(tmp_by_bucket)
    query = Mock(
        side_effect=lambda **kw: op_module.MegaMoeKernelProperties(
            128, False, False, tmp_by_bucket[kw["max_tokens_per_rank"]]
        )
    )
    provider = Mock()
    monkeypatch.setattr(op_module, "query_megamoe_kernel_properties", query)
    monkeypatch.setattr(op_module, "get_megamoe_symm_provider", provider)
    backend._alloc_symm_provider()
    kept = [1024, 4096, 32768] if rung_tmp_mib > 12 else [1024, 4096, 16384, 32768]
    assert backend._maxt_buckets == kept
    assert [call.kwargs["max_tokens_per_rank"] for call in provider.call_args_list] == kept
    noted = max(tmp_by_bucket[b] for b in kept)
    assert op_module._MEGAMOE_TMP_ARENA_BYTES == {"cuda:0": noted}
