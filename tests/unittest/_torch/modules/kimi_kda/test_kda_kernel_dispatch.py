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
"""CPU unit tests for KDAKernelDispatch routing and mixer weight finalization."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("fla")

from tensorrt_llm._torch.modules.kimi_kda import _kda_kernels
from tensorrt_llm._torch.modules.kimi_kda._kda_kernels import (
    KDA_MTP_REPLAY_HISTORY_SIZE,
    KDAKernelDispatch,
)

pytestmark = pytest.mark.cpu_only


def test_for_layer_resolves_env_switches_and_shape_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_kda_kernels, "is_kda_optimized_supported", lambda: True)
    monkeypatch.setattr(_kda_kernels, "is_intree_prefill_available", lambda: True)
    monkeypatch.setattr(_kda_kernels, "is_intree_mtp_available", lambda: True)
    monkeypatch.setenv("TLLM_KDA_ENABLE_OPT_PREFILL", "0")
    monkeypatch.setenv("TLLM_KDA_ENABLE_INDEXED_STATE_POOL", "0")

    dispatch = KDAKernelDispatch.for_layer(
        head_k_dim=128, head_dim=128, conv_kernel=4, gate_lower_bound=-5.0
    )
    assert not dispatch.uses_optimized_prefill
    assert dispatch.uses_optimized_decode
    assert dispatch.uses_optimized_verify
    assert not dispatch.use_indexed_ssm_pool

    # Path mutations by existing tests must immediately reflect in properties.
    dispatch.decode_kernel_path = "fla"
    assert not dispatch.uses_optimized_decode

    monkeypatch.setenv("TLLM_KDA_ENABLE_OPT_PREFILL", "1")
    monkeypatch.setenv("TLLM_KDA_ENABLE_INDEXED_STATE_POOL", "1")
    all_opt = KDAKernelDispatch.for_layer(
        head_k_dim=128, head_dim=128, conv_kernel=4, gate_lower_bound=-5.0
    )
    assert all_opt.uses_optimized_prefill
    assert all_opt.uses_optimized_decode
    assert all_opt.uses_optimized_verify
    assert all_opt.use_indexed_ssm_pool

    # Missing gate_lower_bound must reject optimized decode/verify too (kdaDecodeOp requires a bound).
    bad_bound = KDAKernelDispatch.for_layer(
        head_k_dim=128, head_dim=128, conv_kernel=4, gate_lower_bound=None
    )
    assert not bad_bound.uses_optimized_prefill
    assert not bad_bound.uses_optimized_decode
    assert not bad_bound.uses_optimized_verify
    assert bad_bound.use_indexed_ssm_pool

    bad_shape = KDAKernelDispatch.for_layer(
        head_k_dim=64, head_dim=64, conv_kernel=4, gate_lower_bound=-5.0
    )
    assert not bad_shape.uses_optimized_prefill
    assert not bad_shape.uses_optimized_decode
    assert not bad_shape.uses_optimized_verify


def test_conv_prefill_routes_between_optimized_and_portable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(_kda_kernels, "is_kda_optimized_supported", lambda: True)
    monkeypatch.setattr(_kda_kernels, "is_intree_prefill_available", lambda: True)
    monkeypatch.setattr(_kda_kernels, "is_intree_mtp_available", lambda: False)
    monkeypatch.setattr(_kda_kernels, "_load_prefill_module", lambda: None)
    monkeypatch.setattr(
        _kda_kernels,
        "causal_conv1d_fn",
        lambda *args, **kwargs: (calls.append("portable"), args[0])[1],
    )
    monkeypatch.setattr(
        torch.ops.trtllm,
        "kda_prefill_conv",
        lambda *args: (calls.append("optimized"), (args[0], args[0], args[0]))[1],
        raising=False,
    )

    dispatch = KDAKernelDispatch(use_optimized_prefill=True, use_optimized_decode=False)
    tensor = torch.zeros(4, 12, dtype=torch.bfloat16)
    kwargs = dict(
        packed_conv=tensor,
        conv_weight=torch.zeros(12, 4, dtype=torch.bfloat16),
        conv_pool=torch.zeros(2, 12, 3, dtype=torch.bfloat16),
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
        state_indices=torch.tensor([0], dtype=torch.int32),
        has_initial_states=torch.tensor([False]),
        max_seqlen=4,
    )

    out_opt = dispatch.conv_prefill(**kwargs, fuse_prefill_conv=True)
    assert isinstance(out_opt, tuple) and calls == ["optimized"]

    out_unfused = dispatch.conv_prefill(**kwargs, fuse_prefill_conv=False)
    assert torch.is_tensor(out_unfused) and calls == ["optimized", "portable"]

    dispatch.prefill_kernel_path = "fla"
    out_fla = dispatch.conv_prefill(**kwargs, fuse_prefill_conv=True)
    assert torch.is_tensor(out_fla) and calls == ["optimized", "portable", "portable"]


def test_optimized_only_entries_guard_non_optimized_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_kda_kernels, "is_kda_optimized_supported", lambda: False)
    dispatch = KDAKernelDispatch()

    with pytest.raises(RuntimeError, match="decode_kda called on non-optimized path"):
        dispatch.decode_kda()
    with pytest.raises(RuntimeError, match="mtp_verify called on non-optimized path"):
        dispatch.mtp_verify()


def test_verify_replay_uses_cached_loader_and_default_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(_kda_kernels, "is_kda_optimized_supported", lambda: False)
    monkeypatch.setattr(_kda_kernels, "_load_mtp_replay_fn", lambda: lambda **kw: calls.append(kw))

    dispatch = KDAKernelDispatch()
    dispatch.verify_replay(raw_x="dummy")
    dispatch.verify_replay(raw_x="dummy", history_window=8)

    assert calls == [
        {"history_window": KDA_MTP_REPLAY_HISTORY_SIZE, "raw_x": "dummy"},
        {"history_window": 8, "raw_x": "dummy"},
    ]


def test_finalize_decode_weights_builds_packed_conv_weight_on_fla_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.modules.kimi_kda.kimi_kda_mixer import KimiKDALinearAttention

    monkeypatch.setattr(_kda_kernels, "is_kda_optimized_supported", lambda: False)
    cfg = SimpleNamespace(
        hidden_size=32,
        rms_norm_eps=1e-5,
        linear_attn_config={
            "num_heads": 2,
            "head_dim": 16,
            "short_conv_kernel_size": 4,
            "use_full_rank_gate": True,
            "gate_lower_bound": -5.0,
        },
    )
    mixer = KimiKDALinearAttention(cfg, layer_idx=0)
    assert not mixer._dispatch.uses_optimized_decode
    assert mixer._packed_conv_weight is None

    # Simulate the CUDA device guard without allocating GPU memory or bypassing
    # nn.Module's parameter setter.
    monkeypatch.setitem(
        mixer.q_proj._parameters,
        "weight",
        SimpleNamespace(device=SimpleNamespace(type="cuda")),
    )
    monkeypatch.setattr(
        mixer, "_merge_projection_weights", lambda modules, pad_rows_to=1: torch.empty(1)
    )

    mixer.finalize_decode_weights()

    assert mixer._packed_conv_weight is not None
    assert mixer._packed_conv_weight.shape == (3 * mixer.proj_size, 4)
    assert mixer._mtp_conv_weights is not None and len(mixer._mtp_conv_weights) == 3
    # Optimized-only transposed decode constants stay unbuilt on FLA.
    assert mixer._w_q_t is None
