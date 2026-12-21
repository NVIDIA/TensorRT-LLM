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

import numpy as np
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
        head_k_dim=128, head_dim=128, conv_kernel=4, gate_lower_bound=-5.0, num_heads=6
    )
    assert all_opt.uses_optimized_prefill
    assert all_opt.uses_optimized_decode
    assert all_opt.uses_optimized_verify
    assert all_opt.use_indexed_ssm_pool

    # Zero bound keeps native decode and generic fused verify while disabling optimized prefill.
    zero_bound = KDAKernelDispatch.for_layer(
        head_k_dim=128, head_dim=128, conv_kernel=4, gate_lower_bound=0.0, num_heads=6
    )
    assert not zero_bound.uses_optimized_prefill
    assert zero_bound.uses_optimized_decode
    assert zero_bound.uses_optimized_verify

    # Unsupported rank-local head count routes single-token decode to FLA while keeping verify.
    odd_heads = KDAKernelDispatch.for_layer(
        head_k_dim=128, head_dim=128, conv_kernel=4, gate_lower_bound=-5.0, num_heads=5
    )
    assert odd_heads.uses_optimized_prefill
    assert not odd_heads.uses_optimized_decode
    assert odd_heads.uses_optimized_verify

    # Missing, positive, or non-finite bounds reject optimized prefill, decode, and verify.
    for invalid_bound in (None, 1.0, -1e39, float("nan"), float("-inf"), float("inf")):
        bad_bound = KDAKernelDispatch.for_layer(
            head_k_dim=128,
            head_dim=128,
            conv_kernel=4,
            gate_lower_bound=invalid_bound,
            num_heads=6,
        )
        assert not bad_bound.uses_optimized_prefill
        assert not bad_bound.uses_optimized_decode
        assert not bad_bound.uses_optimized_verify
        assert bad_bound.use_indexed_ssm_pool

    bad_shape = KDAKernelDispatch.for_layer(
        head_k_dim=64, head_dim=64, conv_kernel=4, gate_lower_bound=-5.0, num_heads=6
    )
    assert not bad_shape.uses_optimized_prefill
    assert not bad_shape.uses_optimized_decode
    assert not bad_shape.uses_optimized_verify


def test_portable_prefill_preserves_bounds_outside_the_safe_chunk_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[bool, object]] = []
    monkeypatch.setattr(_kda_kernels, "is_kda_optimized_supported", lambda: False)
    monkeypatch.setattr(
        _kda_kernels,
        "_get_fla_chunk_kda",
        lambda: (
            lambda **kw: (calls.append((kw["safe_gate"], kw["lower_bound"])), (kw["q"], None))[1]
        ),
    )
    dispatch = KDAKernelDispatch()
    q = torch.zeros(1, 4, 2, 16)
    common = dict(
        q=q,
        k=q,
        v=q,
        g=q,
        beta=torch.zeros(1, 4, 2),
        A_log=torch.zeros(2),
        dt_bias=torch.zeros(32),
        scale=1.0,
        initial_state=None,
        cu_seqlens=torch.tensor([0, 4], dtype=torch.int32),
    )

    dispatch.prefill_chunk_kda(**common, safe_gate=False, lower_bound=None)
    dispatch.prefill_chunk_kda(**common, safe_gate=True, lower_bound=-5.0)
    dispatch.prefill_chunk_kda(**common, safe_gate=True, lower_bound=-6.0)
    dispatch.prefill_chunk_kda(**common, safe_gate=True, lower_bound=0.0)
    assert calls == [(False, None), (True, -5.0), (False, -6.0), (False, 0.0)]

    for bad_bound in (1.0, float("nan"), float("-inf"), float("inf")):
        with pytest.raises(ValueError, match="gate_lower_bound"):
            dispatch.prefill_chunk_kda(**common, safe_gate=True, lower_bound=bad_bound)
    assert len(calls) == 4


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
    assert mixer._A_log_f32 is mixer._dt_bias_f32 is mixer._onorm_w_f32 is None
    assert mixer._w_q_t is None
    mixer.prepare_packed_decode_gates()
    assert mixer._A_log_f32.dtype == mixer._dt_bias_f32.dtype == torch.float32
    assert mixer._onorm_w_f32 is None
    gates = mixer._A_log_f32, mixer._dt_bias_f32
    mixer.A_log.detach().fill_(2)
    mixer.dt_bias.detach().fill_(3)
    mixer.finalize_decode_weights()
    assert mixer._A_log_f32 is gates[0] and mixer._dt_bias_f32 is gates[1]
    assert torch.all(gates[0] == 2) and torch.all(gates[1] == 3)


def test_glm_prefill_rejects_invalid_bound_before_updating_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.models.modeling_glm5_next import Glm5NextLinearAttention

    monkeypatch.setattr(_kda_kernels, "is_kda_optimized_supported", lambda: True)
    monkeypatch.setattr(_kda_kernels, "is_intree_prefill_available", lambda: True)
    cfg = SimpleNamespace(
        hidden_size=16,
        rms_norm_eps=1e-5,
        linear_lower_bound=-6.0,
        linear_attn_config={"num_heads": 1, "head_dim": 128, "short_conv_kernel_size": 4},
    )
    layer = Glm5NextLinearAttention(cfg, layer_idx=0)
    assert not layer._dispatch.uses_optimized_prefill
    layer.gate_lower_bound = float("nan")
    conv = torch.ones(1, 3 * 128, 3, dtype=torch.bfloat16)
    ssm = torch.ones(1, 1, 128, 128)
    with pytest.raises(ValueError, match="gate_lower_bound"):
        layer.forward_prefill(
            torch.zeros(1, 16, dtype=torch.bfloat16),
            torch.tensor([0, 1]),
            SimpleNamespace(has_initial_states=torch.tensor([False])),
            1,
            conv,
            ssm,
            torch.tensor([0], dtype=torch.int32),
        )
    assert torch.all(conv == 1) and torch.all(ssm == 1)


def test_glm5_next_adapter_resolves_effective_gate_lower_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.configs.glm5_next import Glm5NextTextConfig
    from tensorrt_llm._torch.models.modeling_glm5_next import Glm5NextLinearAttention
    from tensorrt_llm._torch.modules.kimi_kda.kimi_kda_mixer import KimiKDALinearAttention

    monkeypatch.setattr(_kda_kernels, "is_kda_optimized_supported", lambda: True)
    monkeypatch.setattr(_kda_kernels, "is_intree_prefill_available", lambda: True)
    monkeypatch.setattr(_kda_kernels, "is_intree_mtp_available", lambda: True)

    base_linear = {"num_heads": 4, "head_dim": 128, "short_conv_kernel_size": 4}

    raw_cfg = SimpleNamespace(
        hidden_size=512, rms_norm_eps=1e-5, linear_attn_config=dict(base_linear)
    )
    resolved_cfg = Glm5NextTextConfig(
        hidden_size=512,
        num_hidden_layers=1,
        num_attention_heads=4,
        linear_attn_config=dict(base_linear),
        linear_lower_bound=-3.0,
    )
    override_cfg = Glm5NextTextConfig(
        hidden_size=512,
        num_hidden_layers=1,
        num_attention_heads=4,
        linear_attn_config=dict(base_linear),
    )
    override_cfg.linear_attn_config["gate_lower_bound"] = -2.0
    safe_null_cfg = SimpleNamespace(
        hidden_size=512,
        rms_norm_eps=1e-5,
        linear_attn_config={**base_linear, "gate_lower_bound": None, "safe_gate": True},
    )
    unsafe_null_cfg = SimpleNamespace(
        hidden_size=512,
        rms_norm_eps=1e-5,
        linear_attn_config={**base_linear, "gate_lower_bound": None, "safe_gate": False},
    )
    with torch.device("meta"):
        raw_layer = Glm5NextLinearAttention(raw_cfg, layer_idx=0)
        resolved_layer = Glm5NextLinearAttention(resolved_cfg, layer_idx=0)
        override_layer = Glm5NextLinearAttention(override_cfg, layer_idx=0)
        safe_null_layer = Glm5NextLinearAttention(safe_null_cfg, layer_idx=0)
        unsafe_null_layer = Glm5NextLinearAttention(unsafe_null_cfg, layer_idx=0)

    assert raw_layer.gate_lower_bound == -5.0
    assert raw_layer._dispatch.uses_optimized_decode
    assert raw_layer._dispatch.uses_optimized_verify
    assert resolved_layer.gate_lower_bound == -3.0
    assert override_layer.gate_lower_bound == -2.0
    assert safe_null_layer.gate_lower_bound == -5.0
    assert unsafe_null_layer.gate_lower_bound is None
    assert not unsafe_null_layer._dispatch.uses_optimized_decode
    assert not unsafe_null_layer._dispatch.uses_optimized_verify

    # Kimi keeps an omitted gate_lower_bound as unbounded None.
    kimi_cfg = SimpleNamespace(
        hidden_size=512, rms_norm_eps=1e-5, linear_attn_config=dict(base_linear)
    )
    with torch.device("meta"):
        kimi_layer = KimiKDALinearAttention(kimi_cfg, layer_idx=0)
    assert kimi_layer.gate_lower_bound is None
    assert not kimi_layer._dispatch.uses_optimized_decode
    assert not kimi_layer._dispatch.uses_optimized_verify

    with torch.device("meta"):
        raw_cfg.linear_lower_bound = -1e39
        with pytest.raises(ValueError, match="FP32"):
            Glm5NextLinearAttention(raw_cfg, layer_idx=0)
        for scalar in (np.float32(-5), np.int64(-5)):
            kimi_cfg.linear_attn_config["gate_lower_bound"] = scalar
            kimi_layer = KimiKDALinearAttention(kimi_cfg, layer_idx=0)
            assert type(kimi_layer.gate_lower_bound) is float
            assert (
                kimi_layer.gate_lower_bound == -5.0 and kimi_layer._dispatch.uses_optimized_prefill
            )
        for invalid in (np.timedelta64(-5, "s"), np.bool_(False), np.int64(-(2**53 + 1))):
            kimi_cfg.linear_attn_config["gate_lower_bound"] = invalid
            with pytest.raises(ValueError, match="gate_lower_bound"):
                KimiKDALinearAttention(kimi_cfg, layer_idx=0)


def test_kda_replay_cache_setup_and_sizing_align_with_verifier_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import Mock

    from tensorrt_llm._torch.configs.glm5_next import Glm5NextTextConfig
    from tensorrt_llm._torch.configs.kimi_linear import KimiLinearConfig
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modules.kimi_kda import cache_manager as kda_cm
    from tensorrt_llm._torch.modules.kimi_kda.cache_manager import (
        KDAIntermediateState,
        KDAMtpReplayState,
        KDAReplayState,
        KDAVerifyMode,
        KimiK3HybridCacheManager,
        get_kda_replay_num_spec,
        kda_fused_verify_unsupported_reason,
        select_kda_replay_state,
        uses_kda_mtp_replay,
    )
    from tensorrt_llm._torch.modules.kimi_kda.kimi_kda_mixer import KimiKDALinearAttention
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import legacy
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    monkeypatch.setattr(_kda_kernels, "is_kda_optimized_supported", lambda: True)
    monkeypatch.setattr(_kda_kernels, "is_intree_prefill_available", lambda: True)
    monkeypatch.setattr(_kda_kernels, "is_intree_mtp_available", lambda: True)
    monkeypatch.setattr(_kda_kernels, "is_kda_mtp_verify_available", lambda: True)
    monkeypatch.setattr(_kda_kernels, "kda_mtp_max_num_spec", lambda: 7)
    monkeypatch.setattr(kda_cm, "kda_mtp_replay_unsupported_reason", lambda **_: None)

    spec = SimpleNamespace(decoding_type="MTP", tokens_per_gen_step=3)
    for invalid_bound in (None, 1.0, float("nan"), float("-inf"), float("inf")):
        assert (
            get_kda_replay_num_spec(
                spec,
                manager_supports_replay=True,
                head_k_dim=128,
                head_dim=128,
                conv_kernel=4,
                gate_lower_bound=invalid_bound,
            )
            is None
        )
    for valid_bound in (0.0, -5.0):
        assert (
            get_kda_replay_num_spec(
                spec,
                manager_supports_replay=True,
                head_k_dim=128,
                head_dim=128,
                conv_kernel=4,
                gate_lower_bound=valid_bound,
            )
            == 2
        )

    def _kimi_cfg(bound: object) -> ModelConfig:
        linear = {
            "num_heads": 4,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
            "kda_layers": [1],
            "full_attn_layers": [2],
        }
        if bound is not _kda_kernels._UNSET:
            linear["gate_lower_bound"] = bound
        return ModelConfig(
            pretrained_config=KimiLinearConfig(
                architectures=["KimiLinearForCausalLM"],
                hidden_size=512,
                num_attention_heads=4,
                num_hidden_layers=2,
                kv_lora_rank=32,
                qk_rope_head_dim=8,
                linear_attn_config=linear,
                dtype=torch.bfloat16,
            )
        )

    def _build_v2_manager(
        *,
        model: torch.nn.Module | None = None,
        model_config: ModelConfig | None = None,
        kda_replay_num_spec: int | None = None,
        context_only: bool = False,
    ) -> KimiK3HybridCacheManager:
        mgr = object.__new__(KimiK3HybridCacheManager)
        mgr.spec_config = spec
        mgr._requested_num_spec = kda_replay_num_spec
        mgr._requested_draft_records = False
        mgr._kda_mtp_replay = bool(model is not None and uses_kda_mtp_replay(model))
        mgr._mamba_ssm_stochastic_rounding = False
        mgr.kda_context_only = context_only
        mgr._kda_replay = None
        mgr._kda_fused_verify_unsupported_reason = kda_fused_verify_unsupported_reason(
            model=model, model_config=model_config
        )
        mgr._state_layout = SimpleNamespace(
            spec_config=spec,
            mamba_pp_layers=(0,),
            ssm_state_shape=(4, 128, 128),
            conv_state_shape=(4 * 128 * 3, 3),
            conv_state_dtype=torch.bfloat16,
            ssm_state_dtype=torch.float32,
            conv_state_layout="q_k_v",
            conv_section_dims=(4 * 128, 4 * 128, 4 * 128),
        )
        return mgr

    unbounded_cfg = _kimi_cfg(None)
    zero_cfg = _kimi_cfg(0.0)
    neg5_cfg = _kimi_cfg(-5.0)
    glm_cfg = ModelConfig(
        pretrained_config=Glm5NextTextConfig(
            architectures=["Glm5NextForCausalLM"],
            hidden_size=512,
            num_hidden_layers=2,
            num_attention_heads=4,
            kv_lora_rank=32,
            qk_rope_head_dim=8,
            linear_attn_config={"num_heads": 4, "head_dim": 128, "short_conv_kernel_size": 4},
        )
    )

    with torch.device("meta"):
        unbounded_model = torch.nn.ModuleList(
            [KimiKDALinearAttention(unbounded_cfg.pretrained_config, layer_idx=0)]
        )
        zero_model = torch.nn.ModuleList(
            [KimiKDALinearAttention(zero_cfg.pretrained_config, layer_idx=0)]
        )
        neg5_model = torch.nn.ModuleList(
            [KimiKDALinearAttention(neg5_cfg.pretrained_config, layer_idx=0)]
        )

    # Model-aware inferred unbounded Kimi falls back to working INTERMEDIATE scratch.
    unbounded_mgr = _build_v2_manager(model=unbounded_model, model_config=unbounded_cfg)
    intermediate = unbounded_mgr._initialize_spec_state()
    assert isinstance(intermediate, KDAIntermediateState)
    assert unbounded_mgr.kda_verify_mode is KDAVerifyMode.INTERMEDIATE

    # Explicit kda_replay_num_spec with an incompatible verifier rejects at setup.
    explicit_bad_mgr = _build_v2_manager(
        model=unbounded_model, model_config=unbounded_cfg, kda_replay_num_spec=2
    )
    with pytest.raises(ValueError, match="speculative_config=None"):
        explicit_bad_mgr._initialize_spec_state()

    # Context-only V2 cache stays context-only even when gate_lower_bound is None.
    ctx_mgr = _build_v2_manager(
        model=unbounded_model, model_config=unbounded_cfg, context_only=True
    )
    assert ctx_mgr._initialize_spec_state() is None
    assert ctx_mgr.kda_context_only is True

    # Zero bound selects generic FUSED_REPLAY (not -5.0 MTP_REPLAY); -5.0 keeps MTP_REPLAY.
    zero_mgr = _build_v2_manager(model=zero_model, model_config=zero_cfg)
    zero_state = zero_mgr._initialize_spec_state()
    assert type(zero_state) is KDAReplayState
    assert zero_mgr.kda_verify_mode is KDAVerifyMode.FUSED_REPLAY

    neg5_mgr = _build_v2_manager(model=neg5_model, model_config=neg5_cfg)
    neg5_state = neg5_mgr._initialize_spec_state()
    assert isinstance(neg5_state, KDAMtpReplayState)
    assert neg5_mgr.kda_verify_mode is KDAVerifyMode.MTP_REPLAY

    # GLM-5-Next resolved default (-5.0) stays eligible without a built model.
    glm_mgr = _build_v2_manager(model_config=glm_cfg)
    assert isinstance(glm_mgr._initialize_spec_state(), KDAReplayState)

    # Storage-only constructor without model or config does not infer a gate.
    storage_mgr = _build_v2_manager()
    assert isinstance(storage_mgr._initialize_spec_state(), KDAReplayState)

    # V2 memory sizing agrees with runtime selection.
    source = SimpleNamespace(
        num_heads=4,
        n_groups=4,
        head_dim=128,
        state_size=128,
        conv_kernel=4,
        dtype=torch.bfloat16,
        mamba_ssm_cache_dtype=torch.float32,
        mamba_ssm_stochastic_rounding=False,
    )
    monkeypatch.setattr(kda_cm, "_get_local_mamba_cache_layout", lambda *a, **kw: (source, 1, 0))
    mapping = Mapping(world_size=1, rank=0, tp_size=1, pp_size=1)
    assert KDAReplayState.estimate_bytes_per_slot(unbounded_cfg, mapping, spec_config=spec) == 0
    with pytest.raises(ValueError, match="speculative_config=None"):
        KDAReplayState.estimate_bytes_per_slot(
            unbounded_cfg, mapping, spec_config=spec, kda_replay_num_spec=2
        )
    assert KDAReplayState.estimate_bytes_per_slot(zero_cfg, mapping, spec_config=spec) > 0
    glm_bytes = KDAReplayState.estimate_bytes_per_slot(glm_cfg, mapping, spec_config=spec)
    assert glm_bytes > 0
    linear = glm_cfg.pretrained_config.linear_attn_config
    linear["gate_lower_bound"] = "-5.0"
    assert KDAReplayState.estimate_bytes_per_slot(glm_cfg, mapping, spec_config=spec) == glm_bytes
    assert isinstance(
        _build_v2_manager(model_config=glm_cfg)._initialize_spec_state(), KDAReplayState
    )
    assert linear["gate_lower_bound"] == "-5.0"
    linear["gate_lower_bound"] = np.int64(-5)
    assert KDAReplayState.estimate_bytes_per_slot(glm_cfg, mapping, spec_config=spec) == glm_bytes
    linear["gate_lower_bound"] = False
    with pytest.raises(ValueError, match="gate_lower_bound"):
        KDAReplayState.estimate_bytes_per_slot(glm_cfg, mapping, spec_config=spec)
    assert (
        KDAReplayState.estimate_bytes_per_slot(_kimi_cfg(np.float32(-5)), mapping, spec_config=spec)
        > 0
    )

    geometry = kda_cm._resolve_base_geometry_from_source(source, mapping, conv_state_layout="q_k_v")
    layout = geometry.to_layout(
        mapping=mapping,
        layer_mask=(True,),
        pp_layers=(0,),
        mamba_pp_layers=(0,),
        max_batch_size=2,
        spec_config=spec,
    )
    unbounded_mgr._state_layout = layout
    unbounded_mgr._speculative_state = intermediate
    intermediate.bind(
        layout,
        [torch.empty(2, *layout.ssm_state_shape)],
        [torch.empty(2, *layout.conv_state_shape, dtype=layout.conv_state_dtype)],
    )
    allocated = sum(
        t.nbytes
        for t in (
            intermediate.intermediate_ssm,
            intermediate.intermediate_conv,
            intermediate.intermediate_indices,
        )
    )
    estimate = KimiK3HybridCacheManager._estimate_reserved_device_bytes
    sizing = dict(max_batch_size=2, kv_cache_config=KvCacheConfig(), spec_config=spec)
    unbounded_mgr.kv_cache_config = sizing["kv_cache_config"]
    assert (
        estimate(unbounded_cfg, mapping, **sizing)
        == unbounded_mgr._get_reserved_device_bytes()
        == allocated
        > 0
    )
    assert estimate(neg5_cfg, mapping, **sizing) == 0

    with monkeypatch.context() as patch:
        patch.setattr(spec, "decoding_type", "NGram")
        with pytest.raises(ValueError, match="NGram.*speculative_config=None"):
            estimate(unbounded_cfg, mapping, **sizing)
        with pytest.raises(ValueError, match="NGram.*speculative_config=None"):
            unbounded_mgr._initialize_spec_state()
        assert ctx_mgr._initialize_spec_state() is None
        assert isinstance(
            _build_v2_manager(model_config=neg5_cfg)._initialize_spec_state(), KDAReplayState
        )

    # V1 select_kda_replay_state and legacy_recurrent_manager_arguments enforce the same gate.
    assert (
        select_kda_replay_state(
            spec_config=spec,
            manager_cls=legacy.MixedMambaHybridCacheManager,
            head_k_dim=128,
            head_dim=128,
            conv_kernel=4,
            model=unbounded_model,
            pretrained_config=unbounded_cfg.pretrained_config,
        )
        is None
    )
    assert (
        select_kda_replay_state(
            spec_config=spec,
            manager_cls=legacy.MixedMambaHybridCacheManager,
            head_k_dim=128,
            head_dim=128,
            conv_kernel=4,
            model=zero_model,
            pretrained_config=zero_cfg.pretrained_config,
        )
        is not None
    )

    _, _, _, v1_kwargs = legacy.legacy_recurrent_manager_arguments(
        legacy.MixedMambaHybridCacheManager,
        unbounded_cfg.pretrained_config,
        None,
        Mock(),
        unbounded_model,
        num_kv_heads=1,
        head_dim=40,
    )
    assert "kda_fused_verify_unsupported_reason" in v1_kwargs
    assert legacy._resolve_legacy_replay_options(
        legacy.MixedMambaHybridCacheManager,
        "kimi_linear",
        spec,
        torch.float32,
        False,
        False,
        head_k_dim=128,
        head_dim=128,
        conv_kernel=4,
        kda_fused_verify_unsupported_reason=v1_kwargs["kda_fused_verify_unsupported_reason"],
    ) == ("qwen3_next", False, None)
    with pytest.raises(ValueError, match="speculative_config=None"):
        legacy._resolve_legacy_replay_options(
            legacy.MixedMambaHybridCacheManager,
            "kimi_linear",
            spec,
            torch.float32,
            False,
            False,
            kda_num_spec=2,
            head_k_dim=128,
            head_dim=128,
            conv_kernel=4,
            kda_fused_verify_unsupported_reason=v1_kwargs["kda_fused_verify_unsupported_reason"],
        )
