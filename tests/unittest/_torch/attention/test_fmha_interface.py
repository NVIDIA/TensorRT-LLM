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

import os
from contextlib import nullcontext
from types import MethodType, SimpleNamespace
from typing import cast
from unittest.mock import Mock, patch

import pytest
import torch
from fmha_test_utils import FakeAttention, native_batch, native_forward_args

from tensorrt_llm._torch.attention.backends.fmha.fallback import NATIVE_FMHA_LIBS, FallbackFmha
from tensorrt_llm._torch.attention.backends.fmha.interface import Fmha, FmhaPhase
from tensorrt_llm._torch.attention.backends.fmha.phased import PhasedFmha
from tensorrt_llm._torch.attention.backends.fmha.registry import FMHA_LIBS
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
    CustomAttentionMask,
    PredefinedAttentionMask,
)
from tensorrt_llm._torch.attention.backends.sparse.params import (
    BlockSparseForwardInputs,
    SparseRuntimeParams,
)
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention, TrtllmAttentionMetadata
from tensorrt_llm.bindings import DataType


class _MinimalFmha(Fmha):
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
    ) -> None:
        pass


_NEEDS_GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@_NEEDS_GPU
@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({}, True),
        ({"update_kv_cache": False}, False),
        ({"is_fused_qkv": False}, False),
        ({"attention_mask": CustomAttentionMask.CUSTOM}, False),
    ],
    ids=["fused", "no_kv_update", "separate_qkv", "custom_mask"],
)
def test_fallback_support_follows_native_input_requirements(overrides, expected) -> None:
    with native_batch(torch.bfloat16, num_contexts=1, num_generations=1) as (attn, metadata, qkv):
        forward_args = native_forward_args(attn, metadata, qkv, **overrides)
        assert FallbackFmha(attn).is_supported(qkv, None, None, metadata, forward_args) is expected


@_NEEDS_GPU
@pytest.mark.parametrize("mode", ["separate", "cross", "sage"])
def test_fallback_admits_separate_qkv_only_for_cross_and_sage(mode: str) -> None:
    with native_batch(torch.bfloat16, num_contexts=1, num_generations=1) as (attn, metadata, qkv):
        q_size = attn.num_heads * attn.head_dim
        kv_size = attn.num_kv_heads * attn.head_dim
        q, k, v = (t.contiguous() for t in qkv.split([q_size, kv_size, kv_size], dim=-1))
        sage = (
            {
                "sage_attn_num_elts_per_blk_q": 1,
                "sage_attn_num_elts_per_blk_k": 16,
                "sage_attn_num_elts_per_blk_v": 1,
            }
            if mode == "sage"
            else {}
        )
        forward_args = native_forward_args(attn, metadata, qkv, is_fused_qkv=False, **sage)
        cross = (
            patch.object(type(metadata), "is_cross", property(lambda self: True))
            if mode == "cross"
            else nullcontext()
        )
        with cross:
            supported = FallbackFmha(attn).is_supported(q, k, v, metadata, forward_args)
        assert supported is (mode != "separate")


@pytest.mark.cpu_only
@pytest.mark.parametrize("is_mla", [False, True], ids=["mha", "mla"])
def test_native_libraries_serve_the_phases_they_run(is_mla: bool) -> None:
    libs = {
        name: cast(type[PhasedFmha], FMHA_LIBS[name])
        for name in ("trtllm_gen", "flash_mla", "xqa", "fmha_v2", "mmha", "unfused")
    }
    served = {
        name: (lib.serves(is_mla, False), lib.serves(is_mla, True)) for name, lib in libs.items()
    }
    if is_mla:
        assert served == {
            "trtllm_gen": (True, True),
            "flash_mla": (False, True),
            "xqa": (False, True),
            "fmha_v2": (True, True),
            "mmha": (False, False),
            "unfused": (False, False),
        }
    else:
        assert served == {
            "trtllm_gen": (True, True),
            "flash_mla": (False, False),
            "xqa": (False, True),
            "fmha_v2": (True, True),
            "mmha": (False, True),
            "unfused": (True, False),
        }
    assert FallbackFmha.serves(is_mla, False) and FallbackFmha.serves(is_mla, True)


@pytest.mark.cpu_only
def test_only_primts_block_sparse_adds_back_the_sage_v_mean() -> None:
    """With ``TLLM_FMHA_LIBS=trtllm_gen`` (or any list without it) a V-smoothing call has no library."""
    assert [name for name, lib in FMHA_LIBS.items() if lib.supports_sage_smooth_v] == [
        "prims_ts_block_sparse"
    ]


@_NEEDS_GPU
@pytest.mark.parametrize("fmha_cls", NATIVE_FMHA_LIBS, ids=lambda cls: cls.__name__)
def test_native_libraries_decline_sage_v_smoothing(fmha_cls) -> None:
    with native_batch(torch.bfloat16, num_contexts=1, num_generations=1) as (attn, metadata, qkv):
        forward_args = native_forward_args(attn, metadata, qkv, sage_attn_smooth_v=True)
        assert not fmha_cls(attn).is_supported(qkv, None, None, metadata, forward_args)


@_NEEDS_GPU
def test_fallback_rejects_raw_fp8_input() -> None:
    with native_batch(torch.bfloat16, num_contexts=1, num_generations=1) as (attn, metadata, qkv):
        forward_args = native_forward_args(attn, metadata, qkv)
        q = qkv.to(torch.float8_e4m3fn)
        assert not FallbackFmha(attn).is_supported(q, None, None, metadata, forward_args)


@pytest.mark.cpu_only
@pytest.mark.parametrize("initial_fused_qkv", [False, True])
@pytest.mark.parametrize(
    "input_type,sparse",
    [
        (AttentionInputType.context_only, False),
        (AttentionInputType.context_only, True),
        (AttentionInputType.generation_only, False),
    ],
)
def test_mla_forward_clears_fused_qkv_before_fmha_selection(
    monkeypatch: pytest.MonkeyPatch,
    input_type: AttentionInputType,
    sparse: bool,
    initial_fused_qkv: bool,
) -> None:
    sparse_params = SparseRuntimeParams(
        sparse_attn_indices=torch.zeros(1, dtype=torch.int32) if sparse else None
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.attention.backends.trtllm.prepare_sparse_runtime_params",
        lambda *args: sparse_params,
    )
    attn = Mock(spec=TrtllmAttention)
    attn.sparse_params = None
    attn.is_mla_enable = True
    attn.num_heads = 2
    attn.kv_lora_rank = 8
    attn.qk_nope_head_dim = 4
    attn.qk_rope_head_dim = 2
    attn.print_skip_softmax_stat = False
    attn.cache_context_plan = False
    attn.kv_scale_orig_quant = None
    attn.kv_scale_quant_orig = None
    attn.get_local_layer_idx.return_value = 0
    attn._ensure_rope_table_size = Mock()
    attn._attention_partitions = MethodType(TrtllmAttention._attention_partitions, attn)
    fmha = Mock()
    attn._fmha_manager = Mock()
    attn._fmha_manager.select.return_value = fmha

    metadata = Mock(spec=TrtllmAttentionMetadata)
    metadata.token_major_gen_view.return_value = None
    metadata.presented_token_major.return_value = nullcontext()
    metadata.is_cross = False
    metadata.enable_flash_mla = False
    metadata.spec_bl_tree_first_sparse_mask_offset_kv = None
    metadata.spec_decoding_bl_tree_mask = None
    metadata.max_context_q_len_override = None
    metadata.kv_cache_manager = None
    metadata.locality_domain_enabled = False
    lengths = torch.ones(1, dtype=torch.int32)
    metadata.kv_lens_cuda_runtime = lengths
    metadata.kv_lens_runtime = lengths
    metadata.prompt_lens_cuda_runtime = lengths
    metadata.prompt_lens_cpu_runtime = lengths
    metadata.host_request_types_runtime = lengths
    metadata.max_seq_len = 8

    has_kv = input_type == AttentionInputType.context_only and not sparse
    q_head_dim = (attn.qk_nope_head_dim if has_kv else attn.kv_lora_rank) + attn.qk_rope_head_dim
    q = torch.empty((1, attn.num_heads * q_head_dim))
    k = torch.empty_like(q) if has_kv else None
    v = torch.empty_like(q) if has_kv else None
    forward_args = AttentionForwardArgs(
        output=torch.empty_like(q),
        attention_input_type=input_type,
        is_fused_qkv=initial_fused_qkv,
    )

    output = TrtllmAttention.forward(attn, q, k, v, metadata, forward_args)

    metadata.presented_token_major.assert_called_once_with(None)
    attn._fmha_manager.select.assert_called_once_with(attn, q, k, v, metadata, forward_args)
    fmha.forward.assert_called_once_with(q, k, v, metadata, forward_args)
    assert forward_args.sparse_runtime_params is sparse_params
    assert not forward_args.is_fused_qkv
    assert forward_args.update_kv_cache
    assert output is forward_args.output


@pytest.mark.cpu_only
@pytest.mark.parametrize("fmha_cls", FMHA_LIBS.values(), ids=FMHA_LIBS.keys())
@pytest.mark.parametrize("threshold", [0.0, 0.1])
@pytest.mark.parametrize("implementation_available", [False, True])
def test_availability_checks_capabilities_before_implementation(
    fmha_cls: type[Fmha],
    threshold: float,
    implementation_available: bool,
) -> None:
    attn = cast(TrtllmAttention, FakeAttention())
    attn.skip_correction_threshold = threshold
    capability_supported = threshold == 0.0 or fmha_cls in NATIVE_FMHA_LIBS

    with patch.object(fmha_cls, "_is_available", return_value=implementation_available) as hook:
        assert fmha_cls.is_available(attn) is (capability_supported and implementation_available)
        if capability_supported:
            hook.assert_called_once_with(attn)
        else:
            hook.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("phase", [None, FmhaPhase.CONTEXT, FmhaPhase.GENERATION])
@pytest.mark.parametrize("supported", [False, True])
def test_support_forwards_request_and_phase(phase: FmhaPhase | None, supported: bool) -> None:
    attn = cast(TrtllmAttention, FakeAttention())
    fmha = _MinimalFmha(attn)
    q, k, v = (torch.empty((2, 4)) for _ in range(3))
    metadata = Mock(spec=TrtllmAttentionMetadata)
    forward_args = AttentionForwardArgs()

    with patch.object(fmha, "_is_supported", return_value=supported) as hook:
        assert fmha.is_supported(q, k, v, metadata, forward_args, phase=phase) is supported
        hook.assert_called_once_with(q, k, v, metadata, forward_args, phase=phase)


@pytest.mark.cpu_only
def test_default_hooks_accept_requests() -> None:
    attn = cast(TrtllmAttention, FakeAttention())
    fmha = _MinimalFmha(attn)

    assert _MinimalFmha.is_available(attn)
    assert fmha.is_supported(
        torch.empty((2, 4)), None, None, Mock(spec=TrtllmAttentionMetadata), AttentionForwardArgs()
    )


@pytest.mark.cpu_only
def test_inherited_availability_hook_uses_subclass_capabilities() -> None:
    class _SkipCorrectionFmha(_MinimalFmha):
        supports_skip_correction = True

        @classmethod
        def _is_available(cls, attn: TrtllmAttention) -> bool:
            return super()._is_available(attn)

    attn = cast(TrtllmAttention, FakeAttention())
    attn.skip_correction_threshold = 0.1

    assert not _MinimalFmha.is_available(attn)
    assert _SkipCorrectionFmha.is_available(attn)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("capability", "request_args"),
    [
        (
            "supports_block_sparse_inputs",
            {
                "sparse_runtime_params": SparseRuntimeParams(
                    block_sparse_inputs=BlockSparseForwardInputs(
                        q_block_size=64,
                        kv_block_size=64,
                        exact_block_bits=torch.zeros((1, 1, 1, 1), dtype=torch.int32),
                    )
                )
            },
        ),
        ("supports_per_tensor_fp8", {"qk_fp8_per_tensor": True}),
        ("supports_per_tensor_fp8", {"v_fp8_per_tensor": True}),
        ("supports_sage_smooth_v", {"sage_attn_smooth_v": True}),
        (
            "supports_variable_window",
            {
                "variable_window_token_starts": torch.zeros(1, dtype=torch.int32),
                "variable_window_token_ends": torch.zeros(1, dtype=torch.int32),
            },
        ),
    ],
)
@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("supported", [False, True])
def test_support_checks_capabilities_before_implementation(
    capability: str, request_args: dict, requested: bool, supported: bool
) -> None:
    _CapableFmha = type("_CapableFmha", (_MinimalFmha,), {capability: True})

    attn = cast(TrtllmAttention, FakeAttention())
    q, k, v = (torch.empty((2, 4)) for _ in range(3))
    metadata = Mock(spec=TrtllmAttentionMetadata)
    metadata.num_contexts = 1
    forward_args = AttentionForwardArgs(**request_args) if requested else AttentionForwardArgs()

    for fmha in (_MinimalFmha(attn), _CapableFmha(attn)):
        capability_supported = not requested or getattr(fmha, capability)
        with patch.object(fmha, "_is_supported", return_value=supported) as hook:
            assert fmha.is_supported(q, k, v, metadata, forward_args) is (
                capability_supported and supported
            )
            if capability_supported:
                hook.assert_called_once_with(q, k, v, metadata, forward_args, phase=None)
            else:
                hook.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("num_contexts", "attention_input_type", "expected_gen"),
    [
        (1, AttentionInputType.mixed, True),
        (0, AttentionInputType.mixed, False),
        (1, AttentionInputType.generation_only, False),
    ],
)
def test_variable_window_capability_gate_skips_generation_phase(
    num_contexts: int, attention_input_type: AttentionInputType, expected_gen: bool
) -> None:
    attn = cast(TrtllmAttention, FakeAttention())
    fmha = _MinimalFmha(attn)
    q = torch.empty((2, 4))
    metadata = Mock(spec=TrtllmAttentionMetadata)
    metadata.num_contexts = num_contexts
    bounds = torch.zeros(1, dtype=torch.int32)
    forward_args = AttentionForwardArgs(
        attention_input_type=attention_input_type,
        variable_window_token_starts=bounds,
        variable_window_token_ends=bounds,
    )
    assert not fmha.is_supported(q, None, None, metadata, forward_args, phase=None)
    assert not fmha.is_supported(q, None, None, metadata, forward_args, phase=FmhaPhase.CONTEXT)
    assert (
        fmha.is_supported(q, None, None, metadata, forward_args, phase=FmhaPhase.GENERATION)
        is expected_gen
    )
    assert not FMHA_LIBS["fmha_v2"].supports_variable_window
    assert not FMHA_LIBS["unfused"].supports_variable_window
    assert FMHA_LIBS["trtllm_gen"].supports_variable_window
    assert FallbackFmha.supports_variable_window


@pytest.mark.cpu_only
def test_native_libraries_filter_static_sm_availability(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.attention.backends.fmha import flash_mla, fmha_v2, trtllm_gen, xqa

    attn = FakeAttention()
    attn.head_dim = 128
    monkeypatch.setattr(trtllm_gen, "is_sm_100f", lambda: True)
    monkeypatch.setattr(fmha_v2, "is_sm_100f", lambda: True)
    monkeypatch.setattr(xqa, "is_sm_100f", lambda: True)
    monkeypatch.setattr(flash_mla, "get_sm_version", lambda: 100)
    assert trtllm_gen.TrtllmGenFmha.is_available(cast(TrtllmAttention, attn))
    assert not fmha_v2.FmhaV2Fmha.is_available(cast(TrtllmAttention, attn))
    assert not xqa.XqaFmha.is_available(cast(TrtllmAttention, attn))
    assert not flash_mla.FlashMlaFmha.is_available(cast(TrtllmAttention, attn))

    attn.head_dim = 72
    assert fmha_v2.FmhaV2Fmha.is_available(cast(TrtllmAttention, attn))

    monkeypatch.setattr(trtllm_gen, "is_sm_100f", lambda: False)
    monkeypatch.setattr(fmha_v2, "is_sm_100f", lambda: False)
    monkeypatch.setattr(xqa, "is_sm_100f", lambda: False)
    monkeypatch.setattr(flash_mla, "get_sm_version", lambda: 90)
    assert not trtllm_gen.TrtllmGenFmha.is_available(cast(TrtllmAttention, attn))
    assert fmha_v2.FmhaV2Fmha.is_available(cast(TrtllmAttention, attn))
    assert xqa.XqaFmha.is_available(cast(TrtllmAttention, attn))


@pytest.mark.cpu_only
@pytest.mark.parametrize("phase", [None, FmhaPhase.CONTEXT, FmhaPhase.GENERATION])
@pytest.mark.parametrize("is_cross", [False, True])
@pytest.mark.parametrize("is_mla_enable", [False, True])
def test_native_custom_mask_only_admits_non_mla_non_cross_generation(
    phase: FmhaPhase | None, is_cross: bool, is_mla_enable: bool
) -> None:
    attn = FakeAttention()
    attn.is_mla_enable = is_mla_enable
    attn.local_layer_idx = 0
    fmha = FallbackFmha(cast(TrtllmAttention, attn))
    q = torch.empty(
        (3, (attn.num_heads + 2 * attn.num_kv_heads) * attn.head_dim), dtype=torch.bfloat16
    )
    out = torch.empty((3, attn.num_heads * attn.head_dim), dtype=torch.bfloat16)
    metadata = SimpleNamespace(
        is_cross=is_cross,
        helix_position_offsets=None,
        num_contexts=1,
        num_ctx_tokens=2,
        num_generations=1,
        kv_cache_manager=None,
        use_paged_context_fmha=False,
        effective_workspace=torch.empty(0, dtype=torch.uint8),
        cache_indirection=None,
        beam_width=1,
        tokens_per_block=64,
        kv_lens_runtime=torch.tensor([2, 2], dtype=torch.int32),
        kv_lens_cuda_runtime=torch.tensor([2, 2], dtype=torch.int32),
        prompt_lens_cpu_runtime=torch.tensor([2, 1], dtype=torch.int32),
        prompt_lens_cuda_runtime=torch.tensor([2, 1], dtype=torch.int32),
        is_spec_decoding_enabled=False,
        use_spec_decoding=False,
    )
    mask_data = torch.ones((2, 2), dtype=torch.bool)
    forward_args = AttentionForwardArgs(
        output=out,
        is_fused_qkv=not is_mla_enable and not is_cross,
        attention_mask=CustomAttentionMask.CUSTOM,
        attention_mask_data=mask_data,
    )
    observed_masks: list[object] = []

    def _native_mask_check(params, is_gen: bool) -> bool:
        observed_masks.append((is_gen, params.fwd.attention_mask, params.fwd.attention_mask_data))
        return params.fwd.attention_mask != CustomAttentionMask.CUSTOM

    expected = phase == FmhaPhase.GENERATION and not is_cross and not is_mla_enable
    with patch.object(fmha, "is_phase_supported", side_effect=_native_mask_check):
        assert (
            fmha.is_supported(
                q, None, None, cast(TrtllmAttentionMetadata, metadata), forward_args, phase=phase
            )
            is expected
        )
    assert forward_args.attention_mask == CustomAttentionMask.CUSTOM
    assert forward_args.attention_mask_data is mask_data
    if expected:
        assert observed_masks == [(True, PredefinedAttentionMask.CAUSAL, None)]


@_NEEDS_GPU
def test_native_mixed_batch_custom_mask_generation_supported_gpu() -> None:
    from tensorrt_llm._torch.attention.backends.fmha.combined import CombinedFmha
    from tensorrt_llm._torch.attention.backends.fmha.triton_custom_mask import TritonCustomMaskFmha
    from tensorrt_llm._torch.attention.backends.fmha.trtllm_gen import TrtllmGenFmha
    from tensorrt_llm._torch.attention.backends.fmha.xqa import XqaFmha
    from tensorrt_llm._utils import is_sm_100f

    with native_batch(torch.bfloat16, num_contexts=1, num_generations=1) as (attn, metadata, qkv):
        mask_data = torch.ones(
            (metadata.num_ctx_tokens, metadata.num_ctx_tokens), dtype=torch.bool, device=qkv.device
        )
        custom_args = native_forward_args(
            attn,
            metadata,
            qkv,
            attention_mask=CustomAttentionMask.CUSTOM,
            attention_mask_data=mask_data,
        )
        fallback = FallbackFmha(attn)
        assert not fallback.is_supported(qkv, None, None, metadata, custom_args, phase=None)
        assert not fallback.is_supported(
            qkv, None, None, metadata, custom_args, phase=FmhaPhase.CONTEXT
        )
        assert fallback.is_supported(
            qkv, None, None, metadata, custom_args, phase=FmhaPhase.GENERATION
        )
        gen_lib = TrtllmGenFmha(attn) if is_sm_100f() else XqaFmha(attn)
        assert gen_lib.is_supported(
            qkv, None, None, metadata, custom_args, phase=FmhaPhase.GENERATION
        )
        assert attn._fmha_manager is not None
        selected = attn._fmha_manager.select(attn, qkv, None, None, metadata, custom_args)
        assert isinstance(selected, CombinedFmha)
        assert isinstance(selected._context_impl, TritonCustomMaskFmha)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("num_contexts", "attention_input_type"),
    [(0, AttentionInputType.mixed), (1, AttentionInputType.generation_only)],
)
@pytest.mark.parametrize("phase", [None, FmhaPhase.CONTEXT, FmhaPhase.GENERATION])
def test_native_rejects_decode_only_custom_mask_and_variable_window(
    num_contexts: int, attention_input_type: AttentionInputType, phase: FmhaPhase | None
) -> None:
    from tensorrt_llm._torch.attention.backends.fmha.trtllm_gen import TrtllmGenFmha

    attn = FakeAttention()
    metadata = SimpleNamespace(
        is_cross=False,
        helix_position_offsets=None,
        num_contexts=num_contexts,
        num_generations=1,
        kv_cache_manager=None,
        use_paged_context_fmha=False,
    )
    q = torch.empty((1, 12), dtype=torch.bfloat16)
    out = torch.empty((1, 4), dtype=torch.bfloat16)
    bounds = torch.zeros(1, dtype=torch.int32)
    cases = [
        AttentionForwardArgs(
            is_fused_qkv=True,
            output=out,
            attention_input_type=attention_input_type,
            attention_mask=CustomAttentionMask.CUSTOM,
        ),
        AttentionForwardArgs(
            is_fused_qkv=True,
            output=out,
            attention_input_type=attention_input_type,
            attention_mask=PredefinedAttentionMask.CAUSAL,
            attention_mask_data=torch.zeros((1, 1), dtype=torch.bool),
        ),
        AttentionForwardArgs(
            is_fused_qkv=True,
            output=out,
            attention_input_type=attention_input_type,
            variable_window_token_starts=bounds,
            variable_window_token_ends=bounds,
        ),
    ]
    for fmha in (
        FallbackFmha(cast(TrtllmAttention, attn)),
        TrtllmGenFmha(cast(TrtllmAttention, attn)),
    ):
        for forward_args in cases:
            assert not fmha.is_supported(
                q, None, None, cast(TrtllmAttentionMetadata, metadata), forward_args, phase=phase
            )


def _make_real_trtllm_dispatch(
    *,
    head_dim: int,
    num_heads: int = 2,
    num_kv_heads: int = 1,
    fmha_libs_env: str,
    sm_version: int,
    num_contexts: int,
    num_generations: int,
    kv_cache_manager: object,
    runtime_features: object = None,
    enable_trtllm_gen: bool = False,
) -> tuple[TrtllmAttention, TrtllmAttentionMetadata]:
    from tensorrt_llm._torch.attention.backends.fmha import flash_mla, fmha_v2, trtllm_gen, xqa
    from tensorrt_llm._torch.attention.backends.fmha.flashinfer_trtllm_gen import (
        FlashInferTrtllmGenFmha,
    )
    from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures

    seq_lens = [2] * num_contexts + [1] * num_generations
    is_100f = sm_version in (100, 103)
    orig_zeros, orig_ones = torch.zeros, torch.ones

    def _cpu_zeros(*args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return orig_zeros(*args, **kwargs)

    def _cpu_ones(*args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return orig_ones(*args, **kwargs)

    ctx_managers = [
        patch.dict(os.environ, {"TLLM_FMHA_LIBS": fmha_libs_env}),
        patch(
            "tensorrt_llm._torch.attention.backends.trtllm.get_sm_version",
            return_value=sm_version,
        ),
        patch.object(trtllm_gen, "is_sm_100f", return_value=is_100f),
        patch.object(fmha_v2, "is_sm_100f", return_value=is_100f),
        patch.object(xqa, "is_sm_100f", return_value=is_100f),
        patch.object(flash_mla, "get_sm_version", return_value=sm_version),
        patch.object(TrtllmAttentionMetadata, "_post_init_with_buffers"),
        patch.object(torch.Tensor, "cuda", lambda self, *args, **kwargs: self),
        patch("torch.zeros", side_effect=_cpu_zeros),
        patch("torch.ones", side_effect=_cpu_ones),
    ]
    if enable_trtllm_gen:
        ctx_managers.append(
            patch.object(FlashInferTrtllmGenFmha, "is_available", return_value=True)
        )
    with nullcontext():
        for cm in ctx_managers:
            cm.__enter__()
        try:
            attn = TrtllmAttention(
                layer_idx=0,
                num_heads=num_heads,
                head_dim=head_dim,
                num_kv_heads=num_kv_heads,
                dtype=torch.bfloat16,
            )
            metadata = TrtllmAttentionMetadata(
                seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
                num_contexts=num_contexts,
                max_num_requests=max(4, len(seq_lens)),
                max_num_tokens=64,
                kv_cache_manager=kv_cache_manager,
                runtime_features=runtime_features or AttentionRuntimeFeatures(),
            )
            metadata.kv_cache_block_offsets = torch.zeros(
                (1, len(seq_lens), 2, 1), dtype=torch.int32
            )
            metadata.kv_layout = "HND"
            metadata.workspace = torch.empty(0, dtype=torch.uint8)
            metadata.kv_lens_runtime = torch.tensor(seq_lens, dtype=torch.int32)
            metadata.kv_lens_cuda_runtime = metadata.kv_lens_runtime
            metadata.prompt_lens_cpu_runtime = torch.tensor(seq_lens, dtype=torch.int32)
            metadata.prompt_lens_cuda_runtime = metadata.prompt_lens_cpu_runtime
        finally:
            for cm in reversed(ctx_managers):
                cm.__exit__(None, None, None)
    assert metadata.num_contexts == num_contexts
    assert metadata.num_generations == num_generations
    assert metadata.num_ctx_tokens == sum(seq_lens[:num_contexts])
    return attn, metadata


@pytest.mark.cpu_only
@pytest.mark.parametrize("native_available", [False, True])
def test_sm100_mixed_variable_window_routing_between_native_and_triton(
    native_available: bool,
) -> None:
    from tensorrt_llm._torch.attention.backends.fmha.combined import CombinedFmha
    from tensorrt_llm._torch.attention.backends.fmha.triton_custom_mask import TritonCustomMaskFmha
    from tensorrt_llm._torch.attention.backends.fmha.trtllm_gen import TrtllmGenFmha

    kv_mgr = SimpleNamespace(
        head_dim=64,
        dtype=DataType.BF16,
        tokens_per_block=32,
        max_seq_len=64,
        layer_offsets={0: 0},
    )
    attn, metadata = _make_real_trtllm_dispatch(
        head_dim=64,
        fmha_libs_env="triton_custom_mask,fallback",
        sm_version=100,
        num_contexts=1,
        num_generations=1,
        kv_cache_manager=kv_mgr,
    )
    q = torch.empty(
        (3, (attn.num_heads + 2 * attn.num_kv_heads) * attn.head_dim), dtype=torch.bfloat16
    )
    bounds = torch.zeros(2, dtype=torch.int32)
    forward_args = AttentionForwardArgs(
        output=torch.empty((3, attn.num_heads * attn.head_dim), dtype=torch.bfloat16),
        attention_input_type=AttentionInputType.mixed,
        variable_window_token_starts=bounds,
        variable_window_token_ends=bounds,
        is_fused_qkv=True,
    )
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("tensorrt_llm._utils.get_sm_version", return_value=100),
        patch.object(attn, "_is_variable_window_kernel_available", return_value=native_available),
        patch.object(
            TrtllmGenFmha,
            "is_phase_supported",
            side_effect=lambda params, is_gen: True if is_gen else native_available,
        ),
    ):
        selected = attn._fmha_manager.select(attn, q, None, None, metadata, forward_args)
    if native_available:
        assert isinstance(selected, TrtllmGenFmha)
    else:
        assert isinstance(selected, CombinedFmha)
        assert isinstance(selected._context_impl, TritonCustomMaskFmha)
        assert isinstance(selected._generation_impl, TrtllmGenFmha)


@pytest.mark.cpu_only
def test_sm103_paged_mixed_variable_window_pairs_triton_with_native_decode() -> None:
    from tensorrt_llm._torch.attention.backends.fmha.combined import CombinedFmha
    from tensorrt_llm._torch.attention.backends.fmha.triton_custom_mask import TritonCustomMaskFmha
    from tensorrt_llm._torch.attention.backends.fmha.trtllm_gen import TrtllmGenFmha
    from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures

    kv_mgr = SimpleNamespace(
        head_dim=64,
        dtype=DataType.BF16,
        tokens_per_block=32,
        max_seq_len=64,
        layer_offsets={0: 0},
    )
    attn, metadata = _make_real_trtllm_dispatch(
        head_dim=64,
        fmha_libs_env="triton_custom_mask,fallback",
        sm_version=103,
        num_contexts=1,
        num_generations=1,
        kv_cache_manager=kv_mgr,
        runtime_features=AttentionRuntimeFeatures(cache_reuse=True),
    )
    assert metadata.use_paged_context_fmha
    q = torch.empty(
        (3, (attn.num_heads + 2 * attn.num_kv_heads) * attn.head_dim), dtype=torch.bfloat16
    )
    out = torch.empty((3, attn.num_heads * attn.head_dim), dtype=torch.bfloat16)
    bounds = torch.zeros(2, dtype=torch.int32)
    varwin_args = AttentionForwardArgs(
        output=out,
        attention_input_type=AttentionInputType.mixed,
        variable_window_token_starts=bounds,
        variable_window_token_ends=bounds,
        is_fused_qkv=True,
    )
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("tensorrt_llm._utils.get_sm_version", return_value=103),
        patch.object(attn, "_is_variable_window_kernel_available", return_value=False),
        patch.object(
            TrtllmGenFmha,
            "is_phase_supported",
            side_effect=lambda params, is_gen: is_gen,
        ),
    ):
        assert attn._fmha_manager is not None
        selected = attn._fmha_manager.select(attn, q, None, None, metadata, varwin_args)
    assert isinstance(selected, CombinedFmha)
    assert isinstance(selected._context_impl, TritonCustomMaskFmha)
    assert isinstance(selected._generation_impl, TrtllmGenFmha)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("fmha_libs_env", "num_generations", "expected"),
    [
        ("triton_custom_mask,fmha_v2", 1, False),
        ("triton_custom_mask,fmha_v2", 0, True),
        ("triton_custom_mask", 1, False),
        ("triton_custom_mask", 0, True),
        ("triton_custom_mask,xqa", 1, True),
        ("triton_custom_mask,mmha", 1, True),
    ],
)
def test_supports_variable_window_requires_executable_mha_generation_lib(
    fmha_libs_env: str, num_generations: int, expected: bool
) -> None:
    kv_mgr = SimpleNamespace(
        head_dim=64,
        dtype=DataType.BF16,
        tokens_per_block=32,
        max_seq_len=64,
        layer_offsets={0: 0},
    )
    attn, metadata = _make_real_trtllm_dispatch(
        head_dim=64,
        fmha_libs_env=fmha_libs_env,
        sm_version=90,
        num_contexts=1,
        num_generations=num_generations,
        kv_cache_manager=kv_mgr,
    )
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("tensorrt_llm._torch.attention.backends.trtllm.get_sm_version", return_value=90),
    ):
        assert attn.supports_variable_window(metadata) is expected


@pytest.mark.cpu_only
def test_supports_variable_window_matches_selection_for_beam_shared_prefix() -> None:
    from tensorrt_llm._torch.attention.backends.fmha import beam_shared_prefix
    from tensorrt_llm._torch.attention.backends.fmha.beam_shared_prefix import BeamSharedPrefixFmha
    from tensorrt_llm._torch.attention.backends.fmha.combined import CombinedFmha
    from tensorrt_llm._torch.attention.backends.fmha.triton_custom_mask import TritonCustomMaskFmha

    kv_mgr = SimpleNamespace(
        head_dim=64,
        dtype=DataType.BF16,
        tokens_per_block=32,
        max_seq_len=64,
        layer_offsets={0: 0},
    )
    with patch.object(beam_shared_prefix, "IS_FLASHINFER_AVAILABLE", True):
        attn, metadata = _make_real_trtllm_dispatch(
            head_dim=64,
            fmha_libs_env="triton_custom_mask,beam_shared_prefix",
            sm_version=90,
            num_contexts=1,
            num_generations=1,
            kv_cache_manager=kv_mgr,
        )
    assert attn._fmha_manager is not None
    assert any(isinstance(lib, BeamSharedPrefixFmha) for lib in attn._fmha_manager.fmha_libs)
    q = torch.empty(
        (3, (attn.num_heads + 2 * attn.num_kv_heads) * attn.head_dim), dtype=torch.bfloat16
    )
    bounds = torch.zeros(2, dtype=torch.int32)
    varwin_args = AttentionForwardArgs(
        output=torch.empty((3, attn.num_heads * attn.head_dim), dtype=torch.bfloat16),
        attention_input_type=AttentionInputType.mixed,
        variable_window_token_starts=bounds,
        variable_window_token_ends=bounds,
        is_fused_qkv=True,
    )
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("tensorrt_llm._utils.get_sm_version", return_value=90),
        patch("tensorrt_llm._torch.attention.backends.trtllm.get_sm_version", return_value=90),
    ):
        assert attn.supports_variable_window(metadata) is True
        selected = attn._fmha_manager.select(attn, q, None, None, metadata, varwin_args)
    assert isinstance(selected, CombinedFmha)
    assert isinstance(selected._context_impl, TritonCustomMaskFmha)
    assert isinstance(selected._generation_impl, BeamSharedPrefixFmha)


@pytest.mark.cpu_only
def test_decode_only_custom_mask_rejected_by_flashinfer_trtllm_gen_and_fmha_interface() -> None:
    from tensorrt_llm._torch.attention.backends.fmha.flashinfer_trtllm_gen import (
        FlashInferTrtllmGenFmha,
    )

    kv_mgr = SimpleNamespace(
        head_dim=128,
        dtype=DataType.BF16,
        tokens_per_block=32,
        blocks_in_primary_pool=16,
        max_seq_len=64,
        layer_offsets={0: 0},
    )
    attn, metadata = _make_real_trtllm_dispatch(
        head_dim=128,
        num_heads=8,
        num_kv_heads=4,
        fmha_libs_env="triton_custom_mask,flashinfer_trtllm_gen,fallback",
        sm_version=100,
        num_contexts=0,
        num_generations=1,
        kv_cache_manager=kv_mgr,
        enable_trtllm_gen=True,
    )
    _, mixed_meta = _make_real_trtllm_dispatch(
        head_dim=128,
        num_heads=8,
        num_kv_heads=4,
        fmha_libs_env="triton_custom_mask,flashinfer_trtllm_gen,fallback",
        sm_version=100,
        num_contexts=1,
        num_generations=1,
        kv_cache_manager=kv_mgr,
        enable_trtllm_gen=True,
    )
    q = torch.empty(
        (1, (attn.num_heads + 2 * attn.num_kv_heads) * attn.head_dim), dtype=torch.bfloat16
    )
    out = torch.empty((1, attn.num_heads * attn.head_dim), dtype=torch.bfloat16)
    causal_args = AttentionForwardArgs(
        output=out,
        attention_input_type=AttentionInputType.mixed,
        attention_mask=PredefinedAttentionMask.CAUSAL,
        is_fused_qkv=True,
    )
    custom_enum_args = AttentionForwardArgs(
        output=out,
        attention_input_type=AttentionInputType.mixed,
        attention_mask=CustomAttentionMask.CUSTOM,
        attention_mask_data=torch.ones((1, 1), dtype=torch.bool),
        is_fused_qkv=True,
    )
    causal_with_mask_data_args = AttentionForwardArgs(
        output=out,
        attention_input_type=AttentionInputType.mixed,
        attention_mask=PredefinedAttentionMask.CAUSAL,
        attention_mask_data=torch.zeros((1, 1), dtype=torch.bool),
        is_fused_qkv=True,
    )
    gen_only_custom_args = AttentionForwardArgs(
        output=out,
        attention_input_type=AttentionInputType.generation_only,
        attention_mask=CustomAttentionMask.CUSTOM,
        attention_mask_data=torch.ones((1, 1), dtype=torch.bool),
        is_fused_qkv=True,
    )
    gen_only_causal_mask_data_args = AttentionForwardArgs(
        output=out,
        attention_input_type=AttentionInputType.generation_only,
        attention_mask=PredefinedAttentionMask.CAUSAL,
        attention_mask_data=torch.zeros((1, 1), dtype=torch.bool),
        is_fused_qkv=True,
    )
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("tensorrt_llm._utils.get_sm_version", return_value=100),
        patch(
            "tensorrt_llm._torch.attention.backends.fmha.flashinfer_trtllm_gen.get_sm_version",
            return_value=100,
        ),
        patch.object(FlashInferTrtllmGenFmha, "_get_total_num_blocks", return_value=16),
    ):
        assert isinstance(
            attn._fmha_manager.select(attn, q, None, None, metadata, causal_args),
            FlashInferTrtllmGenFmha,
        )
        assert attn._fmha_manager.select(attn, q, None, None, metadata, custom_enum_args) is None
        assert (
            attn._fmha_manager.select(attn, q, None, None, metadata, causal_with_mask_data_args)
            is None
        )
        assert (
            attn._fmha_manager.select(attn, q, None, None, mixed_meta, gen_only_custom_args) is None
        )
        assert (
            attn._fmha_manager.select(
                attn, q, None, None, mixed_meta, gen_only_causal_mask_data_args
            )
            is None
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize("num_generations", [0, 1])
@pytest.mark.parametrize("valid_first", [False, True])
def test_fmha_cache_does_not_reuse_custom_mask_across_missing_data_or_causal_enum(
    num_generations: int, valid_first: bool
) -> None:
    from tensorrt_llm._torch.attention.backends.fmha import manager as fmha_manager
    from tensorrt_llm._torch.attention.backends.fmha.combined import CombinedFmha
    from tensorrt_llm._torch.attention.backends.fmha.triton_custom_mask import TritonCustomMaskFmha
    from tensorrt_llm._torch.attention.backends.fmha.xqa import XqaFmha

    kv_mgr = SimpleNamespace(
        head_dim=64,
        dtype=DataType.BF16,
        tokens_per_block=32,
        max_seq_len=64,
        layer_offsets={0: 0},
    )
    attn, metadata = _make_real_trtllm_dispatch(
        head_dim=64,
        fmha_libs_env="triton_custom_mask,xqa",
        sm_version=90,
        num_contexts=1,
        num_generations=num_generations,
        kv_cache_manager=kv_mgr,
    )
    total_tokens = metadata.num_tokens
    q = torch.empty(
        (total_tokens, (attn.num_heads + 2 * attn.num_kv_heads) * attn.head_dim),
        dtype=torch.bfloat16,
    )
    out = torch.empty((total_tokens, attn.num_heads * attn.head_dim), dtype=torch.bfloat16)
    input_type = (
        AttentionInputType.mixed if num_generations > 0 else AttentionInputType.context_only
    )
    valid_custom = AttentionForwardArgs(
        output=out,
        attention_input_type=input_type,
        attention_mask=CustomAttentionMask.CUSTOM,
        attention_mask_data=torch.ones((2, 2), dtype=torch.bool),
        is_fused_qkv=True,
    )
    missing_data_custom = AttentionForwardArgs(
        output=out,
        attention_input_type=input_type,
        attention_mask=CustomAttentionMask.CUSTOM,
        attention_mask_data=None,
        is_fused_qkv=True,
    )
    causal_with_data = AttentionForwardArgs(
        output=out,
        attention_input_type=input_type,
        attention_mask=PredefinedAttentionMask.CAUSAL,
        attention_mask_data=torch.zeros((2, 2), dtype=torch.bool),
        is_fused_qkv=True,
    )
    expected_valid_cls = CombinedFmha if num_generations > 0 else TritonCustomMaskFmha
    with (
        patch.object(fmha_manager, "_is_fmha_cache_enabled", return_value=True),
        patch("torch.cuda.is_available", return_value=True),
        patch("tensorrt_llm._utils.get_sm_version", return_value=90),
        patch.object(
            XqaFmha,
            "is_phase_supported",
            side_effect=lambda params, is_gen: (
                is_gen and params.fwd.attention_mask != CustomAttentionMask.CUSTOM
            ),
        ),
    ):
        if valid_first:
            assert isinstance(
                attn._fmha_manager.select(attn, q, None, None, metadata, valid_custom),
                expected_valid_cls,
            )
            assert (
                attn._fmha_manager.select(attn, q, None, None, metadata, missing_data_custom)
                is None
            )
            assert (
                attn._fmha_manager.select(attn, q, None, None, metadata, causal_with_data) is None
            )
        else:
            assert (
                attn._fmha_manager.select(attn, q, None, None, metadata, missing_data_custom)
                is None
            )
            assert (
                attn._fmha_manager.select(attn, q, None, None, metadata, causal_with_data) is None
            )
            assert isinstance(
                attn._fmha_manager.select(attn, q, None, None, metadata, valid_custom),
                expected_valid_cls,
            )


@pytest.mark.cpu_only
def test_non_phased_flashinfer_sparse_mla_rejects_decode_only_mask_data() -> None:
    from tensorrt_llm._torch.attention.backends.fmha import flashinfer_sparse_mla
    from tensorrt_llm._torch.attention.backends.fmha.flashinfer_sparse_mla import (
        FlashInferSparseMlaFmha,
    )
    from tensorrt_llm._torch.attention.backends.interface import (
        MLAParams,
        PositionalEmbeddingParams,
        RopeParams,
    )
    from tensorrt_llm.functional import PositionEmbeddingType

    orig_zeros = torch.zeros
    orig_ones = torch.ones
    orig_tensor = torch.tensor

    def _cpu_zeros(*args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return orig_zeros(*args, **kwargs)

    def _cpu_ones(*args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return orig_ones(*args, **kwargs)

    def _cpu_tensor(*args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return orig_tensor(*args, **kwargs)

    kv_mgr = SimpleNamespace(head_dim=576, dtype=DataType.FP8, tokens_per_block=64)
    with (
        patch.dict(os.environ, {"TLLM_FMHA_LIBS": "flashinfer_sparse_mla"}),
        patch("tensorrt_llm._torch.attention.backends.trtllm.get_sm_version", return_value=120),
        patch("tensorrt_llm._torch.attention.backends.trtllm.is_sm_120f", return_value=True),
        patch.object(flashinfer_sparse_mla, "is_flashinfer_sparse_mla_enabled", return_value=True),
        patch.object(TrtllmAttentionMetadata, "_post_init_with_buffers"),
        patch.object(torch.Tensor, "cuda", lambda self, *args, **kwargs: self),
        patch("torch.zeros", side_effect=_cpu_zeros),
        patch("torch.ones", side_effect=_cpu_ones),
        patch("torch.tensor", side_effect=_cpu_tensor),
    ):
        attn = TrtllmAttention(
            layer_idx=0,
            num_heads=2,
            head_dim=192,
            num_kv_heads=1,
            dtype=torch.bfloat16,
            pos_embd_params=PositionalEmbeddingParams(
                type=PositionEmbeddingType.rope_gpt_neox,
                rope=RopeParams(dim=64, max_positions=128),
                is_neox=False,
            ),
            mla_params=MLAParams(
                q_lora_rank=1536,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                qk_nope_head_dim=128,
                v_head_dim=128,
            ),
            sparse_params=SimpleNamespace(algorithm="dsa"),
            kv_cache_dtype="fp8_ds_mla",
        )
        metadata = TrtllmAttentionMetadata(
            seq_lens=torch.tensor([1], dtype=torch.int32),
            num_contexts=0,
            max_num_requests=4,
            max_num_tokens=64,
            kv_cache_manager=kv_mgr,
        )
        metadata.kv_cache_block_offsets = torch.zeros((1, 1, 2, 1), dtype=torch.int32)
        metadata.kv_layout = "HND"

    assert attn.is_mla_enable is True
    assert metadata.num_contexts == 0
    assert metadata.num_generations == 1
    manager = attn._fmha_manager
    assert len(manager.fmha_libs) == 1
    sparse_mla_fmha = manager.fmha_libs[0]
    assert isinstance(sparse_mla_fmha, FlashInferSparseMlaFmha)

    q = torch.empty((1, attn.num_heads * 576), dtype=torch.bfloat16)
    out = torch.empty((1, attn.num_heads * 512), dtype=torch.bfloat16)
    causal_args = AttentionForwardArgs(
        output=out,
        attention_input_type=AttentionInputType.generation_only,
        attention_mask=PredefinedAttentionMask.CAUSAL,
        is_fused_qkv=False,
    )
    causal_with_mask_data_args = AttentionForwardArgs(
        output=out,
        attention_input_type=AttentionInputType.generation_only,
        attention_mask=PredefinedAttentionMask.CAUSAL,
        attention_mask_data=torch.zeros((1, 1), dtype=torch.bool),
        is_fused_qkv=False,
    )
    with patch.object(
        manager,
        "_select_non_mla",
        side_effect=AssertionError("expected MLA selector"),
    ):
        assert manager.select(attn, q, None, None, metadata, causal_args) is sparse_mla_fmha
        assert manager.select(attn, q, None, None, metadata, causal_with_mask_data_args) is None
