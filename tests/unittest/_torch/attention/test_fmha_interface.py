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
from fmha_test_utils import FakeAttention

from tensorrt_llm._torch.attention.backends.fmha.fallback import FallbackFmha
from tensorrt_llm._torch.attention.backends.fmha.interface import Fmha, FmhaPhase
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

pytestmark = pytest.mark.cpu_only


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


@pytest.mark.parametrize(
    "is_cross,update_kv_cache,expected",
    [(False, False, False), (False, True, True), (True, False, True)],
)
def test_fallback_support_matches_thop_kv_update_contract(
    is_cross: bool, update_kv_cache: bool, expected: bool
) -> None:
    attn = FakeAttention()
    fmha = FallbackFmha(attn)
    metadata = SimpleNamespace(is_cross=is_cross, helix_position_offsets=None, num_contexts=0)
    forward_args = AttentionForwardArgs(is_fused_qkv=True, update_kv_cache=update_kv_cache)
    assert fmha.is_supported(None, None, None, metadata, forward_args) is expected


def test_fallback_rejects_raw_fp8_input() -> None:
    attn = FakeAttention()
    fmha = FallbackFmha(attn)
    metadata = SimpleNamespace(is_cross=False, helix_position_offsets=None, num_contexts=0)
    q = torch.empty((1, 128), dtype=torch.float8_e4m3fn)
    assert not fmha.is_supported(q, None, None, metadata, AttentionForwardArgs(is_fused_qkv=True))


@pytest.mark.parametrize("mode", ["ordinary", "mla", "cross", "sage"])
def test_fallback_separate_qkv_support(mode: str) -> None:
    attn = FakeAttention()
    attn.is_mla_enable = mode == "mla"
    fmha = FallbackFmha(attn)
    metadata = SimpleNamespace(
        is_cross=mode == "cross", helix_position_offsets=None, num_contexts=0
    )
    forward_args = AttentionForwardArgs(
        is_fused_qkv=False, sage_attn_num_elts_per_blk_q=2 if mode == "sage" else 0
    )
    q = torch.empty((1, 128), dtype=torch.bfloat16)
    assert fmha.is_supported(q, q, q, metadata, forward_args) is (mode != "ordinary")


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
    capability_supported = threshold == 0.0 or fmha_cls is FallbackFmha

    with patch.object(fmha_cls, "_is_available", return_value=implementation_available) as hook:
        assert fmha_cls.is_available(attn) is (capability_supported and implementation_available)
        if capability_supported:
            hook.assert_called_once_with(attn)
        else:
            hook.assert_not_called()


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


def test_default_hooks_accept_requests() -> None:
    attn = cast(TrtllmAttention, FakeAttention())
    fmha = _MinimalFmha(attn)

    assert _MinimalFmha.is_available(attn)
    assert fmha.is_supported(
        torch.empty((2, 4)), None, None, Mock(spec=TrtllmAttentionMetadata), AttentionForwardArgs()
    )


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


@pytest.mark.parametrize("phase", [None, FmhaPhase.CONTEXT, FmhaPhase.GENERATION])
@pytest.mark.parametrize("is_cross", [False, True])
@pytest.mark.parametrize("is_mla_enable", [False, True])
def test_fallback_custom_mask_only_admits_non_mla_non_cross_generation(
    phase: FmhaPhase | None, is_cross: bool, is_mla_enable: bool
) -> None:
    attn = FakeAttention()
    attn.is_mla_enable = is_mla_enable
    fmha = FallbackFmha(attn)
    metadata = SimpleNamespace(
        is_cross=is_cross,
        helix_position_offsets=None,
        num_contexts=1,
        kv_cache_manager=None,
        use_paged_context_fmha=False,
    )
    forward_args = AttentionForwardArgs(
        is_fused_qkv=not is_mla_enable and not is_cross,
        attention_mask=CustomAttentionMask.CUSTOM,
    )
    expected = phase == FmhaPhase.GENERATION and not is_cross and not is_mla_enable
    assert fmha.is_supported(None, None, None, metadata, forward_args, phase=phase) is expected


@pytest.mark.parametrize("sm", [90, 100, 103, 120])
@pytest.mark.parametrize("native_available", [False, True])
@pytest.mark.parametrize("phase", [None, FmhaPhase.CONTEXT, FmhaPhase.GENERATION])
def test_fallback_variable_window_depends_on_sm_and_phase(
    sm: int, native_available: bool, phase: FmhaPhase | None
) -> None:
    attn = FakeAttention()
    attn._is_variable_window_kernel_available = lambda **kwargs: native_available
    fmha = FallbackFmha(attn)
    metadata = SimpleNamespace(
        is_cross=False,
        helix_position_offsets=None,
        num_contexts=1,
        num_generations=1,
        kv_cache_manager=None,
        use_paged_context_fmha=False,
    )
    bounds = torch.zeros(1, dtype=torch.int32)
    q = torch.empty((2, 12), dtype=torch.bfloat16)
    forward_args = AttentionForwardArgs(
        is_fused_qkv=True,
        output=torch.empty((2, 4), dtype=torch.bfloat16),
        variable_window_token_starts=bounds,
        variable_window_token_ends=bounds,
    )
    expected = phase == FmhaPhase.GENERATION or (sm in (100, 103) and native_available)
    with patch(
        "tensorrt_llm._torch.attention.backends.fmha.fallback.get_sm_version",
        return_value=sm,
    ):
        assert fmha.is_supported(q, None, None, metadata, forward_args, phase=phase) is expected


@pytest.mark.parametrize(
    ("num_contexts", "attention_input_type"),
    [(0, AttentionInputType.mixed), (1, AttentionInputType.generation_only)],
)
@pytest.mark.parametrize("phase", [None, FmhaPhase.CONTEXT, FmhaPhase.GENERATION])
def test_fallback_rejects_decode_only_custom_mask_and_variable_window(
    num_contexts: int, attention_input_type: AttentionInputType, phase: FmhaPhase | None
) -> None:
    attn = FakeAttention()
    attn._is_variable_window_kernel_available = lambda **kwargs: True
    fmha = FallbackFmha(attn)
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
    with patch(
        "tensorrt_llm._torch.attention.backends.fmha.fallback.get_sm_version",
        return_value=100,
    ):
        for forward_args in cases:
            assert not fmha.is_supported(q, None, None, metadata, forward_args, phase=phase)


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
    from tensorrt_llm._torch.attention.backends.fmha.flashinfer_trtllm_gen import (
        FlashInferTrtllmGenFmha,
    )
    from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures

    seq_lens = [2] * num_contexts + [1] * num_generations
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
        finally:
            for cm in reversed(ctx_managers):
                cm.__exit__(None, None, None)
    assert metadata.num_contexts == num_contexts
    assert metadata.num_generations == num_generations
    assert metadata.num_ctx_tokens == sum(seq_lens[:num_contexts])
    return attn, metadata


def test_sm100_mixed_variable_window_falls_back_to_triton_when_native_unavailable() -> None:
    from tensorrt_llm._torch.attention.backends.fmha.combined import CombinedFmha
    from tensorrt_llm._torch.attention.backends.fmha.triton_custom_mask import TritonCustomMaskFmha

    kv_mgr = SimpleNamespace(head_dim=64, dtype=DataType.BF16, tokens_per_block=32)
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
        patch(
            "tensorrt_llm._torch.attention.backends.fmha.fallback.get_sm_version",
            return_value=100,
        ),
        patch.object(attn, "_is_variable_window_kernel_available", return_value=False),
    ):
        selected = attn._fmha_manager.select(attn, q, None, None, metadata, forward_args)
    assert isinstance(selected, CombinedFmha)
    assert isinstance(selected._context_impl, TritonCustomMaskFmha)
    assert isinstance(selected._generation_impl, FallbackFmha)


def test_sm103_paged_mixed_variable_window_pairs_triton_with_fallback_decode() -> None:
    from tensorrt_llm._torch.attention.backends.fmha.combined import CombinedFmha
    from tensorrt_llm._torch.attention.backends.fmha.triton_custom_mask import TritonCustomMaskFmha
    from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures
    from tensorrt_llm.bindings.internal import thop

    kv_mgr = SimpleNamespace(head_dim=64, dtype=DataType.BF16, tokens_per_block=32)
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
    causal_args = AttentionForwardArgs(
        output=out,
        attention_input_type=AttentionInputType.mixed,
        attention_mask=PredefinedAttentionMask.CAUSAL,
        is_fused_qkv=True,
    )
    kernel_lookup = Mock(return_value=False)
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("tensorrt_llm._utils.get_sm_version", return_value=103),
        patch(
            "tensorrt_llm._torch.attention.backends.fmha.fallback.get_sm_version",
            return_value=103,
        ),
        patch.object(attn, "_is_variable_window_kernel_available", return_value=False),
        patch.object(thop, "fused_context_fmha_kernel_exists", kernel_lookup, create=True),
    ):
        selected = attn._fmha_manager.select(attn, q, None, None, metadata, varwin_args)
        assert isinstance(selected, CombinedFmha)
        assert isinstance(selected._context_impl, TritonCustomMaskFmha)
        assert isinstance(selected._generation_impl, FallbackFmha)
        kernel_lookup.assert_not_called()

        with pytest.raises(RuntimeError, match=r"head_dim \[64\] on SM 103"):
            attn._fmha_manager.select(attn, q, None, None, metadata, causal_args)
        kernel_lookup.assert_called_once_with(
            head_size=64,
            kv_cache_dtype=DataType.BF16,
            tokens_per_block=32,
            output_dtype=DataType.BF16,
        )


def test_decode_only_custom_mask_rejected_by_flashinfer_trtllm_gen_and_fmha_interface() -> None:
    from tensorrt_llm._torch.attention.backends.fmha.flashinfer_trtllm_gen import (
        FlashInferTrtllmGenFmha,
    )

    kv_mgr = SimpleNamespace(
        head_dim=128, dtype=DataType.BF16, tokens_per_block=32, blocks_in_primary_pool=16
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
            "tensorrt_llm._torch.attention.backends.fmha.fallback.get_sm_version",
            return_value=100,
        ),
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


@pytest.mark.parametrize("num_generations", [0, 1])
@pytest.mark.parametrize("valid_first", [False, True])
def test_fmha_cache_does_not_reuse_custom_mask_across_missing_data_or_causal_enum(
    num_generations: int, valid_first: bool
) -> None:
    from tensorrt_llm._torch.attention.backends.fmha import manager as fmha_manager
    from tensorrt_llm._torch.attention.backends.fmha.combined import CombinedFmha
    from tensorrt_llm._torch.attention.backends.fmha.triton_custom_mask import TritonCustomMaskFmha

    kv_mgr = SimpleNamespace(head_dim=64, dtype=DataType.BF16, tokens_per_block=32)
    attn, metadata = _make_real_trtllm_dispatch(
        head_dim=64,
        fmha_libs_env="triton_custom_mask,fallback",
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
        patch(
            "tensorrt_llm._torch.attention.backends.fmha.fallback.get_sm_version",
            return_value=90,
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
