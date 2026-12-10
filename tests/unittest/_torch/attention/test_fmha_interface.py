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

import gc
import weakref
from contextlib import nullcontext
from types import MethodType, SimpleNamespace
from typing import Optional, cast
from unittest.mock import Mock, patch

import pytest
import torch
from fmha_test_utils import FakeAttention, native_batch, native_forward_args

from tensorrt_llm._torch.attention.backends.fmha import phased
from tensorrt_llm._torch.attention.backends.fmha.fallback import NATIVE_FMHA_LIBS, FallbackFmha
from tensorrt_llm._torch.attention.backends.fmha.interface import Fmha, FmhaPhase
from tensorrt_llm._torch.attention.backends.fmha.phased import FmhaParams, PhasedFmha
from tensorrt_llm._torch.attention.backends.fmha.registry import FMHA_LIBS
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
    CustomAttentionMask,
)
from tensorrt_llm._torch.attention.backends.sparse.params import (
    BlockSparseForwardInputs,
    SparseRuntimeParams,
)
from tensorrt_llm._torch.attention.backends.trtllm import (
    TokenMajorGenView,
    TrtllmAttention,
    TrtllmAttentionMetadata,
)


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
def test_variable_window_gate_allows_generation_phase() -> None:
    attn = cast(TrtllmAttention, FakeAttention())
    fmha = _MinimalFmha(attn)
    q = torch.empty((2, 4))
    metadata = Mock(spec=TrtllmAttentionMetadata)
    forward_args = AttentionForwardArgs(
        variable_window_token_starts=torch.zeros(1, dtype=torch.int32),
        variable_window_token_ends=torch.zeros(1, dtype=torch.int32),
    )

    assert not fmha.is_supported(q, None, None, metadata, forward_args, phase=FmhaPhase.CONTEXT)
    assert fmha.is_supported(q, None, None, metadata, forward_args, phase=FmhaPhase.GENERATION)
    assert not FMHA_LIBS["fmha_v2"].supports_variable_window
    assert not FMHA_LIBS["unfused"].supports_variable_window
    assert FMHA_LIBS["trtllm_gen"].supports_variable_window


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
def test_metadata_host_len_caches_reuse_and_invalidate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Host max-length reductions are cached across layers and invalidated on updates or view swaps."""
    from tensorrt_llm._torch.attention.backends import trtllm as trtllm_backend

    host_max = Mock(wraps=phased._host_max)
    monkeypatch.setattr(trtllm_backend, "_host_max", host_max)

    metadata = TrtllmAttentionMetadata.__new__(TrtllmAttentionMetadata)
    metadata._num_contexts = 2
    metadata._num_generations = 2
    metadata.enable_flash_mla = False
    metadata.fp4_mla_state = None
    metadata.mixed_precision_staging = None
    metadata.enable_ragged_verification = False
    metadata.locality_domain_enabled = False
    metadata.locality_domain_cute_dsl_mla_split_plans = None
    metadata.max_num_requests = 4
    metadata.max_num_sequences = 4
    metadata.kv_cache_block_offsets = None
    prompt = torch.tensor([3, 5, 1, 1], dtype=torch.int32)
    kv = torch.tensor([3, 6, 9, 12], dtype=torch.int32)
    metadata._bind_runtime_views(
        kv_lens_cuda=kv,
        kv_lens=kv,
        prompt_lens_cuda=prompt,
        prompt_lens_cpu=prompt,
        host_request_types=torch.tensor([0, 0, 1, 1], dtype=torch.int32),
    )

    assert metadata.context_max_lens() == (5, 6)
    assert metadata.context_max_lens() == (5, 6)
    assert host_max.call_count == 2

    assert metadata.generation_max_kv_len() == 12
    assert metadata.generation_max_kv_len() == 12
    assert host_max.call_count == 3

    # In-place update followed by lifecycle invalidation recomputes the maxima.
    kv[1] = 8
    kv[3] = 15
    metadata.on_update_kv_lens()
    assert metadata.context_max_lens() == (5, 8)
    assert metadata.generation_max_kv_len() == 15
    assert host_max.call_count == 6

    # Temporary token-major view swaps must not reuse the outer lengths.
    tm_kv = torch.tensor([3, 8, 20], dtype=torch.int32)
    tm_prompt = torch.tensor([3, 5, 1], dtype=torch.int32)
    view = TokenMajorGenView(
        sequence_length=tm_kv,
        host_past_key_value_lengths=tm_kv,
        host_context_lengths=tm_prompt,
        kv_cache_block_offsets=None,
        prompt_lens_cuda=tm_prompt,
        host_request_types=torch.tensor([0, 0, 1], dtype=torch.int32),
        num_rows=3,
        max_num_rows=4,
    )
    with metadata.presented_token_major(view):
        assert metadata.generation_max_kv_len() == 20
    assert metadata.generation_max_kv_len() == 15


@pytest.mark.cpu_only
@pytest.mark.parametrize("separate_kv", [False, True], ids=["fused_qkv", "separate_kv"])
def test_context_params_skips_host_sum_for_fused_qkv(
    monkeypatch: pytest.MonkeyPatch, separate_kv: bool
) -> None:
    """Fused QKV calls do not run the separate-KV host length sum."""
    attn = FakeAttention()
    attn.num_heads = 2
    fmha = PhasedFmha(cast(TrtllmAttention, attn))
    host_sum = Mock(wraps=phased._host_sum)
    monkeypatch.setattr(phased, "_host_sum", host_sum)
    metadata = Mock(spec=TrtllmAttentionMetadata)
    metadata.num_contexts = 2
    metadata.num_ctx_tokens = 8
    metadata.kv_lens_runtime = torch.tensor([3, 6], dtype=torch.int32)
    metadata.kv_lens_cuda_runtime = metadata.kv_lens_runtime.clone()
    metadata.prompt_lens_cuda_runtime = torch.tensor([3, 5], dtype=torch.int32)
    metadata.cache_indirection = None
    metadata.beam_width = 1
    metadata.tokens_per_block = 32
    metadata.is_cross = False
    q_heads = attn.num_heads if separate_kv else attn.num_heads + 2 * attn.num_kv_heads
    q = torch.randn(metadata.num_ctx_tokens, q_heads * attn.head_dim)
    k, v = (
        (torch.randn(9, attn.num_kv_heads * attn.head_dim) for _ in range(2))
        if separate_kv
        else (None, None)
    )
    forward_args = AttentionForwardArgs(
        output=torch.empty(metadata.num_ctx_tokens, attn.num_heads * attn.head_dim),
        is_fused_qkv=not separate_kv,
        attention_window_size=64,
    )

    params = fmha.context_params(
        q, k, v, metadata, forward_args, torch.empty(0, dtype=torch.int8), 0, 5, 6
    )

    if separate_kv:
        host_sum.assert_called_once_with(metadata.kv_lens_runtime, 0, 2)
        assert params.key_input is k and params.value_input is v
    else:
        host_sum.assert_not_called()
        assert params.key_input is None and params.value_input is None


@pytest.mark.cpu_only
def test_phased_fmha_prepare_workspace_watermark() -> None:
    """Workspace watermark skips redundant prepare_workspace calls without pinning reclaimed buffers."""

    class _WatermarkedFmha(PhasedFmha):
        REQUIRES_PAGED_KV = False
        NEEDS_BLOCK_EXTENT = False

        def __init__(self, attn: TrtllmAttention) -> None:
            super().__init__(attn)
            self.prepare_calls = 0

        def _workspace_prepare_key(
            self,
            q: torch.Tensor,
            k: Optional[torch.Tensor],
            v: Optional[torch.Tensor],
            metadata: TrtllmAttentionMetadata,
            forward_args: AttentionForwardArgs,
        ) -> Optional[tuple]:
            return (q.dtype, metadata.max_num_requests)

        def prepare_workspace(
            self,
            q: torch.Tensor,
            k: Optional[torch.Tensor],
            v: Optional[torch.Tensor],
            metadata: TrtllmAttentionMetadata,
            forward_args: AttentionForwardArgs,
            workspace: torch.Tensor,
        ) -> None:
            self.prepare_calls += 1
            if workspace.numel() < 128:
                workspace.resize_((128,))

        def run_context(self, params: FmhaParams) -> None:
            pass

    attn = FakeAttention()
    fmha = _WatermarkedFmha(cast(TrtllmAttention, attn))
    workspace = torch.empty(0, dtype=torch.int8)
    metadata = SimpleNamespace(
        effective_workspace=workspace,
        kv_cache_block_offsets=None,
        num_contexts=1,
        num_ctx_tokens=2,
        num_generations=0,
        max_num_requests=4,
        kv_lens_runtime=torch.tensor([2], dtype=torch.int32),
        kv_lens_cuda_runtime=torch.tensor([2], dtype=torch.int32),
        prompt_lens_cpu_runtime=torch.tensor([2], dtype=torch.int32),
        prompt_lens_cuda_runtime=torch.tensor([2], dtype=torch.int32),
        cache_indirection=None,
        beam_width=1,
        tokens_per_block=32,
        is_cross=False,
    )
    q = torch.empty((2, (attn.num_heads + 2 * attn.num_kv_heads) * attn.head_dim))
    fwd = AttentionForwardArgs(
        output=torch.empty((2, attn.num_heads * attn.head_dim)),
        is_fused_qkv=True,
        attention_window_size=64,
        attention_input_type=AttentionInputType.context_only,
    )

    fmha.forward(q, None, None, cast(TrtllmAttentionMetadata, metadata), fwd)
    assert fmha.prepare_calls == 1
    assert workspace.numel() == 128

    # Repeated forward with the same workspace and key hits the watermark.
    fmha.forward(q, None, None, cast(TrtllmAttentionMetadata, metadata), fwd)
    assert fmha.prepare_calls == 1

    # EagerWorkspaceReclaimer demand collection shrinks workspace to 0 in place; must re-run.
    workspace.resize_(0)
    fmha.forward(q, None, None, cast(TrtllmAttentionMetadata, metadata), fwd)
    assert fmha.prepare_calls == 2
    assert workspace.numel() == 128

    # Key change must re-run.
    metadata.max_num_requests = 8
    fmha.forward(q, None, None, cast(TrtllmAttentionMetadata, metadata), fwd)
    assert fmha.prepare_calls == 3

    # Replacing the workspace must not be pinned by the watermark and must re-run.
    old_ws_ref = weakref.ref(workspace)
    workspace = torch.empty(128, dtype=torch.int8)
    metadata.effective_workspace = workspace
    gc.collect()
    assert old_ws_ref() is None
    fmha.forward(q, None, None, cast(TrtllmAttentionMetadata, metadata), fwd)
    assert fmha.prepare_calls == 4
